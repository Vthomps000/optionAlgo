import gc
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

ML_SCHEMA_VER = "v9_ml_brier_touch"
BASE_FEATURES = [
    "ret1", "ret3", "ret5", "ret10", "rsi_14", "vol_10d", "vol_chg",
    "hl_range", "sma10_ratio", "sma50_ratio", "macd_hist_pct", "ema9_21_ratio",
    "atr_pct", "bb_width", "vix_lvl", "vix_chg5", "rs_spy_5d", "rs_qqq_5d",
    "gap_pct", "ibs", "vol_z20", "dist_hi20", "trend_eff14", "spy_regime20",
]

def date_purged_embargo_splits(
    dates: np.ndarray, n_splits: int = 5, horizon_days: int = 5, embargo_days: int = 2
) -> List[Tuple[np.ndarray, np.ndarray]]:
    uniq_dates = np.unique(dates)
    m = len(uniq_dates)
    if m < (n_splits + 2):
        return []
    sizes = np.full(n_splits, m // n_splits, dtype=int)
    sizes[: m % n_splits] += 1
    splits, start = [], 0
    for sz in sizes:
        stop = start + sz
        val_d = set(uniq_dates[start:stop])
        purge_start = max(0, start - horizon_days)
        purge_stop = min(m, stop + embargo_days)
        blocked_d = set(uniq_dates[purge_start:purge_stop])
        tr_idx = np.flatnonzero(~np.isin(dates, list(blocked_d)))
        va_idx = np.flatnonzero(np.isin(dates, list(val_d)))
        if len(tr_idx) >= 50 and len(va_idx) >= 10:
            splits.append((tr_idx, va_idx))
        start = stop
    return splits

def build_models(pos_weight: float) -> Dict[str, object]:
    models: Dict[str, object] = {
        "gb": GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.04, random_state=42),
        "rf": RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=10, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
        "et": ExtraTreesClassifier(n_estimators=200, max_depth=7, min_samples_leaf=8, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
        "ada": AdaBoostClassifier(n_estimators=100, learning_rate=0.05, random_state=42),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.05, max_iter=300, early_stopping=True, random_state=42),
        ),
        "lr": make_pipeline(StandardScaler(), LogisticRegression(C=0.35, class_weight="balanced", max_iter=400)),
    }
    if HAS_XGB:
        models["xgb"] = XGBClassifier(
            n_estimators=180, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.7, min_child_weight=6, reg_alpha=1.0, reg_lambda=3.0,
            scale_pos_weight=float(np.clip(pos_weight, 0.5, 2.5)),
            eval_metric="logloss", random_state=42, n_jobs=-1,
        )
    return models

def _fit_with_weights(name: str, clf: object, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
    if name == "lr":
        step = clf.steps[-1][0]
        clf.fit(X, y, **{f"{step}__sample_weight": w})
    elif name == "mlp":
        clf.fit(X, y)
    else:
        clf.fit(X, y, sample_weight=w)

def run_panel(panel_path: Path, out_dir: Path, horizon: int = 5, holdout_frac: float = 0.20, diversity_blend: float = 0.30) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(panel_path) if panel_path.suffix == ".parquet" else pd.read_csv(panel_path)
    target_col = "target_tb" if "target_tb" in df.columns and df["target_tb"].notna().sum() >= 200 else "target_dir"

    df["dt_day"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dt.normalize()
    df = df.dropna(subset=["dt_day"]).sort_values(["dt_day", "ticker"]).reset_index(drop=True)
    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = df[c].astype(np.float32)

    feat_cols = [c for c in BASE_FEATURES if c in df.columns]
    df = df.dropna(subset=feat_cols + [target_col]).copy()

    uniq_days = np.sort(df["dt_day"].unique())
    cut_idx = max(1, int(len(uniq_days) * (1.0 - holdout_frac)))
    purge_cut_idx = max(1, cut_idx - horizon)
    tr_days = set(uniq_days[:purge_cut_idx])
    ho_days = set(uniq_days[cut_idx:])

    tr_df = df[df["dt_day"].isin(tr_days)].reset_index(drop=True)
    ho_df = df[df["dt_day"].isin(ho_days)].reset_index(drop=True)
    del df; gc.collect()

    X_tr = tr_df[feat_cols].to_numpy(np.float32)
    y_tr = tr_df[target_col].to_numpy(np.int8)
    d_tr = tr_df["dt_day"].to_numpy()
    X_ho = ho_df[feat_cols].to_numpy(np.float32)
    y_ho = ho_df[target_col].to_numpy(np.int8)
    del tr_df, ho_df; gc.collect()

    max_d = np.max(d_tr)
    age_days = np.clip((max_d - d_tr).astype("timedelta64[D]").astype(np.float32), 0.0, None)
    sample_w = np.exp(-np.log(2.0) * age_days / 252.0)
    sample_w = sample_w / max(float(np.mean(sample_w)), 1e-6)

    pos_w = max(int((y_tr == 0).sum()), 1) / max(int((y_tr == 1).sum()), 1)
    models = build_models(pos_w)
    embargo_days = max(1, horizon // 2)
    splits = date_purged_embargo_splits(d_tr, n_splits=5, horizon_days=horizon, embargo_days=embargo_days)

    hold, raw_skill = {}, {}
    for name, clf in models.items():
        p_oof = np.full(len(y_tr), np.nan, dtype=np.float32)
        for tr_i, va_i in splits:
            _fit_with_weights(name, clf, X_tr[tr_i], y_tr[tr_i], sample_w[tr_i])
            p_oof[va_i] = clf.predict_proba(X_tr[va_i])[:, 1]
        _fit_with_weights(name, clf, X_tr, y_tr, sample_w)
        hold[name] = clf.predict_proba(X_ho)[:, 1].astype(np.float32)

        mask = np.isfinite(p_oof)
        if mask.any():
            p_c = np.clip(p_oof[mask], 1e-6, 1 - 1e-6)
            brier = float(brier_score_loss(y_tr[mask], p_c))
            hc_m = (p_c >= 0.60) | (p_c <= 0.40)
            hc_acc = float(precision_score(y_tr[mask][hc_m], (p_c[hc_m] >= 0.5).astype(int), zero_division=0)) * 100.0 if hc_m.sum() >= 20 else 50.0
            skill = max(0.0, 0.25 - brier)
            if hc_m.sum() >= 20 and hc_acc < 48.0:
                skill *= 0.25
            raw_skill[name] = skill
        else:
            raw_skill[name] = 0.0
        gc.collect()

    s_sum = sum(raw_skill.values())
    n_m = len(models)
    norm_w = {
        k: (1.0 - diversity_blend) * (raw_skill[k] / s_sum if s_sum > 0 else 1.0 / n_m) + diversity_blend * (1.0 / n_m)
        for k in models
    }

    p_ho = np.clip(sum(norm_w[k] * hold[k] for k in models), 1e-6, 1 - 1e-6)
    hc_ho = (p_ho >= 0.60) | (p_ho <= 0.40)
    report = {
        "schema_ver": ML_SCHEMA_VER,
        "target_col": target_col,
        "split_method": "date_grouped_purged_embargo",
        "holdout_rows": int(len(y_ho)),
        "holdout_brier": float(brier_score_loss(y_ho, p_ho)),
        "holdout_logloss": float(log_loss(y_ho, p_ho)),
        "holdout_hc_coverage": float(hc_ho.mean()),
        "holdout_hc_precision": float(precision_score(y_ho[hc_ho], (p_ho[hc_ho] >= 0.5).astype(int), zero_division=0)) if hc_ho.any() else 0.0,
        "diversity_blend": diversity_blend,
        "weights": norm_w,
    }
    with open(out_dir / "ml_purged_ensemble_v9.pkl", "wb") as fh:
        pickle.dump({"schema_ver": ML_SCHEMA_VER, "target_col": target_col, "feature_cols": feat_cols, "weights": norm_w, "models": models, "report": report}, fh)
    (out_dir / "benchmark_v9.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    ap.add_argument("--horizon", type=int, default=5)
    args = ap.parse_args()
    run_panel(args.panel, args.out_dir, horizon=args.horizon)
