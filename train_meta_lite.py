import gc
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

META_COLS = [
    "p_ens", "p_std", "spread_pct", "iv_rv_ratio", "dte", "abs_delta",
    "vol_oi_ratio", "vader_compound", "spans_earnings_int", "ex_div_risk_int",
    "rvol", "is_call_int",
]

def train_lite(panel_csv: Path, out_pkl: Path = Path("artifacts/meta_labeler_lite.pkl"), chunksize: int = 50_000) -> None:
    scaler = StandardScaler()
    clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-3, random_state=42)
    classes = np.array([0, 1], dtype=np.int8)
    usecols = META_COLS + ["target_net_win"]

    for chunk in pd.read_csv(panel_csv, usecols=usecols, chunksize=chunksize):
        chunk = chunk.dropna(subset=["target_net_win"])
        if chunk.empty:
            continue
        scaler.partial_fit(chunk[META_COLS].fillna(0.0).to_numpy(dtype=np.float32))
        del chunk
    gc.collect()

    for chunk in pd.read_csv(panel_csv, usecols=usecols, chunksize=chunksize):
        chunk = chunk.dropna(subset=["target_net_win"])
        if chunk.empty:
            continue
        X = scaler.transform(chunk[META_COLS].fillna(0.0).to_numpy(dtype=np.float32))
        y = chunk["target_net_win"].astype(np.int8).to_numpy()
        clf.partial_fit(X, y, classes=classes)
        del chunk, X, y
    gc.collect()

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pkl, "wb") as fh:
        pickle.dump({"meta_cols": META_COLS, "scaler": scaler, "model": clf}, fh)
    print(f"[OK] Saved lite meta-labeler -> {out_pkl}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("artifacts/meta_labeler_lite.pkl"))
    args = ap.parse_args()
    train_lite(args.panel, args.out)
