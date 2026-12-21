"""Second opinion on the encoded feature blocks: do they help a linear model?

The GBDT ablation shows that tree models already extract nearly everything from the
raw columns. The encoded blocks (one-hot, count, target encodings) exist for a
different reason: models that cannot split on an arbitrary category ordering - linear
models and neural networks - need that representation. This script measures that
value directly on a stratified subsample, so it stays fast.

Usage
-----
    python src/validate_linear.py --rows 150000 --folds 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
ID_COL, TARGET_COL = "id", "target"

VARIANTS = {
    "lr_raw": ["raw"],
    "lr_raw_na_te": ["raw", "na_indicator", "te"],
    "lr_encoded_no_te": [
        "raw",
        "na_indicator",
        "interaction",
        "count",
        "count_exact",
        "ohe_lowcard",
        "ohe_highcard",
        "ohe_pattern",
        "ohe_pattern_pair",
    ],
    "lr_encoded_full": [
        "raw",
        "na_indicator",
        "interaction",
        "count",
        "count_exact",
        "ohe_lowcard",
        "ohe_highcard",
        "ohe_pattern",
        "ohe_pattern_pair",
        "te",
    ],
}


def log(message: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), message), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=150000)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--tag", default="linear")
    args = parser.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    frame = pd.read_parquet(OUT_DIR / "train_features_all.parquet")
    with open(OUT_DIR / "feature_manifest_all.json", encoding="utf-8") as handle:
        block_of = json.load(handle)["feature_blocks"]
    if args.rows and args.rows < len(frame):
        frame = frame.sample(n=args.rows, random_state=args.seed).reset_index(drop=True)
    y = frame[TARGET_COL].to_numpy(dtype=np.int8)
    all_features = [c for c in frame.columns if c not in (ID_COL, TARGET_COL)]

    results = []
    for name, blocks in VARIANTS.items():
        columns = [c for c in all_features if block_of.get(c) in set(blocks)]
        x = frame[columns].to_numpy(dtype=np.float32)
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        oof = np.zeros(len(y), dtype=np.float64)
        fold_scores = []
        for fold, (fit_idx, valid_idx) in enumerate(skf.split(x, y), start=1):
            model = Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "lr",
                        LogisticRegression(
                            max_iter=args.max_iter, solver="lbfgs", C=1.0
                        ),
                    ),
                ]
            )
            model.fit(x[fit_idx], y[fit_idx])
            oof[valid_idx] = model.predict_proba(x[valid_idx])[:, 1]
            fold_scores.append(2 * roc_auc_score(y[valid_idx], oof[valid_idx]) - 1)
            log("  %s fold %d/%d gini=%.5f" % (name, fold, args.folds, fold_scores[-1]))
        overall = 2 * roc_auc_score(y, oof) - 1
        log("  %s overall gini=%.5f" % (name, overall))
        results.append(
            {
                "name": name,
                "n_features": len(columns),
                "n_rows": int(len(y)),
                "folds": args.folds,
                "oof_gini": float(overall),
                "fold_gini": [float(v) for v in fold_scores],
            }
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / ("cv_results_%s.json" % args.tag)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"model": "logistic_regression", "results": results}, handle, indent=2)
    log("wrote %s" % path)

    print("\n%-22s %10s %10s" % ("variant", "features", "oof gini"))
    for row in results:
        print("%-22s %10d %10.5f" % (row["name"], row["n_features"], row["oof_gini"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
