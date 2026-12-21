"""Model-based validation and feature-block ablation.

The competition is scored with the Normalized Gini coefficient, which for a binary
target equals ``2 * ROC AUC - 1``. Because the test labels are hidden, every number
here comes from out-of-fold cross-validation on the training split.

Every variant is evaluated on the *same* folds and with the same model parameters, so
the difference between two rows is attributable to the features.

Variants are defined as cumulative sets of feature blocks, which makes the marginal
value of each engineered block readable from the output table.

Usage
-----
    python src/porto_features.py --all-blocks      # writes the ablation input
    python src/validate_features.py --folds 5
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
RAW_DIR = ROOT / "porto-seguro-safe-driver-prediction"
OUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

ID_COL, TARGET_COL = "id", "target"
CALC_PREFIX = "ps_calc_"

# Ordered feature blocks; each ablation variant is a prefix-like subset of these.
BLOCK_ORDER = [
    "raw",
    "na_indicator",
    "interaction",
    "count_exact",
    "count",
    "ohe_lowcard",
    "ohe_highcard",
    "ohe_pattern",
    "ohe_pattern_pair",
    "te",
]

# variant name -> blocks it contains
VARIANTS = {
    "0_raw_with_calc": ["__raw_with_calc__"],
    "1_raw": ["raw"],
    "2_+na_indicator": ["raw", "na_indicator"],
    "3_+interaction": ["raw", "na_indicator", "interaction"],
    "4_+counts": ["raw", "na_indicator", "interaction", "count", "count_exact"],
    "5_+pattern": [
        "raw",
        "na_indicator",
        "interaction",
        "count",
        "count_exact",
        "ohe_pattern",
    ],
    "6_+pattern_pairs": [
        "raw",
        "na_indicator",
        "interaction",
        "count",
        "count_exact",
        "ohe_pattern",
        "ohe_pattern_pair",
    ],
    "7_+highcard_ohe": [
        "raw",
        "na_indicator",
        "interaction",
        "count",
        "count_exact",
        "ohe_pattern",
        "ohe_pattern_pair",
        "ohe_highcard",
    ],
    "8_+lowcard_ohe": [b for b in BLOCK_ORDER if b != "te"],
    "9_+target_encoding": list(BLOCK_ORDER),
    # The set recommended by the ablation: everything that showed value for at least
    # one model family, without the blocks that were neutral for all of them.
    "10_recommended": ["raw", "na_indicator", "te"],
}


def log(message: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), message), flush=True)


def gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Normalized Gini coefficient (= 2 * AUC - 1 for binary targets)."""
    from sklearn.metrics import roc_auc_score

    return 2.0 * roc_auc_score(y_true, y_score) - 1.0


def load_all_blocks(
    features_tag: str = "all",
) -> tuple[pd.DataFrame, pd.Series, list[str], dict]:
    """Load the all-block feature matrix written by ``porto_features.py --all-blocks``."""
    frame = pd.read_parquet(OUT_DIR / ("train_features_%s.parquet" % features_tag))
    with open(
        OUT_DIR / ("feature_manifest_%s.json" % features_tag), encoding="utf-8"
    ) as handle:
        manifest = json.load(handle)
    y = frame[TARGET_COL].to_numpy(dtype=np.int8)
    features = [c for c in frame.columns if c not in (ID_COL, TARGET_COL)]
    return frame, y, features, manifest


def load_raw_with_calc() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Raw columns *including* the ps_calc_* noise block, for the A/B on that decision."""
    frame = pd.read_csv(RAW_DIR / "train.csv")
    columns = [c for c in frame.columns if c not in (ID_COL, TARGET_COL)]
    return (
        frame[columns].to_numpy(dtype=np.float32),
        frame[TARGET_COL].to_numpy(dtype=np.int8),
        columns,
    )


def variant_matrix(
    frame: pd.DataFrame, feature_names: list[str], blocks: list[str], block_of: dict
) -> tuple[np.ndarray, list[str]]:
    selected = [c for c in feature_names if block_of.get(c) in set(blocks)]
    return frame[selected].to_numpy(dtype=np.float32), selected


def cross_validate(
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    folds: int,
    seed: int,
    num_leaves: int,
    n_estimators: int,
    learning_rate: float,
    early_stopping: int = 100,
    feature_fraction: float = 0.8,
    min_child_samples: int = 80,
    bagging_fraction: float = 0.8,
) -> dict:
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold

    params = {
        "objective": "binary",
        "metric": "auc",
        "num_leaves": num_leaves,
        "learning_rate": learning_rate,
        "feature_fraction": feature_fraction,
        "bagging_fraction": bagging_fraction,
        "bagging_freq": 1,
        "min_child_samples": min_child_samples,
        "lambda_l2": 1.0,
        "verbosity": -1,
        "num_threads": 0,
        "seed": seed,
    }
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    fold_gini, best_rounds = [], []
    importance = np.zeros(len(feature_names))
    for fold, (fit_idx, valid_idx) in enumerate(skf.split(x, y), start=1):
        train_set = lgb.Dataset(x[fit_idx], label=y[fit_idx])
        valid_set = lgb.Dataset(x[valid_idx], label=y[valid_idx])
        model = lgb.train(
            params,
            train_set,
            num_boost_round=n_estimators,
            valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
        )
        oof[valid_idx] = model.predict(x[valid_idx], num_iteration=model.best_iteration)
        score = gini(y[valid_idx], oof[valid_idx])
        fold_gini.append(score)
        best_rounds.append(model.best_iteration)
        importance += model.feature_importance(importance_type="gain")
        log(
            "  %s fold %d/%d  gini=%.5f  best_iter=%d"
            % (name, fold, folds, score, model.best_iteration)
        )

    overall = gini(y, oof)
    order = np.argsort(-importance)
    top = [
        {"feature": feature_names[i], "gain": float(importance[i])}
        for i in order[:25]
    ]
    log("  %s overall  gini=%.5f  (folds %.5f +- %.5f)" % (name, overall, np.mean(fold_gini), np.std(fold_gini)))
    return {
        "name": name,
        "n_features": len(feature_names),
        "n_rows": int(len(y)),
        "folds": folds,
        "oof_gini": float(overall),
        "fold_gini_mean": float(np.mean(fold_gini)),
        "fold_gini_std": float(np.std(fold_gini)),
        "fold_gini": [float(v) for v in fold_gini],
        "mean_best_iteration": float(np.mean(best_rounds)),
        "top_features_by_gain": top,
        "params": params,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--estimators", type=int, default=1500)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--early-stopping", type=int, default=100)
    parser.add_argument("--feature-fraction", type=float, default=0.8)
    parser.add_argument("--min-child-samples", type=int, default=80)
    parser.add_argument("--bagging-fraction", type=float, default=0.8)
    parser.add_argument(
        "--rows", type=int, default=0, help="use only the first N rows (0 = all)"
    )
    parser.add_argument(
        "--variants",
        default="",
        help="comma separated variant names (default: every defined variant)",
    )
    parser.add_argument(
        "--tag", default="", help="suffix for reports/cv_results<suffix>.json"
    )
    parser.add_argument(
        "--features-tag",
        default="all",
        help="which <tag> feature matrix to read (data/processed/train_features_<tag>.parquet)",
    )
    args = parser.parse_args()

    wanted = (
        [c.strip() for c in args.variants.split(",") if c.strip()]
        if args.variants
        else list(VARIANTS)
    )
    frame, y, feature_names, manifest = load_all_blocks(args.features_tag)
    block_of = manifest["feature_blocks"]
    if args.rows:
        frame = frame.iloc[: args.rows]
        y = y[: args.rows]

    results = []
    for name in wanted:
        if name not in VARIANTS:
            raise SystemExit("unknown variant: %s" % name)
        blocks = VARIANTS[name]
        if blocks == ["__raw_with_calc__"]:
            x, y, features = load_raw_with_calc()
            if args.rows:
                x, y = x[: args.rows], y[: args.rows]
        else:
            x, features = variant_matrix(frame, feature_names, blocks, block_of)
            y = frame[TARGET_COL].to_numpy(dtype=np.int8)
        log("running %s: %d rows x %d features" % (name, len(y), len(features)))
        result = cross_validate(
            name,
            x,
            y,
            features,
            folds=args.folds,
            seed=args.seed,
            num_leaves=args.num_leaves,
            n_estimators=args.estimators,
            learning_rate=args.learning_rate,
            early_stopping=args.early_stopping,
            feature_fraction=args.feature_fraction,
            min_child_samples=args.min_child_samples,
            bagging_fraction=args.bagging_fraction,
        )
        result["blocks"] = blocks
        results.append(result)
        del x

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "rows_used": args.rows or "all",
        "folds": args.folds,
        "seed": args.seed,
        "params": {
            "num_leaves": args.num_leaves,
            "learning_rate": args.learning_rate,
            "estimators": args.estimators,
            "early_stopping": args.early_stopping,
            "feature_fraction": args.feature_fraction,
            "min_child_samples": args.min_child_samples,
            "bagging_fraction": args.bagging_fraction,
        },
        "results": results,
    }
    path = REPORT_DIR / ("cv_results%s.json" % ("_" + args.tag if args.tag else ""))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    log("wrote %s" % path)

    print("\n%-30s %10s %10s %10s" % ("variant", "features", "oof gini", "fold std"))
    for row in results:
        print(
            "%-30s %10d %10.5f %10.5f"
            % (row["name"], row["n_features"], row["oof_gini"], row["fold_gini_std"])
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
