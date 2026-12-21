"""Train XGBoost and CatBoost on the delivered features for a heterogeneous ensemble.

The two models are deliberately built to differ from the LightGBM baseline:

* XGBoost with depth-wise trees (`max_depth` split on every level) instead of
  leaf-wise growth.
* CatBoost with the raw car/driver descriptors declared as *categorical* features,
  so it uses its own ordered target-statistic encoding instead of the plain integer
  codes the other models see.

Both write out-of-fold and test predictions to ``data/processed/`` so
``src/blend_submissions.py`` can combine them.

Usage
-----
    python src/train_hetero.py --model both --folds 5
    python src/train_hetero.py --model cat --rows 60000   # quick timing check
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


def log(message: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), message), flush=True)


def gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return 2.0 * roc_auc_score(y_true, y_score) - 1.0


def load_frames():
    """Feature frames for train/test plus the categorical column names."""
    train = pd.read_parquet(OUT_DIR / "train_features.parquet")
    test = pd.read_parquet(OUT_DIR / "test_features.parquet")
    with open(OUT_DIR / "feature_manifest.json", encoding="utf-8") as handle:
        manifest = json.load(handle)
    features = [c for c in train.columns if c not in (ID_COL, TARGET_COL)]
    cat_features = [c for c in manifest["column_groups_model"]["cat_like"] if c in features]
    return train, test, features, cat_features


def train_xgboost(
    x: np.ndarray,
    y: np.ndarray,
    x_test: np.ndarray,
    folds: int,
    seed: int,
    params: dict,
    n_rounds: int,
    early_stopping: int,
) -> dict:
    import xgboost as xgb
    from sklearn.model_selection import StratifiedKFold

    oof = np.zeros(len(y), dtype=np.float64)
    test_pred = np.zeros(len(x_test), dtype=np.float64)
    fold_scores, best_rounds, importance = [], [], np.zeros(x.shape[1])
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (fit_idx, valid_idx) in enumerate(skf.split(x, y), start=1):
        dtrain = xgb.DMatrix(x[fit_idx], label=y[fit_idx])
        dvalid = xgb.DMatrix(x[valid_idx], label=y[valid_idx])
        booster = xgb.train(
            params,
            dtrain,
            num_boost_round=n_rounds,
            evals=[(dvalid, "valid")],
            early_stopping_rounds=early_stopping,
            verbose_eval=False,
        )
        best = booster.best_iteration
        fold_pred = booster.predict(dvalid, iteration_range=(0, best + 1))
        oof[valid_idx] = fold_pred
        test_pred += booster.predict(
            xgb.DMatrix(x_test), iteration_range=(0, best + 1)
        )
        fold_scores.append(gini(y[valid_idx], fold_pred))
        best_rounds.append(best + 1)
        gain = booster.get_score(importance_type="gain")
        importance += np.asarray(
            [gain.get("f%d" % i, 0.0) for i in range(x.shape[1])]
        )
        log("  xgb fold %d/%d gini=%.5f best_iter=%d" % (fold, folds, fold_scores[-1], best + 1))
    test_pred /= folds
    return {
        "oof": oof,
        "test": test_pred,
        "oof_gini": gini(y, oof),
        "fold_gini": fold_scores,
        "mean_best_iteration": float(np.mean(best_rounds)),
        "importance": importance,
    }


def train_catboost(
    frame: pd.DataFrame,
    y: np.ndarray,
    test_frame: pd.DataFrame,
    cat_features: list[str],
    folds: int,
    seed: int,
    params: dict,
) -> dict:
    from catboost import CatBoostClassifier, Pool
    from sklearn.model_selection import StratifiedKFold

    oof = np.zeros(len(y), dtype=np.float64)
    test_pred = np.zeros(len(test_frame), dtype=np.float64)
    fold_scores, best_rounds = [], []
    test_pool = Pool(test_frame, cat_features=cat_features)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (fit_idx, valid_idx) in enumerate(skf.split(frame, y), start=1):
        train_pool = Pool(frame.iloc[fit_idx], y[fit_idx], cat_features=cat_features)
        valid_pool = Pool(frame.iloc[valid_idx], y[valid_idx], cat_features=cat_features)
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        fold_pred = model.predict_proba(valid_pool)[:, 1]
        oof[valid_idx] = fold_pred
        test_pred += model.predict_proba(test_pool)[:, 1]
        fold_scores.append(gini(y[valid_idx], fold_pred))
        best_rounds.append(int(model.get_best_iteration() or params["iterations"]))
        log("  cat fold %d/%d gini=%.5f best_iter=%d" % (fold, folds, fold_scores[-1], best_rounds[-1]))
    test_pred /= folds
    return {
        "oof": oof,
        "test": test_pred,
        "oof_gini": gini(y, oof),
        "fold_gini": fold_scores,
        "mean_best_iteration": float(np.mean(best_rounds)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="both", choices=["xgb", "cat", "both"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rows", type=int, default=0, help="subsample rows (timing)")
    parser.add_argument("--xgb-rounds", type=int, default=2000)
    parser.add_argument("--xgb-eta", type=float, default=0.03)
    parser.add_argument("--xgb-depth", type=int, default=6)
    parser.add_argument("--cat-iterations", type=int, default=2000)
    parser.add_argument("--cat-lr", type=float, default=0.05)
    parser.add_argument("--cat-depth", type=int, default=6)
    parser.add_argument("--cat-l2", type=float, default=3.0)
    parser.add_argument(
        "--cat-max-ctr-complexity",
        type=int,
        default=1,
        help="CatBoost feature-combination depth for target statistics (cost driver)",
    )
    parser.add_argument("--cat-border-count", type=int, default=128)
    parser.add_argument("--cat-one-hot-max-size", type=int, default=2)
    parser.add_argument("--tag", default="")
    parser.add_argument(
        "--params-json",
        default="",
        help="JSON file with tuned params (flat dict, or src/tune_booster.py output whose "
        "'best.params' is used) for the model being trained",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train, test, features, cat_features = load_frames()
    if args.rows:
        train = train.iloc[: args.rows].reset_index(drop=True)
    y = train[TARGET_COL].to_numpy(dtype=np.int8)
    log(
        "features: %d rows x %d columns, %d of them categorical"
        % (len(train), len(features), len(cat_features))
    )

    suffix = ("_%s" % args.tag) if args.tag else ""
    results_path = REPORT_DIR / ("hetero_results%s.json" % suffix)
    # Merge with a previous run so training the models one at a time still leaves a
    # complete record of every model in a single file.
    results = {"models": {}, "folds": args.folds, "seed": args.seed}
    if results_path.exists():
        with open(results_path, encoding="utf-8") as handle:
            previous = json.load(handle)
        results["models"].update(previous.get("models", {}))

    if args.model in ("xgb", "both"):
        x = train[features].to_numpy(dtype=np.float32)
        x_test = test[features].to_numpy(dtype=np.float32)
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "max_depth": args.xgb_depth,
            "eta": args.xgb_eta,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 20,
            "reg_lambda": 1.0,
            "nthread": -1,
            "seed": args.seed,
        }
        if args.params_json:
            with open(args.params_json, encoding="utf-8") as handle:
                tuned = json.load(handle)
            tuned = tuned.get("best", {}).get("params", tuned)
            allowed = {
                "max_depth",
                "eta",
                "subsample",
                "colsample_bytree",
                "min_child_weight",
                "reg_lambda",
                "reg_alpha",
                "gamma",
            }
            applied = {k: v for k, v in tuned.items() if k in allowed}
            if not applied:
                raise SystemExit("no usable XGBoost parameters in %s" % args.params_json)
            params.update(applied)
            log("using tuned XGBoost params: %s" % applied)
        log("training xgboost (%d folds)" % args.folds)
        outcome = train_xgboost(
            x, y, x_test, args.folds, args.seed, params, args.xgb_rounds, 100
        )
        log("xgboost OOF gini = %.5f" % outcome["oof_gini"])
        np.save(OUT_DIR / ("oof_xgb%s.npy" % suffix), outcome["oof"].astype(np.float32))
        np.save(OUT_DIR / ("test_pred_xgb%s.npy" % suffix), outcome["test"].astype(np.float32))
        order = np.argsort(-outcome["importance"])[:10]
        results["models"]["xgb"] = {
            "oof_gini": outcome["oof_gini"],
            "fold_gini": outcome["fold_gini"],
            "mean_best_iteration": outcome["mean_best_iteration"],
            "params": params,
            "top_features": [features[i] for i in order],
        }
        del x, x_test

    if args.model in ("cat", "both"):
        # CatBoost gets the raw descriptors as categorical features; ordered target
        # statistics are computed inside each fold, so there is no leakage.
        cat_train = train[features].copy()
        cat_test = test[features].copy()
        for column in cat_features:
            cat_train[column] = cat_train[column].astype(np.int32)
            cat_test[column] = cat_test[column].astype(np.int32)
        params = {
            "iterations": args.cat_iterations,
            "learning_rate": args.cat_lr,
            "depth": args.cat_depth,
            "l2_leaf_reg": args.cat_l2,
            "max_ctr_complexity": args.cat_max_ctr_complexity,
            "border_count": args.cat_border_count,
            "one_hot_max_size": args.cat_one_hot_max_size,
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "random_seed": args.seed,
            "od_type": "Iter",
            "od_wait": 100,
            "bootstrap_type": "Bernoulli",
            "boosting_type": "Plain",
            "thread_count": -1,
            "verbose": 0,
            "allow_writing_files": False,
        }
        if args.params_json:
            with open(args.params_json, encoding="utf-8") as handle:
                tuned = json.load(handle)
            tuned = tuned.get("best", {}).get("params", tuned)
            allowed = {
                "depth",
                "learning_rate",
                "l2_leaf_reg",
                "random_strength",
                "subsample",
                "rsm",
                "border_count",
            }
            applied = {k: v for k, v in tuned.items() if k in allowed}
            if not applied:
                raise SystemExit("no usable CatBoost parameters in %s" % args.params_json)
            params.update(applied)
            log("using tuned CatBoost params: %s" % applied)
        log("training catboost (%d folds, %d categorical features)" % (args.folds, len(cat_features)))
        outcome = train_catboost(
            cat_train, y, cat_test, cat_features, args.folds, args.seed, params
        )
        log("catboost OOF gini = %.5f" % outcome["oof_gini"])
        np.save(OUT_DIR / ("oof_cat%s.npy" % suffix), outcome["oof"].astype(np.float32))
        np.save(OUT_DIR / ("test_pred_cat%s.npy" % suffix), outcome["test"].astype(np.float32))
        results["models"]["cat"] = {
            "oof_gini": outcome["oof_gini"],
            "fold_gini": outcome["fold_gini"],
            "mean_best_iteration": outcome["mean_best_iteration"],
            "params": params,
            "categorical_features": cat_features,
        }

    with open(results_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    log("wrote %s" % results_path)

    print("\n%-10s %10s" % ("model", "oof gini"))
    for name, payload in results["models"].items():
        print("%-10s %10.5f" % (name, payload["oof_gini"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
