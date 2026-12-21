"""Diverse base models driven by the community findings.

Two ideas from the competition write-ups are implemented here:

1. **Resampling as a diversity source.** The 18th place solution reports that mixing
   resampling strategies pushed their stack from the top 100 into the top 20, and that
   diversity mattered more than single-model quality. We therefore train the same
   gradient booster with (a) a positive-class weight and (b) negative downsampling,
   which move the decision boundary and decorrelate the models.
2. **Multiple categorical representations.** The same write-up lists one-hot, target
   encoding and entity embeddings as deliberate diversity axes, so the wide block set
   (one-hot + target encodings) is trained as a separate member next to the raw one.

Everything is evaluated on the same 5-fold split as the other models so the predictions
can be stacked directly.

Usage
-----
    python src/train_variants.py --variants lgbm_bal,lgbm_neg50,lgbm_ohe,xgb_bal --folds 5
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
    # name: feature set tag, model, resampling, parameter
    "lgbm_bal": ("", "lgbm", "weight", 5.0),
    "lgbm_bal20": ("", "lgbm", "weight", 20.0),
    "lgbm_neg50": ("", "lgbm", "downsample", 0.5),
    "lgbm_neg75": ("", "lgbm", "downsample", 0.75),
    "lgbm_ohe": ("_all", "lgbm", None, 0.0),
    "xgb_bal": ("", "xgb", "weight", 5.0),
    # A completely different model family: random-split trees without boosting.
    "et_ohe": ("_all", "et", None, 0.0),
    "et_raw": ("", "et", None, 0.0),
}


def log(message: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), message), flush=True)


def gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return 2.0 * roc_auc_score(y_true, y_score) - 1.0


def load_params() -> dict:
    path = REPORT_DIR / "lgbm_tuning.json"
    if path.exists():
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)["best"]["params"]
    return {
        "num_leaves": 31,
        "learning_rate": 0.03,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "min_child_samples": 80,
        "lambda_l1": 0.0,
        "lambda_l2": 1.0,
    }


def subsample_negatives(fit_idx: np.ndarray, y: np.ndarray, keep: float, rng) -> np.ndarray:
    """Keep every positive plus a random `keep` fraction of the negatives."""
    positives = fit_idx[y[fit_idx] == 1]
    negatives = fit_idx[y[fit_idx] == 0]
    chosen = rng.choice(negatives, size=int(round(len(negatives) * keep)), replace=False)
    return np.concatenate([positives, chosen])


def run_variant(
    name: str,
    spec: tuple,
    frames: dict,
    folds: int,
    seed: int,
    params: dict,
    estimators: int,
    early_stopping: int,
) -> dict:
    from sklearn.model_selection import StratifiedKFold

    feature_tag, model_kind, resample, amount = spec
    train, test, features = frames[feature_tag]
    y = train[TARGET_COL].to_numpy(dtype=np.int8)
    x = train[features].to_numpy(dtype=np.float32)
    x_test = test[features].to_numpy(dtype=np.float32)

    import lightgbm as lgb

    booster_params = dict(
        params,
        objective="binary",
        metric="auc",
        bagging_freq=1,
        verbosity=-1,
        num_threads=0,
        seed=seed,
    )
    if model_kind == "et":
        from sklearn.ensemble import ExtraTreesClassifier

        oof = np.zeros(len(y), dtype=np.float64)
        test_pred = np.zeros(len(x_test), dtype=np.float64)
        fold_scores = []
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (fit_idx, valid_idx) in enumerate(skf.split(x, y), start=1):
            model = ExtraTreesClassifier(
                n_estimators=400,
                max_features=0.4,
                min_samples_leaf=20,
                n_jobs=-1,
                random_state=seed,
            )
            model.fit(x[fit_idx], y[fit_idx])
            fold_pred = model.predict_proba(x[valid_idx])[:, 1]
            oof[valid_idx] = fold_pred
            test_pred += model.predict_proba(x_test)[:, 1]
            fold_scores.append(gini(y[valid_idx], fold_pred))
            log(
                "  %-11s fold %d/%d gini=%.5f (extra trees)"
                % (name, fold, folds, fold_scores[-1])
            )
        test_pred /= folds
        np.save(OUT_DIR / ("oof_%s.npy" % name), oof.astype(np.float32))
        np.save(OUT_DIR / ("test_pred_%s.npy" % name), test_pred.astype(np.float32))
        result = {
            "name": name,
            "feature_set": feature_tag or "recommended",
            "n_features": len(features),
            "model": model_kind,
            "resample": resample,
            "amount": amount,
            "oof_gini": gini(y, oof),
            "fold_gini": fold_scores,
            "mean_best_iteration": 0.0,
        }
        log("  %-11s OOF gini = %.5f" % (name, result["oof_gini"]))
        return result

    if model_kind == "xgb":
        import xgboost as xgb

        booster_params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "max_depth": 6,
            "eta": params.get("learning_rate", 0.03),
            "subsample": params.get("bagging_fraction", 0.8),
            "colsample_bytree": params.get("feature_fraction", 0.8),
            "min_child_weight": 20,
            "reg_lambda": params.get("lambda_l2", 1.0),
            "nthread": -1,
            "seed": seed,
        }

    weights = None
    if resample == "weight":
        # Use explicit sample weights rather than scale_pos_weight: the same mechanism
        # then works identically for both boosters.
        weights = np.where(y == 1, amount, 1.0).astype(np.float32)

    oof = np.zeros(len(y), dtype=np.float64)
    test_pred = np.zeros(len(x_test), dtype=np.float64)
    fold_scores, best_rounds = [], []
    rng = np.random.default_rng(seed)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (fit_idx, valid_idx) in enumerate(skf.split(x, y), start=1):
        if resample == "downsample":
            fit_idx = subsample_negatives(fit_idx, y, amount, rng)
            weights = None
        if model_kind == "xgb":
            dtrain = xgb.DMatrix(x[fit_idx], label=y[fit_idx],
                                 weight=None if weights is None else weights[fit_idx])
            dvalid = xgb.DMatrix(x[valid_idx], label=y[valid_idx])
            booster = xgb.train(
                booster_params, dtrain, num_boost_round=estimators,
                evals=[(dvalid, "valid")], early_stopping_rounds=early_stopping,
                verbose_eval=False,
            )
            best = booster.best_iteration
            fold_pred = booster.predict(dvalid, iteration_range=(0, best + 1))
            test_pred += booster.predict(
                xgb.DMatrix(x_test), iteration_range=(0, best + 1)
            )
            best_rounds.append(best + 1)
        else:
            model = lgb.train(
                booster_params,
                lgb.Dataset(
                    x[fit_idx],
                    label=y[fit_idx],
                    weight=None if weights is None else weights[fit_idx],
                ),
                num_boost_round=estimators,
                valid_sets=[lgb.Dataset(x[valid_idx], label=y[valid_idx])],
                callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
            )
            fold_pred = model.predict(x[valid_idx], num_iteration=model.best_iteration)
            test_pred += model.predict(x_test, num_iteration=model.best_iteration)
            best_rounds.append(model.best_iteration)
        oof[valid_idx] = fold_pred
        fold_scores.append(gini(y[valid_idx], fold_pred))
        log(
            "  %-11s fold %d/%d gini=%.5f best_iter=%d"
            % (name, fold, folds, fold_scores[-1], best_rounds[-1])
        )

    test_pred /= folds
    np.save(OUT_DIR / ("oof_%s.npy" % name), oof.astype(np.float32))
    np.save(OUT_DIR / ("test_pred_%s.npy" % name), test_pred.astype(np.float32))
    result = {
        "name": name,
        "feature_set": feature_tag or "recommended",
        "n_features": len(features),
        "model": model_kind,
        "resample": resample,
        "amount": amount,
        "oof_gini": gini(y, oof),
        "fold_gini": fold_scores,
        "mean_best_iteration": float(np.mean(best_rounds)),
    }
    log("  %-11s OOF gini = %.5f" % (name, result["oof_gini"]))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--estimators", type=int, default=3000)
    parser.add_argument("--early-stopping", type=int, default=100)
    args = parser.parse_args()

    wanted = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in wanted if v not in VARIANTS]
    if unknown:
        raise SystemExit("unknown variants: %s" % unknown)

    needed_tags = {VARIANTS[v][0] for v in wanted}
    frames = {}
    for tag in needed_tags:
        train = pd.read_parquet(OUT_DIR / ("train_features%s.parquet" % tag))
        test = pd.read_parquet(OUT_DIR / ("test_features%s.parquet" % tag))
        features = [c for c in train.columns if c not in (ID_COL, TARGET_COL)]
        frames[tag] = (train, test, features)
        log("loaded feature set '%s': %d columns" % (tag or "recommended", len(features)))

    params = load_params()
    log("base params: %s" % params)
    results = []
    for name in wanted:
        log("training %s" % name)
        results.append(
            run_variant(
                name,
                VARIANTS[name],
                frames,
                args.folds,
                args.seed,
                params,
                args.estimators,
                args.early_stopping,
            )
        )

    path = REPORT_DIR / "variant_results.json"
    # Merge with earlier runs so training members in batches still leaves one complete
    # record of every variant.
    previous = {}
    if path.exists():
        with open(path, encoding="utf-8") as handle:
            previous = {row["name"]: row for row in json.load(handle).get("variants", [])}
    for row in results:
        previous[row["name"]] = row
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            {"folds": args.folds, "seed": args.seed, "variants": list(previous.values())},
            handle,
            indent=2,
        )
    log("wrote %s" % path)

    print("\n%-12s %10s %10s" % ("variant", "features", "oof gini"))
    for row in results:
        print("%-12s %10d %10.5f" % (row["name"], row["n_features"], row["oof_gini"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
