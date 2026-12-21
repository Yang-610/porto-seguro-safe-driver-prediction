"""Train baseline models on the engineered features and write a submission file.

Two models are built with the same fold structure so their out-of-fold predictions can
be compared and blended:

* ``lgbm`` - LightGBM on the recommended tree feature set (raw columns + missing flags),
  bagged over several seeds and folds.
* ``lr``   - logistic regression on the set that additionally carries the out-of-fold
  target encodings, which is where those encodings earn their place.

Out-of-fold predictions are written to ``data/processed/`` so the models can be stacked
later, and the final submission goes to ``submissions/``.

Usage
-----
    python src/train_baseline.py                      # both models, 5 folds, 3 seeds
    python src/train_baseline.py --model lgbm --rows 100000   # quick smoke test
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
SUBMISSION_DIR = ROOT / "submissions"
ID_COL, TARGET_COL = "id", "target"


def log(message: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), message), flush=True)


def gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return 2.0 * roc_auc_score(y_true, y_score) - 1.0


def rank_normalize(values: np.ndarray) -> np.ndarray:
    """Map scores to [0, 1] by rank - the usual way to blend across model scales."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks / max(1, len(values) - 1)


def load_features(tag: str):
    train = pd.read_parquet(OUT_DIR / ("train_features%s.parquet" % tag))
    test = pd.read_parquet(OUT_DIR / ("test_features%s.parquet" % tag))
    features = [c for c in train.columns if c not in (ID_COL, TARGET_COL)]
    return (
        train[features].to_numpy(dtype=np.float32),
        train[TARGET_COL].to_numpy(dtype=np.int8),
        test[features].to_numpy(dtype=np.float32),
        test[ID_COL].to_numpy(),
        features,
    )


def train_lgbm(
    x: np.ndarray,
    y: np.ndarray,
    x_test: np.ndarray,
    folds: int,
    seeds: list[int],
    params: dict,
    n_estimators: int,
    early_stopping: int,
) -> dict:
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold

    oof = np.zeros(len(y), dtype=np.float64)
    test_pred = np.zeros(len(x_test), dtype=np.float64)
    fold_scores, best_rounds = [], []
    importance = np.zeros(x.shape[1])
    n_models = 0

    for seed in seeds:
        seed_params = dict(params, seed=seed, bagging_seed=seed + 1, feature_fraction_seed=seed + 2)
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (fit_idx, valid_idx) in enumerate(skf.split(x, y), start=1):
            model = lgb.train(
                seed_params,
                lgb.Dataset(x[fit_idx], label=y[fit_idx]),
                num_boost_round=n_estimators,
                valid_sets=[lgb.Dataset(x[valid_idx], label=y[valid_idx])],
                callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
            )
            fold_pred = model.predict(x[valid_idx], num_iteration=model.best_iteration)
            oof[valid_idx] += fold_pred
            test_pred += model.predict(x_test, num_iteration=model.best_iteration)
            fold_scores.append(gini(y[valid_idx], fold_pred))
            best_rounds.append(model.best_iteration)
            importance += model.feature_importance(importance_type="gain")
            n_models += 1
            log(
                "  lgbm seed %d fold %d/%d gini=%.5f best_iter=%d"
                % (seed, fold, folds, fold_scores[-1], model.best_iteration)
            )

    oof /= len(seeds)
    test_pred /= n_models
    return {
        "oof": oof,
        "test": test_pred,
        "oof_gini": gini(y, oof),
        "fold_gini": fold_scores,
        "mean_best_iteration": float(np.mean(best_rounds)),
        "importance": importance,
    }


def train_logreg(
    x: np.ndarray,
    y: np.ndarray,
    x_test: np.ndarray,
    folds: int,
    seed: int,
    max_iter: int,
    C: float,
) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    oof = np.zeros(len(y), dtype=np.float64)
    test_pred = np.zeros(len(x_test), dtype=np.float64)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_scores = []
    for fold, (fit_idx, valid_idx) in enumerate(skf.split(x, y), start=1):
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("lr", LogisticRegression(max_iter=max_iter, C=C, solver="lbfgs")),
            ]
        )
        model.fit(x[fit_idx], y[fit_idx])
        oof[valid_idx] = model.predict_proba(x[valid_idx])[:, 1]
        test_pred += model.predict_proba(x_test)[:, 1]
        fold_scores.append(gini(y[valid_idx], oof[valid_idx]))
        log("  lr fold %d/%d gini=%.5f" % (fold, folds, fold_scores[-1]))
    test_pred /= folds
    return {
        "oof": oof,
        "test": test_pred,
        "oof_gini": gini(y, oof),
        "fold_gini": fold_scores,
    }


def best_blend(y: np.ndarray, oof_a: np.ndarray, oof_b: np.ndarray) -> dict:
    """Grid-search the rank-average weight of two model OOF predictions."""
    rank_a, rank_b = rank_normalize(oof_a), rank_normalize(oof_b)
    best = {"weight_lgbm": 1.0, "gini": gini(y, oof_a)}
    for weight in np.arange(0.0, 1.0001, 0.05):
        score = gini(y, weight * rank_a + (1 - weight) * rank_b)
        if score > best["gini"]:
            best = {"weight_lgbm": float(round(weight, 2)), "gini": float(score)}
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="both", choices=["lgbm", "lr", "both"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", default="42,7,2024")
    parser.add_argument("--estimators", type=int, default=1500)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--feature-fraction", type=float, default=0.8)
    parser.add_argument("--bagging-fraction", type=float, default=0.8)
    parser.add_argument("--min-child-samples", type=int, default=80)
    parser.add_argument("--early-stopping", type=int, default=100)
    parser.add_argument("--lr-max-iter", type=int, default=300)
    parser.add_argument("--lr-c", type=float, default=1.0)
    parser.add_argument("--rows", type=int, default=0, help="subsample rows (smoke test)")
    parser.add_argument(
        "--params-json",
        default="",
        help="JSON file with tuned LightGBM params (a flat dict or the output of "
        "src/tune_lgbm.py, whose 'best.params' entry is used)",
    )
    parser.add_argument(
        "--tag", default="", help="suffix for the prediction/submission file names"
    )
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    suffix = ("_%s" % args.tag) if args.tag else ""

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    x, y, x_test, test_ids, features = load_features("")
    if args.rows:
        x, y = x[: args.rows], y[: args.rows]
    log("tree feature set: %d rows x %d features" % (len(y), len(features)))

    results: dict = {"n_train": int(len(y)), "folds": args.folds, "seeds": seeds, "models": {}}
    predictions: dict[str, dict] = {}

    if args.model in ("lgbm", "both"):
        params = {
            "objective": "binary",
            "metric": "auc",
            "num_leaves": args.num_leaves,
            "learning_rate": args.learning_rate,
            "feature_fraction": args.feature_fraction,
            "bagging_fraction": args.bagging_fraction,
            "bagging_freq": 1,
            "min_child_samples": args.min_child_samples,
            "lambda_l2": 1.0,
            "verbosity": -1,
            "num_threads": 0,
        }
        if args.params_json:
            with open(args.params_json, encoding="utf-8") as handle:
                tuned = json.load(handle)
            tuned = tuned.get("best", {}).get("params", tuned)
            allowed = {
                "num_leaves",
                "learning_rate",
                "feature_fraction",
                "bagging_fraction",
                "min_child_samples",
                "lambda_l1",
                "lambda_l2",
            }
            applied = {k: v for k, v in tuned.items() if k in allowed}
            if not applied:
                raise SystemExit("no usable LightGBM parameters found in %s" % args.params_json)
            params.update(applied)
            log("using tuned params from %s: %s" % (args.params_json, applied))
        log("training lgbm (%d seeds x %d folds)" % (len(seeds), args.folds))
        outcome = train_lgbm(
            x, y, x_test, args.folds, seeds, params, args.estimators, args.early_stopping
        )
        log("lgbm OOF gini = %.5f" % outcome["oof_gini"])
        predictions["lgbm"] = outcome
        results["models"]["lgbm"] = {
            k: v for k, v in outcome.items() if k not in ("oof", "test", "importance")
        }
        results["models"]["lgbm"]["params"] = params
        top = np.argsort(-outcome["importance"])[:10]
        results["models"]["lgbm"]["top_features"] = [
            features[i] for i in top
        ]
        np.save(OUT_DIR / ("oof_lgbm%s.npy" % suffix), outcome["oof"].astype(np.float32))
        np.save(OUT_DIR / ("test_pred_lgbm%s.npy" % suffix), outcome["test"].astype(np.float32))

    if args.model in ("lr", "both"):
        xl, yl, xl_test, test_ids_l, features_l = load_features("_linear")
        if args.rows:
            xl, yl = xl[: args.rows], yl[: args.rows]
        assert np.array_equal(test_ids_l, test_ids), "test id order differs between feature sets"
        log("linear feature set: %d rows x %d features" % (len(features_l), len(features_l)))
        outcome = train_logreg(
            xl, yl, xl_test, args.folds, seeds[0], args.lr_max_iter, args.lr_c
        )
        log("lr OOF gini = %.5f" % outcome["oof_gini"])
        predictions["lr"] = outcome
        results["models"]["lr"] = {
            k: v for k, v in outcome.items() if k not in ("oof", "test")
        }
        results["models"]["lr"]["n_features"] = len(features_l)
        np.save(OUT_DIR / ("oof_lr%s.npy" % suffix), outcome["oof"].astype(np.float32))
        np.save(OUT_DIR / ("test_pred_lr%s.npy" % suffix), outcome["test"].astype(np.float32))
        del xl, xl_test

    if args.model == "both":
        blend = best_blend(y, predictions["lgbm"]["oof"], predictions["lr"]["oof"])
        log(
            "best rank blend: %.2f * lgbm + %.2f * lr -> OOF gini %.5f"
            % (blend["weight_lgbm"], 1 - blend["weight_lgbm"], blend["gini"])
        )
        results["blend"] = blend
        blended_test = blend["weight_lgbm"] * rank_normalize(
            predictions["lgbm"]["test"]
        ) + (1 - blend["weight_lgbm"]) * rank_normalize(predictions["lr"]["test"])
        # Rank averaging removes the model scale; rescale to the observed base rate so
        # the submission keeps the usual probability-like interpretation.
        blended_test = blended_test * float(y.mean()) / max(blended_test.mean(), 1e-9)
        submission = pd.DataFrame({ID_COL: test_ids, TARGET_COL: blended_test})
        path = SUBMISSION_DIR / ("submission_blend%s.csv" % suffix)
        submission.to_csv(path, index=False)
        log("wrote %s" % path)

    # The single-model submission is written as well: it is the safer default if the
    # blend weight was tuned on a small sample.
    if "lgbm" in predictions:
        submission = pd.DataFrame(
            {ID_COL: test_ids, TARGET_COL: predictions["lgbm"]["test"]}
        )
        path = SUBMISSION_DIR / ("submission_lgbm%s.csv" % suffix)
        submission.to_csv(path, index=False)
        log("wrote %s" % path)

    with open(REPORT_DIR / ("baseline_results%s.json" % suffix), "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    log("wrote %s" % (REPORT_DIR / ("baseline_results%s.json" % suffix)))

    print("\n%-8s %10s" % ("model", "oof gini"))
    for name, outcome in predictions.items():
        print("%-8s %10.5f" % (name, outcome["oof_gini"]))
    if "blend" in results:
        print("%-8s %10.5f   (weight_lgbm=%.2f)" % ("blend", results["blend"]["gini"], results["blend"]["weight_lgbm"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
