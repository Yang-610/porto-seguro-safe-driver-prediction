"""Random search for the XGBoost and CatBoost members of the ensemble.

The first round of tuning only covered LightGBM, yet XGBoost and CatBoost together take
about 28% of the blend weight while running on near-default parameters. This script
searches their spaces on a stratified subsample with fewer folds - the same protocol
used for LightGBM - and always evaluates the current default configuration on that exact
subsample first, so the search result is directly comparable to the status quo.

Usage
-----
    python src/tune_booster.py --model xgb --trials 20
    python src/tune_booster.py --model cat --trials 12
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

# The configurations the ensemble currently uses (see src/train_hetero.py).
REFERENCE = {
    "xgb": {
        "max_depth": 6,
        "eta": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 20,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
    },
    "cat": {
        "depth": 6,
        "learning_rate": 0.08,
        "l2_leaf_reg": 3.0,
        "random_strength": 1.0,
        "subsample": 0.8,
        "rsm": 1.0,
        "border_count": 64,
    },
}


def log(message: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), message), flush=True)


def gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return 2.0 * roc_auc_score(y_true, y_score) - 1.0


def sample_params(kind: str, rng) -> dict:
    if kind == "xgb":
        return {
            "max_depth": int(rng.integers(3, 10)),
            "eta": float(np.exp(rng.uniform(np.log(0.02), np.log(0.08)))),
            "subsample": float(rng.uniform(0.6, 1.0)),
            "colsample_bytree": float(rng.uniform(0.3, 0.9)),
            "min_child_weight": float(np.exp(rng.uniform(np.log(5), np.log(100)))),
            "reg_lambda": float(np.exp(rng.uniform(np.log(0.5), np.log(50)))),
            "reg_alpha": float(np.exp(rng.uniform(np.log(0.01), np.log(10)))),
            "gamma": float(rng.uniform(0.0, 2.0)),
        }
    return {
        "depth": int(rng.integers(4, 9)),
        "learning_rate": float(np.exp(rng.uniform(np.log(0.04), np.log(0.15)))),
        "l2_leaf_reg": float(np.exp(rng.uniform(np.log(1), np.log(30)))),
        "random_strength": float(np.exp(rng.uniform(np.log(0.1), np.log(5)))),
        "subsample": float(rng.uniform(0.6, 1.0)),
        "rsm": float(rng.uniform(0.5, 1.0)),
        "border_count": int(rng.choice([64, 128])),
    }


def evaluate(
    kind: str,
    params: dict,
    x: np.ndarray,
    y: np.ndarray,
    folds: int,
    seed: int,
    max_rounds: int,
    early_stopping: int,
) -> dict:
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    rounds = []

    if kind == "xgb":
        import xgboost as xgb

        booster_params = dict(
            params,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            nthread=-1,
            seed=seed,
        )
        for fit_idx, valid_idx in skf.split(x, y):
            booster = xgb.train(
                booster_params,
                xgb.DMatrix(x[fit_idx], label=y[fit_idx]),
                num_boost_round=max_rounds,
                evals=[(xgb.DMatrix(x[valid_idx], label=y[valid_idx]), "valid")],
                early_stopping_rounds=early_stopping,
                verbose_eval=False,
            )
            best = booster.best_iteration
            oof[valid_idx] = booster.predict(
                xgb.DMatrix(x[valid_idx]), iteration_range=(0, best + 1)
            )
            rounds.append(best + 1)
    else:
        from catboost import CatBoostClassifier, Pool

        cat_params = dict(
            params,
            loss_function="Logloss",
            eval_metric="AUC",
            iterations=max_rounds,
            od_type="Iter",
            od_wait=early_stopping,
            bootstrap_type="Bernoulli",
            boosting_type="Plain",
            max_ctr_complexity=1,
            one_hot_max_size=2,
            thread_count=-1,
            verbose=0,
            allow_writing_files=False,
            random_seed=seed,
        )
        for fit_idx, valid_idx in skf.split(x, y):
            model = CatBoostClassifier(**cat_params)
            model.fit(
                Pool(x[fit_idx], y[fit_idx]),
                eval_set=Pool(x[valid_idx], y[valid_idx]),
                use_best_model=True,
            )
            oof[valid_idx] = model.predict_proba(Pool(x[valid_idx]))[:, 1]
            rounds.append(int(model.get_best_iteration() or max_rounds))

    return {"oof_gini": gini(y, oof), "mean_best_iteration": float(np.mean(rounds))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["xgb", "cat"])
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--rows", type=int, default=200000)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=0, help="0 = per-model default")
    parser.add_argument("--early-stopping", type=int, default=0, help="0 = per-model default")
    args = parser.parse_args()

    kind = args.model
    max_rounds = args.rounds or (1200 if kind == "xgb" else 600)
    early_stopping = args.early_stopping or (60 if kind == "xgb" else 40)

    frame = pd.read_parquet(OUT_DIR / "train_features.parquet")
    if args.rows and args.rows < len(frame):
        frame = frame.sample(n=args.rows, random_state=args.seed).reset_index(drop=True)
    features = [c for c in frame.columns if c not in (ID_COL, TARGET_COL)]
    x = frame[features].to_numpy(dtype=np.float32)
    y = frame[TARGET_COL].to_numpy(dtype=np.int8)
    log(
        "%s search on %d rows x %d features, %d trials, %d folds, max_rounds=%d"
        % (kind, len(y), len(features), args.trials, args.folds, max_rounds)
    )

    reference = evaluate(
        kind, REFERENCE[kind], x, y, args.folds, args.seed, max_rounds, early_stopping
    )
    log(
        "reference (current) config: gini=%.5f (best_iter %.0f)"
        % (reference["oof_gini"], reference["mean_best_iteration"])
    )

    rng = np.random.default_rng(args.seed)
    trials = []
    best = {"params": dict(REFERENCE[kind]), "oof_gini": reference["oof_gini"], "trial": 0}
    for index in range(1, args.trials + 1):
        params = sample_params(kind, rng)
        outcome = evaluate(
            kind, params, x, y, args.folds, args.seed, max_rounds, early_stopping
        )
        trials.append({"trial": index, "params": params, **outcome})
        log(
            "trial %2d/%d gini=%.5f (best_iter %.0f) %s"
            % (
                index,
                args.trials,
                outcome["oof_gini"],
                outcome["mean_best_iteration"],
                json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in params.items()}),
            )
        )
        if outcome["oof_gini"] > best["oof_gini"]:
            best = {"params": params, "oof_gini": outcome["oof_gini"], "trial": index}

    path = REPORT_DIR / ("%s_tuning.json" % kind)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "model": kind,
                "subsample_rows": int(len(y)),
                "folds": args.folds,
                "seed": args.seed,
                "max_rounds": max_rounds,
                "reference": {"params": REFERENCE[kind], **reference},
                "best": best,
                "trials": trials,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    log("wrote %s" % path)
    log(
        "best trial %d: %.5f vs current %.5f on the same subsample"
        % (best["trial"], best["oof_gini"], reference["oof_gini"])
    )
    print(json.dumps(best["params"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
