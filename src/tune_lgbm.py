"""Random search over LightGBM hyperparameters for the delivered feature set.

The search runs on a stratified subsample with fewer folds to stay cheap, then the
winning configuration is validated on the full training set by ``train_baseline.py``
(or ``train_hetero.py --model lgbm``), which is the number that actually counts.

Usage
-----
    python src/tune_lgbm.py --trials 20 --rows 200000 --folds 3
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

# Reference configuration used everywhere else in this project.
BASELINE_PARAMS = {
    "num_leaves": 31,
    "learning_rate": 0.03,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "min_child_samples": 80,
    "lambda_l1": 0.0,
    "lambda_l2": 1.0,
}


def log(message: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), message), flush=True)


def gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return 2.0 * roc_auc_score(y_true, y_score) - 1.0


def sample_params(rng: np.random.Generator) -> dict:
    """Draw a configuration from the search space (log-uniform where it matters)."""
    return {
        "num_leaves": int(np.exp(rng.uniform(np.log(15), np.log(255)))),
        "learning_rate": float(np.exp(rng.uniform(np.log(0.015), np.log(0.1)))),
        "feature_fraction": float(rng.uniform(0.4, 0.95)),
        "bagging_fraction": float(rng.uniform(0.6, 0.95)),
        "min_child_samples": int(np.exp(rng.uniform(np.log(20), np.log(400)))),
        "lambda_l1": float(np.exp(rng.uniform(np.log(0.05), np.log(10)))),
        "lambda_l2": float(np.exp(rng.uniform(np.log(0.05), np.log(50)))),
    }


def evaluate(
    x: np.ndarray,
    y: np.ndarray,
    params: dict,
    folds: int,
    seed: int,
    n_estimators: int,
    early_stopping: int,
) -> dict:
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold

    full = dict(
        params,
        objective="binary",
        metric="auc",
        bagging_freq=1,
        verbosity=-1,
        num_threads=0,
        seed=seed,
    )
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    rounds = []
    for fit_idx, valid_idx in skf.split(x, y):
        model = lgb.train(
            full,
            lgb.Dataset(x[fit_idx], label=y[fit_idx]),
            num_boost_round=n_estimators,
            valid_sets=[lgb.Dataset(x[valid_idx], label=y[valid_idx])],
            callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
        )
        oof[valid_idx] = model.predict(x[valid_idx], num_iteration=model.best_iteration)
        rounds.append(model.best_iteration)
    return {"oof_gini": gini(y, oof), "mean_best_iteration": float(np.mean(rounds))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--rows", type=int, default=200000)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--estimators", type=int, default=800)
    parser.add_argument("--early-stopping", type=int, default=60)
    parser.add_argument(
        "--optuna",
        action="store_true",
        help="use Optuna's TPE sampler when the package is importable",
    )
    args = parser.parse_args()

    frame = pd.read_parquet(OUT_DIR / "train_features.parquet")
    if args.rows and args.rows < len(frame):
        frame = frame.sample(n=args.rows, random_state=args.seed).reset_index(drop=True)
    features = [c for c in frame.columns if c not in (ID_COL, TARGET_COL)]
    x = frame[features].to_numpy(dtype=np.float32)
    y = frame[TARGET_COL].to_numpy(dtype=np.int8)
    log("tuning on %d rows x %d features, %d trials" % (len(y), len(features), args.trials))

    # Reference point on exactly this subsample, so the search result is comparable.
    reference = evaluate(
        x, y, BASELINE_PARAMS, args.folds, args.seed, args.estimators, args.early_stopping
    )
    log("reference params: gini=%.5f (best_iter %.0f)" % (reference["oof_gini"], reference["mean_best_iteration"]))

    trials, best = [], {"params": dict(BASELINE_PARAMS), "oof_gini": reference["oof_gini"]}
    rng = np.random.default_rng(args.seed)

    sampler = None
    if args.optuna:
        try:
            import optuna

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            sampler = optuna.samplers.TPESampler(seed=args.seed)
            log("optuna %s available: using TPE sampling" % optuna.__version__)
        except Exception as exc:  # pragma: no cover - depends on the environment
            log("optuna unavailable (%s): falling back to random search" % exc)

    study = None
    if sampler is not None:
        import optuna

        study = optuna.create_study(direction="maximize", sampler=sampler)

    for trial_index in range(1, args.trials + 1):
        if study is None:
            params = sample_params(rng)
            trial = None
        else:
            import optuna

            trial = study.ask()
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.1, log=True),
                "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 0.95),
                "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 0.95),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 400, log=True),
                "lambda_l1": trial.suggest_float("lambda_l1", 0.05, 10, log=True),
                "lambda_l2": trial.suggest_float("lambda_l2", 0.05, 50, log=True),
            }
        outcome = evaluate(
            x, y, params, args.folds, args.seed, args.estimators, args.early_stopping
        )
        record = {"trial": trial_index, "params": params, **outcome}
        trials.append(record)
        log(
            "trial %2d/%d gini=%.5f (best_iter %.0f) leaves=%d lr=%.3f ff=%.2f mcs=%d"
            % (
                trial_index,
                args.trials,
                outcome["oof_gini"],
                outcome["mean_best_iteration"],
                params["num_leaves"],
                params["learning_rate"],
                params["feature_fraction"],
                params["min_child_samples"],
            )
        )
        if outcome["oof_gini"] > best["oof_gini"]:
            best = {"params": params, "oof_gini": outcome["oof_gini"], "trial": trial_index}
        if study is not None:
            study.tell(trial, outcome["oof_gini"])

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "subsample_rows": int(len(y)),
        "folds": args.folds,
        "seed": args.seed,
        "reference": {"params": BASELINE_PARAMS, **reference},
        "best": best,
        "trials": trials,
        "sampler": "tpe" if study is not None else "random",
    }
    path = REPORT_DIR / "lgbm_tuning.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    log("wrote %s" % path)
    log(
        "best trial %d: gini=%.5f vs reference %.5f on the same subsample"
        % (best.get("trial", 0), best["oof_gini"], reference["oof_gini"])
    )
    print(json.dumps(best["params"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
