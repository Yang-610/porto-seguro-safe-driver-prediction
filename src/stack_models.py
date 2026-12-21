"""Compare combination strategies for the base models, with honest OOF estimates.

Community findings for this competition disagree in an interesting way: the winner
reported that *nonlinear stacking failed* and that even tuning linear weights failed,
ending with a plain average of 6 models; the 18th place solution instead used a logistic
regression meta-learner over 16 diverse models. Both are cheap to test here, so this
script evaluates four strategies head to head on the same out-of-fold predictions:

1. best single model
2. simple average of rank-normalised predictions (the winner's choice)
3. weighted greedy rank blend
4. logistic regression meta-learner on the OOF predictions

The meta-learner is scored with nested cross-validation over the OOF rows: the stacker is
fit on 4/5 of the rows and evaluated on the held-out 1/5, so its score is not inflated by
fitting and evaluating on the same predictions.

Usage
-----
    python src/stack_models.py --write --name stacked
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
RAW_DIR = ROOT / "porto-seguro-safe-driver-prediction"
ID_COL, TARGET_COL = "id", "target"


def log(message: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), message), flush=True)


def gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return 2.0 * roc_auc_score(y_true, y_score) - 1.0


def rank_normalize(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks / max(1, len(values) - 1)


def load_predictions(exclude: set[str], n_rows: int, n_test: int) -> dict[str, dict]:
    """Load every model that has matching OOF and test predictions on disk.

    Predictions from quick smoke/probe runs are deliberately ignored: their row counts do
    not match the full training set, and mixing them in would silently corrupt the blend.
    """
    models = {}
    for oof_path in sorted(OUT_DIR.glob("oof_*.npy")):
        name = oof_path.stem[len("oof_") :]
        test_path = OUT_DIR / ("test_pred_%s.npy" % name)
        if name in exclude or not test_path.exists():
            continue
        oof = np.load(oof_path)
        test = np.load(test_path)
        if len(oof) != n_rows or len(test) != n_test:
            log(
                "  skip %-16s row count mismatch (%d/%d vs %d/%d)"
                % (name, len(oof), len(test), n_rows, n_test)
            )
            continue
        models[name] = {"oof": oof.astype(np.float64), "test": test.astype(np.float64)}
    return models


def greedy_weights(y: np.ndarray, ranks: dict[str, np.ndarray], max_steps: int, min_gain: float):
    weight_grid = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
    single = {name: gini(y, values) for name, values in ranks.items()}
    best_name = max(single, key=single.get)
    weights = {name: 0.0 for name in ranks}
    weights[best_name] = 1.0
    current = ranks[best_name].copy()
    score = single[best_name]
    for _ in range(max_steps - 1):
        best = (-1.0, None, None, None, None)
        for name, values in ranks.items():
            for weight in weight_grid:
                candidate = (1 - weight) * current + weight * values
                candidate_score = gini(y, candidate)
                gain = candidate_score - score
                if gain > best[0]:
                    best = (gain, name, weight, candidate, candidate_score)
        if best[0] < min_gain:
            break
        _, name, weight, current, score = best
        weights = {k: v * (1 - weight) for k, v in weights.items()}
        weights[name] += weight
    return {k: v for k, v in weights.items() if v > 1e-9}, score


def stack_logreg(
    y: np.ndarray,
    oof_matrix: np.ndarray,
    test_matrix: np.ndarray,
    folds: int,
    seed: int,
    C: float,
) -> dict:
    """Nested-CV scored logistic regression stacker."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof_pred = np.zeros(len(y), dtype=np.float64)
    for fit_idx, valid_idx in skf.split(oof_matrix, y):
        model = Pipeline(
            [("scale", StandardScaler()), ("lr", LogisticRegression(C=C, max_iter=1000))]
        )
        model.fit(oof_matrix[fit_idx], y[fit_idx])
        oof_pred[valid_idx] = model.predict_proba(oof_matrix[valid_idx])[:, 1]
    final = Pipeline(
        [("scale", StandardScaler()), ("lr", LogisticRegression(C=C, max_iter=1000))]
    )
    final.fit(oof_matrix, y)
    return {
        "oof": oof_pred,
        "test": final.predict_proba(test_matrix)[:, 1],
        "gini": gini(y, oof_pred),
        "coefficients": dict(
            zip(range(oof_matrix.shape[1]), final.named_steps["lr"].coef_[0].tolist())
        ),
    }


def nested_greedy(
    y: np.ndarray,
    ranks: dict[str, np.ndarray],
    folds: int,
    seed: int,
    max_steps: int,
    min_gain: float,
) -> dict:
    """Honest score for the greedy strategy: pick weights on K-1 folds, score on the rest.

    The plain greedy score is optimistically biased because the weights are chosen on the
    same rows they are scored on. This nested version quantifies that bias.
    """
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    per_fold = []
    for fit_idx, valid_idx in skf.split(np.zeros(len(y)), y):
        fit_ranks = {name: values[fit_idx] for name, values in ranks.items()}
        weights, _ = greedy_weights(y[fit_idx], fit_ranks, max_steps, min_gain)
        blend = sum(weight * ranks[name][valid_idx] for name, weight in weights.items())
        oof[valid_idx] = blend
        per_fold.append(gini(y[valid_idx], blend))
    return {"gini": gini(y, oof), "fold_gini": per_fold}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude", default="", help="models to ignore (comma separated)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--C", type=float, default=1.0, help="LR meta-learner inverse L2")
    parser.add_argument("--min-gain", type=float, default=0.00005)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--name", default="stacked")
    args = parser.parse_args()

    excluded = {c.strip() for c in args.exclude.split(",") if c.strip()}
    n_rows = len(
        pd.read_parquet(OUT_DIR / "train_features.parquet", columns=[TARGET_COL])
    )
    template = pd.read_csv(RAW_DIR / "sample_submission.csv")
    models = load_predictions(excluded, n_rows, len(template))
    if len(models) < 2:
        print("need at least two models with saved predictions")
        return 1
    y = pd.read_parquet(OUT_DIR / "train_features.parquet", columns=[TARGET_COL])[
        TARGET_COL
    ].to_numpy(dtype=np.int8)
    names = sorted(models)
    log("models (%d): %s" % (len(names), ", ".join(names)))

    ranks = {name: rank_normalize(models[name]["oof"]) for name in names}
    test_ranks = {name: rank_normalize(models[name]["test"]) for name in names}

    singles = {name: gini(y, ranks[name]) for name in names}
    for name in names:
        log("  single %-12s %.5f" % (name, singles[name]))

    # Diversity diagnostic: rank (Spearman) correlation between base models. The 18th
    # place write-up used exactly this to decide which models to add to a stack.
    matrix = np.column_stack([ranks[name] for name in names])
    corr = np.corrcoef(matrix, rowvar=False)
    correlations = {}
    for i, left in enumerate(names):
        for j, right in enumerate(names):
            if i < j:
                correlations["%s|%s" % (left, right)] = float(corr[i, j])
    most_diverse = sorted(correlations.items(), key=lambda kv: kv[1])[:5]
    log("  most decorrelated pairs (spearman):")
    for pair, value in most_diverse:
        log("    %-24s %.3f" % (pair, value))

    best_single_name = max(singles, key=singles.get)
    simple_oof = np.mean([ranks[name] for name in names], axis=0)
    simple = {"gini": gini(y, simple_oof), "weights": {n: 1.0 / len(names) for n in names}}
    log("  simple average   %.5f" % simple["gini"])

    weights, greedy_score = greedy_weights(y, ranks, args.max_steps, args.min_gain)
    log(
        "  weighted greedy  %.5f  (%s)"
        % (greedy_score, ", ".join("%s=%.3f" % (k, v) for k, v in sorted(weights.items())))
    )
    nested = nested_greedy(y, ranks, args.folds, args.seed, args.max_steps, args.min_gain)
    log(
        "  weighted greedy  %.5f  (nested CV, honest estimate)"
        % nested["gini"]
    )

    oof_matrix = np.column_stack([ranks[name] for name in names])
    test_matrix = np.column_stack([test_ranks[name] for name in names])
    stack = stack_logreg(y, oof_matrix, test_matrix, args.folds, args.seed, args.C)
    log("  LR stacker       %.5f  (nested CV)" % stack["gini"])

    candidates = {
        "best_single": (singles[best_single_name], {best_single_name: 1.0}, ranks[best_single_name], test_ranks[best_single_name]),
        "simple_average": (simple["gini"], simple["weights"], simple_oof,
                           np.mean([test_ranks[n] for n in names], axis=0)),
        "weighted_greedy": (greedy_score, weights,
                            sum(w * ranks[n] for n, w in weights.items()),
                            sum(w * test_ranks[n] for n, w in weights.items())),
        "logreg_stacker": (stack["gini"], "learned", stack["oof"], stack["test"]),
    }
    # Selection uses the honest (nested) score for the fitted strategies.
    selection_scores = {
        "best_single": singles[best_single_name],
        "simple_average": simple["gini"],
        "weighted_greedy": nested["gini"],
        "logreg_stacker": stack["gini"],
    }
    best_name = max(selection_scores, key=selection_scores.get)
    log(
        "  best strategy by nested score: %s (%.5f)"
        % (best_name, selection_scores[best_name])
    )

    # Take the best strategy, but require a small margin over the simple average: with
    # gains this small, the simple average is the more robust default.
    margin = selection_scores[best_name] - selection_scores["simple_average"]
    if best_name != "simple_average" and margin < 0.0002:
        log("  margin %.5f over the simple average is too small: keeping the simple average" % margin)
        best_name = "simple_average"
    chosen = candidates[best_name]

    test_scores = chosen[3]
    if best_name == "logreg_stacker":
        # The stacker already outputs probabilities; keep them as they are.
        blended = test_scores
    else:
        # Rank blends are mapped back onto the distribution of the best single model.
        reference = np.sort(models[best_single_name]["test"])
        positions = np.clip(test_scores, 0, 1) * (len(reference) - 1)
        blended = np.interp(positions, np.arange(len(reference)), reference)

    payload = {
        "strategy": best_name,
        "strategies": {k: v[0] for k, v in candidates.items()},
        "selection_scores_nested": selection_scores,
        "nested_greedy": nested,
        "single_model_gini": singles,
        "correlations": correlations,
        "most_diverse_pairs": [{"pair": p, "correlation": c} for p, c in most_diverse],
        "weights": chosen[1] if isinstance(chosen[1], dict) else "learned",
        "oof_gini": chosen[0],
        "models": names,
        "excluded": sorted(excluded),
        "stacker_coefficients": (
            {names[i]: c for i, c in stack["coefficients"].items()}
            if best_name == "logreg_stacker"
            else None
        ),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "stack_results.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    log("wrote %s" % path)

    if args.write:
        SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
        out = SUBMISSION_DIR / ("submission_%s.csv" % args.name)
        pd.DataFrame({ID_COL: template[ID_COL], TARGET_COL: blended}).to_csv(out, index=False)
        log(
            "wrote %s (rows=%d, mean=%.5f, min=%.6f, max=%.6f)"
            % (out, len(blended), blended.mean(), blended.min(), blended.max())
        )

    print("\n%-18s %10s" % ("strategy", "oof gini"))
    for key, value in sorted(candidates.items(), key=lambda kv: -kv[1][0]):
        print("%-18s %10.5f" % (key, value[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
