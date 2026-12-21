"""Greedy ensemble of every model with saved out-of-fold predictions.

Blending uses rank-averaged predictions (the metric is rank-based, so this removes any
scale differences between models). Weights come from greedy ensemble selection with
replacement, which is robust with few models and does not need a differentiable
objective. Every step is logged so the marginal contribution of a model is visible.

Usage
-----
    python src/blend_submissions.py --name ensemble --min-gain 0.0002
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


def discover_models() -> dict[str, dict]:
    """Find every model that has both an OOF and a test prediction on disk."""
    models = {}
    for oof_path in sorted(OUT_DIR.glob("oof_*.npy")):
        name = oof_path.stem[len("oof_") :]
        test_path = OUT_DIR / ("test_pred_%s.npy" % name)
        if not test_path.exists():
            continue
        models[name] = {
            "oof": np.load(oof_path).astype(np.float64),
            "test": np.load(test_path).astype(np.float64),
        }
    return models


def greedy_ensemble(
    y: np.ndarray,
    ranks: dict[str, np.ndarray],
    max_steps: int,
    min_gain: float,
) -> dict:
    """Weighted greedy ensemble selection.

    At every step each candidate model is tried at several mixing weights and the best
    (model, weight) pair is kept. Using a weight grid instead of a fixed 50/50 step
    matters here: the useful weight of a weaker but decorrelated model is often around
    0.1, and a 50% first step would overshoot it and look like no gain at all.
    """
    weight_grid = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
    single = {name: gini(y, values) for name, values in ranks.items()}
    best_name = max(single, key=single.get)
    weights = {name: 0.0 for name in ranks}
    weights[best_name] = 1.0
    current = ranks[best_name].copy()
    history = [{"step": 1, "added": best_name, "weight": 1.0, "gini": single[best_name]}]

    for step in range(2, max_steps + 1):
        best_gain, best_name_step, best_weight, best_blend = -1.0, None, None, None
        for name, values in ranks.items():
            for weight in weight_grid:
                candidate = (1 - weight) * current + weight * values
                score = gini(y, candidate)
                gain = score - history[-1]["gini"]
                if gain > best_gain:
                    best_gain, best_name_step, best_weight, best_blend = (
                        gain,
                        name,
                        weight,
                        (candidate, score),
                    )
        if best_gain < min_gain:
            log("  stop at step %d: best marginal gain %+.5f < %.5f" % (step, best_gain, min_gain))
            break
        current, score = best_blend
        weights = {name: value * (1 - best_weight) for name, value in weights.items()}
        weights[best_name_step] += best_weight
        history.append(
            {
                "step": step,
                "added": best_name_step,
                "weight": best_weight,
                "gini": score,
                "gain": best_gain,
            }
        )
        log(
            "  step %2d: +%.2f * %-12s gini=%.5f (%+.5f)"
            % (step, best_weight, best_name_step, score, best_gain)
        )

    weights = {name: value for name, value in weights.items() if value > 1e-9}
    return {
        "weights": weights,
        "gini": history[-1]["gini"],
        "history": history,
        "single_model_gini": single,
        "n_members": len(weights),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="ensemble", help="submission file suffix")
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument(
        "--min-gain",
        type=float,
        default=0.0002,
        help="stop when the best step improves OOF gini by less than this",
    )
    parser.add_argument("--exclude", default="", help="comma separated models to ignore")
    parser.add_argument("--write", action="store_true", help="write the submission file")
    args = parser.parse_args()

    excluded = {c.strip() for c in args.exclude.split(",") if c.strip()}
    models = {k: v for k, v in discover_models().items() if k not in excluded}
    if not models:
        print("no model predictions found in data/processed")
        return 1

    train = pd.read_parquet(OUT_DIR / "train_features.parquet", columns=[TARGET_COL])
    y = train[TARGET_COL].to_numpy(dtype=np.int8)
    template = pd.read_csv(RAW_DIR / "sample_submission.csv")
    log("models: %s" % ", ".join(sorted(models)))

    ranks = {}
    test_ranks = {}
    for name, payload in models.items():
        if len(payload["oof"]) != len(y):
            log("  skip %s: OOF length %d does not match train (%d)" % (name, len(payload["oof"]), len(y)))
            continue
        if len(payload["test"]) != len(template):
            log("  skip %s: test length %d does not match submission (%d)" % (name, len(payload["test"]), len(template)))
            continue
        ranks[name] = rank_normalize(payload["oof"])
        test_ranks[name] = rank_normalize(payload["test"])
    if not ranks:
        print("no usable model predictions")
        return 1

    log("single-model OOF gini:")
    for name in sorted(ranks):
        log("  %-16s %.5f" % (name, gini(y, ranks[name])))

    log("greedy ensemble selection:")
    ensemble = greedy_ensemble(y, ranks, args.max_steps, args.min_gain)
    weights = ensemble["weights"]
    log(
        "ensemble: gini=%.5f with %d members, weights %s"
        % (
            ensemble["gini"],
            len(weights),
            ", ".join("%s=%.3f" % (k, v) for k, v in sorted(weights.items())),
        )
    )

    blended_test = np.zeros(len(template), dtype=np.float64)
    for name, weight in weights.items():
        blended_test += weight * test_ranks[name]
    # Rank averaging yields uniform scores. Map them back onto the score distribution of
    # the strongest member so the submission looks like ordinary probabilities: this is a
    # monotone transform, so the ranking (and therefore the Gini) is unchanged.
    reference_name = max(weights, key=weights.get)
    reference_scores = np.sort(models[reference_name]["test"])
    positions = np.clip(blended_test, 0.0, 1.0) * (len(reference_scores) - 1)
    blended_test = np.interp(positions, np.arange(len(reference_scores)), reference_scores)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "weights": weights,
        "oof_gini": ensemble["gini"],
        "single_model_gini": ensemble["single_model_gini"],
        "history": ensemble["history"],
        "models_used": sorted(weights),
        "models_available": sorted(ranks),
        "min_gain": args.min_gain,
    }
    path = REPORT_DIR / "blend_results.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    log("wrote %s" % path)

    if args.write:
        SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
        submission = pd.DataFrame({ID_COL: template[ID_COL], TARGET_COL: blended_test})
        out = SUBMISSION_DIR / ("submission_%s.csv" % args.name)
        submission.to_csv(out, index=False)
        log(
            "wrote %s (rows=%d, mean=%.5f, min=%.6f, max=%.6f)"
            % (out, len(submission), submission[TARGET_COL].mean(), submission[TARGET_COL].min(), submission[TARGET_COL].max())
        )

    print("\n%-18s %10s %10s" % ("model", "single", "weight"))
    for name in sorted(ranks):
        print("%-18s %10.5f %10.3f" % (name, ensemble["single_model_gini"][name], weights.get(name, 0.0)))
    print("%-18s %10.5f %10.3f" % ("ENSEMBLE", ensemble["gini"], 1.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
