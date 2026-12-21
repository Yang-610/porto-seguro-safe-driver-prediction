"""Neural network member for the ensemble.

The top solutions of this competition were decided by neural networks, and the ensemble
built in this project only contains tree models, so this is the one genuinely new
information source still available. Two choices follow the community write-ups:

* **RankGauss inputs** - rank transform followed by the inverse error function, which
  the winner used for gradient-based models on this dataset.
* **One-hot / count representation** (the wide block set without target encodings), so
  the network sees categorical levels as indicators rather than arbitrary integers.

Runs on CPU; the network is deliberately small so that five folds stay affordable.

Usage
-----
    python src/train_nn.py --folds 5 --epochs 25 --hidden 256,128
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

# Blocks used for the network: everything except the target encodings. Target encodings
# are built out-of-fold on train and from the full training set on test; that mismatch is
# acceptable for a linear model (validated earlier) but is not worth adding to a network
# whose whole point is to be a different representation.
BLOCKS = [
    "raw",
    "na_indicator",
    "interaction",
    "count",
    "count_exact",
    "ohe_lowcard",
    "ohe_highcard",
    "ohe_pattern",
    "ohe_pattern_pair",
]


def log(message: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), message), flush=True)


def gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return 2.0 * roc_auc_score(y_true, y_score) - 1.0


def rank_gauss(matrix: np.ndarray) -> np.ndarray:
    """Rank transform -> inverse normal CDF, applied column by column.

    Ranks are computed on train and test together: the transform uses no labels, and a
    shared transform keeps the two matrices on the same scale.

    Ties must share a rank. Many columns here are counts or small integers where a large
    share of the rows hold the *same* value; assigning them distinct ranks (the naive
    implementation) spreads identical rows across a wide range of quantiles and injects
    noise that no model can use. Each distinct value therefore gets its average rank.
    The result is divided by sqrt(2) so the output has unit variance.
    """
    from scipy.special import erfinv

    n_rows = matrix.shape[0]
    output = np.empty_like(matrix, dtype=np.float32)
    for column in range(matrix.shape[1]):
        values = matrix[:, column]
        # Only genuine 0/1 indicators are left alone. Testing "has at most two distinct
        # values" would be wrong: a frequency column can take the values {1, 1_238_365},
        # which would then enter the network on a million-fold scale.
        if values.min() >= 0.0 and values.max() <= 1.0:
            output[:, column] = values
            continue
        _unique, inverse = np.unique(values, return_inverse=True)
        counts = np.bincount(inverse).astype(np.float64)
        # 1-based average rank of each distinct value, then a (0, 1) quantile.
        average_rank = np.cumsum(counts) - counts / 2.0 + 0.5
        quantiles = average_rank[inverse] / n_rows * 2.0 - 1.0
        output[:, column] = (
            erfinv(np.clip(quantiles, -0.999999, 0.999999)) / np.sqrt(2.0)
        ).astype(np.float32)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--hidden", default="256,128")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--tag", default="")
    parser.add_argument(
        "--with-te",
        action="store_true",
        help="also feed the out-of-fold target encodings (they helped the linear model a lot)",
    )
    parser.add_argument("--rows", type=int, default=0, help="smoke test on N rows")
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    from sklearn.model_selection import StratifiedKFold

    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train = pd.read_parquet(OUT_DIR / "train_features_all.parquet")
    test = pd.read_parquet(OUT_DIR / "test_features_all.parquet")
    with open(OUT_DIR / "feature_manifest_all.json", encoding="utf-8") as handle:
        block_of = json.load(handle)["feature_blocks"]
    blocks = list(BLOCKS) + (["te"] if args.with_te else [])
    features = [
        c
        for c in train.columns
        if c not in (ID_COL, TARGET_COL) and block_of.get(c) in set(blocks)
    ]
    if args.rows:
        train = train.iloc[: args.rows].reset_index(drop=True)
    y = train[TARGET_COL].to_numpy(dtype=np.float32)
    log("network input: %d rows x %d columns" % (len(train), len(features)))

    raw = np.vstack(
        [
            train[features].to_numpy(dtype=np.float32),
            test[features].to_numpy(dtype=np.float32),
        ]
    )
    log("applying RankGauss transform")
    transformed = rank_gauss(raw)
    del raw
    n_train = len(train)
    x_all = np.ascontiguousarray(transformed[:n_train])
    x_test = np.ascontiguousarray(transformed[n_train:])
    del transformed
    test_ids = test[ID_COL].to_numpy()

    hidden = [int(v) for v in args.hidden.split(",") if v.strip()]

    def build_model() -> nn.Module:
        layers, previous = [], x_all.shape[1]
        for size in hidden:
            layers += [
                nn.Linear(previous, size),
                nn.BatchNorm1d(size),
                nn.ReLU(),
                nn.Dropout(args.dropout),
            ]
            previous = size
        layers.append(nn.Linear(previous, 1))
        return nn.Sequential(*layers)

    oof = np.zeros(n_train, dtype=np.float64)
    test_pred = np.zeros(len(x_test), dtype=np.float64)
    fold_scores, best_epochs = [], []
    x_test_tensor = torch.from_numpy(x_test)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    for fold, (fit_idx, valid_idx) in enumerate(skf.split(x_all, y), start=1):
        started = time.time()
        x_fit = torch.from_numpy(x_all[fit_idx])
        y_fit = torch.from_numpy(y[fit_idx]).unsqueeze(1)
        x_valid = torch.from_numpy(x_all[valid_idx])
        y_valid = y[valid_idx]

        model = build_model()
        optimiser = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        loss_fn = nn.BCEWithLogitsLoss()
        best_auc, best_state, best_epoch, stale = -1.0, None, 0, 0

        for epoch in range(1, args.epochs + 1):
            model.train()
            permutation = torch.randperm(len(x_fit))
            for start in range(0, len(x_fit), args.batch_size):
                batch = permutation[start : start + args.batch_size]
                optimiser.zero_grad()
                loss = loss_fn(model(x_fit[batch]), y_fit[batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()

            model.eval()
            with torch.no_grad():
                valid_pred = torch.sigmoid(model(x_valid)).numpy().ravel()
            auc = 0.5 * (gini(y_valid, valid_pred) + 1.0)
            if auc > best_auc:
                best_auc, best_epoch, stale = auc, epoch, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if epoch % 5 == 0 or stale == 0:
                log(
                    "  nn fold %d epoch %2d  val_auc=%.5f%s"
                    % (fold, epoch, auc, "  *" if stale == 0 else "")
                )
            if stale >= args.patience:
                break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            oof[valid_idx] = torch.sigmoid(model(x_valid)).numpy().ravel()
            test_pred += torch.sigmoid(model(x_test_tensor)).numpy().ravel()
        fold_scores.append(gini(y_valid, oof[valid_idx]))
        best_epochs.append(best_epoch)
        log(
            "  nn fold %d/%d gini=%.5f (best epoch %d, %.0fs)"
            % (fold, args.folds, fold_scores[-1], best_epoch, time.time() - started)
        )
        del x_fit, y_fit, x_valid

    test_pred /= args.folds
    suffix = ("_%s" % args.tag) if args.tag else ""
    np.save(OUT_DIR / ("oof_nn%s.npy" % suffix), oof.astype(np.float32))
    np.save(OUT_DIR / ("test_pred_nn%s.npy" % suffix), test_pred.astype(np.float32))
    result = {
        "model": "mlp",
        "oof_gini": gini(y, oof),
        "fold_gini": fold_scores,
        "best_epochs": best_epochs,
        "n_features": len(features),
        "hidden": hidden,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "rank_gauss": True,
        "blocks": blocks,
        "test_ids_match_template": bool(
            len(test_ids) == len(pd.read_csv(ROOT / "porto-seguro-safe-driver-prediction" / "sample_submission.csv"))
        ),
    }
    path = REPORT_DIR / ("nn_results%s.json" % suffix)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    log("wrote %s" % path)
    print("\nMLP OOF gini = %.5f" % result["oof_gini"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
