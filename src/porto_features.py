"""Porto Seguro Safe Driver Prediction - preprocessing and feature engineering.

This module turns the raw competition CSV files into model-ready feature matrices.
Every transformation is fitted on the training split only (or on train+test when it
uses no label information at all), so the resulting matrices are leak-free.

Pipeline stages
---------------
1. load        - read the raw CSVs with compact dtypes.
2. clean       - drop the synthetic ``ps_calc_*`` block, turn the ``-1`` missing
                 sentinel into either an explicit category level (categorical
                 columns) or NaN + median imputation (continuous columns), and keep
                 a missing indicator for every column that had a sentinel.
3. engineer    - numeric interactions, frequency/count encodings, one-hot encodings
                 (including the joint missing-pattern indicators) and out-of-fold
                 smoothed target encodings.
4. select      - drop constant / duplicated columns and report correlation clusters.
5. save        - write parquet matrices plus a JSON manifest describing every column.

Usage
-----
    python src/porto_features.py               # canonical set: raw columns + missing flags
    python src/porto_features.py --linear      # canonical set + out-of-fold target encodings
    python src/porto_features.py --all-blocks  # whole block library (input of the ablation)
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

ID_COL = "id"
TARGET_COL = "target"

# The 20 ps_calc_* columns are synthetic noise shipped with the competition data:
# they carry no signal about the target, so including them only adds variance.
CALC_PREFIX = "ps_calc_"

# Columns that store a continuous quantity but use -1 as the missing sentinel.
CONTINUOUS_SENTINEL_COLS = ["ps_reg_03", "ps_car_12", "ps_car_14"]

# Columns that use -1 as a genuine extra category (they are the driver/car
# categorical or small-ordinal descriptors).
CATEGORICAL_SENTINEL_COLS = ["ps_car_11"]

# Small-ordinal descriptor columns: numeric, no sentinel, but low cardinality.
ORDINAL_COLS = ["ps_ind_01", "ps_ind_03", "ps_ind_14", "ps_ind_15"]

# Columns feeding the joint "missing pattern" indicator. These four are the ones
# whose missingness is both frequent and target-related, so their combination is a
# well-known strong feature for this competition.
MISSING_PATTERN_COLS = ["ps_car_03_cat", "ps_car_05_cat", "ps_reg_03", "ps_car_14"]

# Categorical pairs whose joint frequency adds information on top of each column.
JOINT_COUNT_PAIRS = [
    ("ps_car_11_cat", "ps_car_06_cat"),
    ("ps_ind_05_cat", "ps_car_01_cat"),
]

# Continuous columns whose exact-value frequency is informative (rare values are
# unusually common among claimants).
FREQUENCY_ENCODED_CONTINUOUS = ["ps_car_13", "ps_reg_03", "ps_car_12", "ps_car_14"]

TE_ALPHA = 10.0      # smoothing strength of the target encoder
TE_FOLDS = 5         # out-of-fold splits used to build the training target encodings
TE_SEED = 42
MIN_LEVEL_COUNT = 50  # one-hot levels rarer than this in train+test are merged

# Feature blocks kept by default in the persisted matrices. The ablation study in
# ``src/validate_features.py`` is what justifies this list: for gradient boosted trees
# the raw columns plus explicit missing indicators measure as well as or better than
# every wider variant, so that is the default deliverable. The complete block library
# (including the target encodings that a linear model needs) is written separately by
# ``--all-blocks``.
RECOMMENDED_BLOCKS = ["raw", "na_indicator"]

# Blocks that are only worth adding for models that cannot split on raw categorical
# codes (linear models, neural networks).
NON_TREE_BLOCKS = ["te"]


def log(message: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), message), flush=True)


def missing_flag(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Missingness of ``column`` as a 0/1 array.

    Uses the indicator column when the pipeline has created one (continuous fields are
    imputed, so their sentinel is no longer present), otherwise the -1 sentinel itself.
    """
    indicator = "%s_na" % column
    if indicator in frame.columns:
        return frame[indicator].to_numpy(dtype=np.int32)
    return (frame[column] == -1).to_numpy(dtype=np.int32)


# --------------------------------------------------------------------------- #
# 1. loading
# --------------------------------------------------------------------------- #
def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read train/test/sample-submission with compact dtypes."""
    log("loading raw csv files")
    train = pd.read_csv(RAW_DIR / "train.csv")
    test = pd.read_csv(RAW_DIR / "test.csv")
    submission = pd.read_csv(RAW_DIR / "sample_submission.csv")

    for frame in (train, test):
        for column in frame.columns:
            if frame[column].dtype == np.int64:
                frame[column] = frame[column].astype(np.int32)
            elif frame[column].dtype == np.float64:
                frame[column] = frame[column].astype(np.float32)
    return train, test, submission


def column_groups(feature_columns: list[str]) -> dict[str, list[str]]:
    """Split the raw feature columns into their semantic groups."""
    bin_cols = [c for c in feature_columns if c.endswith("_bin")]
    cat_cols = [c for c in feature_columns if c.endswith("_cat")]
    # ps_car_11 is a small ordinal descriptor encoded with the -1 sentinel; it behaves
    # like a categorical column, so it is handled with the categorical tooling.
    cat_like = cat_cols + CATEGORICAL_SENTINEL_COLS
    continuous = [
        c
        for c in feature_columns
        if c not in set(bin_cols) | set(cat_like) | set(ORDINAL_COLS)
    ]
    return {
        "bin": bin_cols,
        "cat": cat_cols,
        "cat_like": cat_like,
        "ordinal": ORDINAL_COLS,
        "continuous": continuous,
    }


# --------------------------------------------------------------------------- #
# 2. cleaning
# --------------------------------------------------------------------------- #
def clean(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Drop noise features and resolve the -1 sentinel; add missing indicators."""
    feature_columns = [c for c in train.columns if c not in (ID_COL, TARGET_COL)]
    groups = column_groups(feature_columns)

    dropped = [c for c in feature_columns if c.startswith(CALC_PREFIX)]
    keep = [c for c in feature_columns if c not in dropped]
    train = train[[ID_COL, TARGET_COL] + keep].copy()
    test = test[[ID_COL] + keep].copy()

    sentinel_columns = [
        c for c in keep if ((train[c] == -1).any() or (test[c] == -1).any())
    ]
    continuous_sentinel = [c for c in sentinel_columns if c in groups["continuous"]]
    categorical_sentinel = [c for c in sentinel_columns if c not in groups["continuous"]]

    missing_report = {}
    for column in sentinel_columns:
        missing_report[column] = {
            "train_missing_rate": float((train[column] == -1).mean()),
            "test_missing_rate": float((test[column] == -1).mean()),
            "p_target_given_missing": float(
                train.loc[train[column] == -1, TARGET_COL].mean()
            )
            if (train[column] == -1).any()
            else None,
            "p_target_given_present": float(
                train.loc[train[column] != -1, TARGET_COL].mean()
            ),
            "handling": "中位数填充 + 缺失指示位"
            if column in continuous_sentinel
            else "保留为独立类别水平 -1，不填充",
        }

    # Missing indicators first: they must survive the imputation below. Only the
    # imputed continuous columns need one - for a categorical column the sentinel is
    # already preserved as a level of that column, so a flag would be a duplicate.
    for column in continuous_sentinel:
        flag = "%s_na" % column
        train[flag] = (train[column] == -1).astype(np.int8)
        test[flag] = (test[column] == -1).astype(np.int8)

    # Continuous sentinel -> NaN -> train median. Median is fitted on train only.
    medians = {}
    for column in continuous_sentinel:
        train.loc[train[column] == -1, column] = np.nan
        test.loc[test[column] == -1, column] = np.nan
        median = float(train[column].median())
        medians[column] = median
        train[column] = train[column].fillna(median)
        test[column] = test[column].fillna(median)

    info = {
        "dropped_noise_columns": dropped,
        "missing_columns": missing_report,
        "median_imputation_values": medians,
        "indicator_columns": ["%s_na" % c for c in continuous_sentinel],
        "categorical_sentinel_columns": categorical_sentinel,
    }
    return train, test, info


# --------------------------------------------------------------------------- #
# 3. feature engineering
# --------------------------------------------------------------------------- #
def add_interactions(frame: pd.DataFrame, groups: dict) -> list[str]:
    """Add the numeric interaction block (known signal for this dataset)."""
    added = []

    def add(name, values):
        frame[name] = np.asarray(values, dtype=np.float32)
        added.append(name)

    car13 = frame["ps_car_13"].to_numpy(dtype=np.float32)
    reg03 = frame["ps_reg_03"].to_numpy(dtype=np.float32)
    car12 = frame["ps_car_12"].to_numpy(dtype=np.float32)
    car14 = frame["ps_car_14"].to_numpy(dtype=np.float32)
    car15 = frame["ps_car_15"].to_numpy(dtype=np.float32)
    reg01 = frame["ps_reg_01"].to_numpy(dtype=np.float32)
    reg02 = frame["ps_reg_02"].to_numpy(dtype=np.float32)
    eps = np.float32(1e-6)

    add("ps_car_13_sq", car13 * car13)
    add("ps_reg_03_sq", reg03 * reg03)
    add("ps_car_13_x_reg_03", car13 * reg03)
    add("ps_car_13_p_reg_03", car13 + reg03)
    add("ps_reg_03_div_car_13", reg03 / (car13 + eps))
    add("ps_car_13_div_reg_03", car13 / (reg03 + eps))
    add("ps_car_13_x_car_15", car13 * car15)
    add("ps_car_13_div_car_15", car13 / (car15 + eps))
    add("ps_car_14_x_car_15", car14 * car15)
    add("ps_car_12_x_car_13", car12 * car13)
    add("ps_car_12_p_car_13", car12 + car13)
    add("ps_reg_01_x_reg_02", reg01 * reg02)
    add("ps_reg_01_p_reg_02", reg01 + reg02)
    add("ps_reg_03_x_car_15", reg03 * car15)

    # How many of the -ind_ binary flags are active: a compact activity score.
    ind_bin = groups["bin"] and [c for c in groups["bin"] if c.startswith("ps_ind_")]
    add("ps_ind_bin_sum", frame[ind_bin].sum(axis=1).to_numpy(dtype=np.float32))
    add(
        "ps_ind_bin_sum_x_reg_03",
        frame["ps_ind_bin_sum"].to_numpy(dtype=np.float32) * reg03,
    )
    return added


def add_missing_pattern(frame: pd.DataFrame) -> list[str]:
    """Joint and pairwise missing-pattern keys.

    The joint key (one column per combination of the four high-missing fields) is the
    classic strong feature for this dataset: whether a field is unknown is itself
    predictive, and the *combination* of unknowns separates risk groups. Because a
    joint one-hot needs several splits for a tree to isolate a two-way interaction,
    each pair of fields also gets its own key.

    Missingness is read from the ``<column>_na`` indicator when it exists, because the
    continuous fields have already been imputed at this point and their -1 sentinel is
    gone.
    """
    missing = {column: missing_flag(frame, column) for column in MISSING_PATTERN_COLS}
    key = np.zeros(len(frame), dtype=np.int32)
    for bit, column in enumerate(MISSING_PATTERN_COLS):
        key |= missing[column] << bit
    frame["na_pattern_key"] = key

    pair_keys = []
    for i in range(len(MISSING_PATTERN_COLS)):
        for j in range(i + 1, len(MISSING_PATTERN_COLS)):
            left, right = MISSING_PATTERN_COLS[i], MISSING_PATTERN_COLS[j]
            name = "na_pair_%s__%s" % (left, right)
            frame[name] = (missing[left] << 1) | missing[right]
            pair_keys.append(name)
    return pair_keys


def add_count_encodings(frame: pd.DataFrame, groups: dict, info: dict) -> list[str]:
    """Frequency encodings. These use no label, so train+test counts are safe."""
    added = []

    def add(name, values):
        frame[name] = np.asarray(values, dtype=np.float32)
        added.append(name)

    for column in groups["cat_like"] + groups["ordinal"] + ["na_pattern_key"]:
        counts = frame[column].value_counts()
        frame["cnt_%s" % column] = (
            frame[column].map(counts).astype(np.float32).to_numpy()
        )
        added.append("cnt_%s" % column)

    # Exact-value frequency of continuous descriptors (rare values carry signal).
    for column in FREQUENCY_ENCODED_CONTINUOUS:
        rounded = frame[column].round(6)
        counts = rounded.value_counts()
        frame["cnt_exact_%s" % column] = (
            rounded.map(counts).astype(np.float32).to_numpy()
        )
        added.append("cnt_exact_%s" % column)

    joint_names = []
    for left, right in JOINT_COUNT_PAIRS:
        name = "cnt_joint_%s_%s" % (left, right)
        combined = frame[left].astype(np.int64) * 100000 + frame[right].astype(np.int64)
        counts = combined.value_counts()
        add(name, combined.map(counts))
        joint_names.append("%s|%s" % (left, right))
    info["joint_count_keys"] = joint_names
    return added


def one_hot_block(
    frame: pd.DataFrame, columns: list[str]
) -> tuple[list[str], pd.DataFrame | None, dict]:
    """Build one merged one-hot block, collapsing levels that are too rare.

    Levels seen fewer than ``MIN_LEVEL_COUNT`` times are folded into a shared
    ``-999`` bucket instead of getting their own column: they add width without
    giving a tree a trustworthy split, and they would make the train/test matrices
    depend on rare test-only categories.
    """
    pieces = []
    merged_levels = {}
    for column in columns:
        counts = frame[column].value_counts()
        rare = set(counts[counts < MIN_LEVEL_COUNT].index.tolist())
        if len(rare) > 1:
            merged_levels[column] = sorted(map(int, rare))
            values = frame[column].where(~frame[column].isin(rare), -999)
        else:
            values = frame[column]
        pieces.append(pd.get_dummies(values, prefix="ohe_%s" % column, dtype=np.int8))
    if not pieces:
        return [], None, merged_levels
    block = pd.concat(pieces, axis=1)
    return list(block.columns), block, merged_levels


def target_encode(
    train_keys: np.ndarray,
    y: np.ndarray,
    test_keys: np.ndarray,
    n_folds: int = TE_FOLDS,
    alpha: float = TE_ALPHA,
    seed: int = TE_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed out-of-fold target encoding.

    Training rows receive statistics computed on the *other* folds only (no leakage
    into the row's own label); test rows receive statistics from the full training
    set. Smoothing shrinks rare levels towards the global prior, which keeps the
    encoding stable for levels with few observations.
    """
    from sklearn.model_selection import StratifiedKFold

    prior = float(y.mean())
    codes = pd.factorize(np.concatenate([train_keys, test_keys]), sort=False)[0]
    n_train = len(train_keys)
    train_codes = codes[:n_train]
    test_codes = codes[n_train:]
    n_codes = int(codes.max()) + 1

    train_encoded = np.full(n_train, prior, dtype=np.float32)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fit_idx, apply_idx in skf.split(train_codes, y):
        sums = np.bincount(train_codes[fit_idx], weights=y[fit_idx], minlength=n_codes)
        counts = np.bincount(train_codes[fit_idx], minlength=n_codes)
        encoded = (sums + prior * alpha) / (counts + alpha)
        train_encoded[apply_idx] = encoded[train_codes[apply_idx]]

    sums = np.bincount(train_codes, weights=y, minlength=n_codes)
    counts = np.bincount(train_codes, minlength=n_codes)
    full = (sums + prior * alpha) / (counts + alpha)
    test_encoded = full[test_codes].astype(np.float32)
    return train_encoded, test_encoded


def build_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    info: dict,
    use_target_encoding: bool = True,
    te_alpha: float = TE_ALPHA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict]:
    """Assemble the final float32 feature matrices for train and test."""
    y = train[TARGET_COL].to_numpy(dtype=np.float32)
    n_train, n_test = len(train), len(test)

    raw_features = [c for c in train.columns if c not in (ID_COL, TARGET_COL)]
    groups = column_groups([c for c in raw_features if not c.endswith("_na")])
    info["column_groups_model"] = groups
    indicator_columns = [c for c in raw_features if c.endswith("_na")]
    keep_columns = [c for c in raw_features if c not in groups["continuous"]] + groups[
        "continuous"
    ]

    combined = pd.concat(
        [train[keep_columns], test[keep_columns]], axis=0, ignore_index=True
    )
    del train, test

    log("engineering: interactions")
    interaction_columns = add_interactions(combined, groups)
    pair_keys = add_missing_pattern(combined)

    log("engineering: count / frequency encodings")
    info["missing_pattern_columns"] = MISSING_PATTERN_COLS
    count_columns = add_count_encodings(combined, groups, info)

    log("engineering: one-hot encodings")
    ohe_targets = [c for c in groups["cat_like"] if combined[c].nunique() <= 30]
    lowcard_columns, lowcard_block, merged_levels = one_hot_block(combined, ohe_targets)
    # ps_car_11_cat is the only high-cardinality categorical; its levels are frequent
    # enough to be safe as indicators, and rare ones are merged into the -999 bucket.
    highcard_columns, highcard_block, highcard_merged = one_hot_block(
        combined, ["ps_car_11_cat"]
    )
    # The joint missing pattern is also used as an indicator block: the *combination*
    # of which fields are unknown separates claimant and non-claimant risk groups
    # better than any single missing flag.
    pattern_columns, pattern_block, pattern_merged = one_hot_block(
        combined, ["na_pattern_key"]
    )
    pair_columns, pair_block, pair_merged = one_hot_block(combined, pair_keys)
    extra_blocks = [
        b for b in (highcard_block, pattern_block, pair_block) if b is not None
    ]
    ohe_columns = lowcard_columns + highcard_columns + pattern_columns + pair_columns
    merged_levels.update(highcard_merged)
    merged_levels.update(pattern_merged)
    merged_levels.update(pair_merged)
    info["merged_rare_levels"] = merged_levels

    if lowcard_block is not None or extra_blocks:
        combined = pd.concat(
            [combined] + [b for b in [lowcard_block] + extra_blocks if b is not None],
            axis=1,
        )

    # Every original (non-calc) column is kept as-is in the 'raw' block, including the
    # categorical codes: the ablation then compares like with like, since each variant
    # adds a block on top of the full raw column set rather than replacing part of it.
    passthrough = list(keep_columns)
    indicator_columns = [c for c in passthrough if c.endswith("_na")]
    raw_columns = [c for c in passthrough if c not in set(indicator_columns)]

    te_specs = groups["cat_like"] + groups["ordinal"] + ["na_pattern_key"]
    te_columns = ["te_%s" % c for c in te_specs] + [
        "te_joint_%s_%s" % (left, right) for left, right in JOINT_COUNT_PAIRS
    ]
    if not use_target_encoding:
        te_columns = []

    block_columns = [
        ("raw", raw_columns),
        ("na_indicator", indicator_columns),
        ("interaction", interaction_columns),
        ("count_exact", [c for c in count_columns if c.startswith("cnt_exact_")]),
        ("count", [c for c in count_columns if not c.startswith("cnt_exact_")]),
        ("ohe_lowcard", lowcard_columns),
        ("ohe_highcard", highcard_columns),
        # The bit-packed pattern codes travel with their one-hot expansions: the code
        # gives a tree an ordering it can split on directly, the indicators resolve the
        # exact combination.
        ("ohe_pattern", ["na_pattern_key"] + pattern_columns),
        ("ohe_pattern_pair", pair_keys + pair_columns),
        ("te", te_columns),
    ]
    feature_names = [name for _block, columns in block_columns for name in columns]
    block_of: dict[str, str] = {}
    for block, columns in block_columns:
        for name in columns:
            block_of[name] = block
    n_rows = n_train + n_test

    log("assembling %d feature columns" % len(feature_names))
    matrix = np.empty((n_rows, len(feature_names)), dtype=np.float32)
    position = 0
    for block, columns in block_columns:
        if not columns or block == "te":
            continue
        matrix[:, position : position + len(columns)] = combined[columns].to_numpy(
            dtype=np.float32
        )
        position += len(columns)
    del combined

    if use_target_encoding:
        log("engineering: out-of-fold target encodings")
        source = load_target_encoding_source()
        for column, name in zip(te_specs, te_columns):
            values = source[column].to_numpy()
            tr, te = target_encode(values[:n_train], y, values[n_train:], alpha=te_alpha)
            matrix[:n_train, position] = tr
            matrix[n_train:, position] = te
            position += 1
        for (left, right), name in zip(JOINT_COUNT_PAIRS, te_columns[len(te_specs) :]):
            key = (
                source[left].to_numpy(dtype=np.int64) * 100000
                + source[right].to_numpy(dtype=np.int64)
            )
            tr, te = target_encode(key[:n_train], y, key[n_train:], alpha=te_alpha)
            matrix[:n_train, position] = tr
            matrix[n_train:, position] = te
            position += 1
        info["target_encoding"] = {
            "columns": te_columns,
            "alpha": te_alpha,
            "folds": TE_FOLDS,
            "seed": TE_SEED,
            "scheme": "out-of-fold for train rows, full-train statistics for test rows",
        }
    else:
        info["target_encoding"] = {"columns": [], "enabled": False}

    # Copy the two halves so the (much larger) staging matrix can be released.
    x_train = np.ascontiguousarray(matrix[:n_train])
    x_test = np.ascontiguousarray(matrix[n_train:])
    x_train = x_train.copy()
    x_test = x_test.copy()
    del matrix
    info["feature_blocks"] = block_of
    return x_train, x_test, y, feature_names, info


_TE_SOURCE_CACHE: dict[str, pd.DataFrame] = {}


def load_target_encoding_source() -> pd.DataFrame:
    """Load only the columns the target encoder needs (keeps peak memory low)."""
    if "frame" not in _TE_SOURCE_CACHE:
        columns = (
            [c for c in pd.read_csv(RAW_DIR / "train.csv", nrows=0).columns if c.endswith("_cat")]
            + CATEGORICAL_SENTINEL_COLS
            + ORDINAL_COLS
            + MISSING_PATTERN_COLS
        )
        columns = list(dict.fromkeys(columns))
        train = pd.read_csv(RAW_DIR / "train.csv", usecols=columns)
        test = pd.read_csv(RAW_DIR / "test.csv", usecols=columns)
        frame = pd.concat([train, test], axis=0, ignore_index=True)
        frame["na_pattern_key"] = np.zeros(len(frame), dtype=np.int32)
        for bit, column in enumerate(MISSING_PATTERN_COLS):
            frame["na_pattern_key"] |= missing_flag(frame, column) << bit
        _TE_SOURCE_CACHE["frame"] = frame
    return _TE_SOURCE_CACHE["frame"]


# --------------------------------------------------------------------------- #
# 4. selection / diagnostics
# --------------------------------------------------------------------------- #
def prune_columns(
    x_train: np.ndarray, x_test: np.ndarray, feature_names: list[str]
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    """Drop constant columns and exact duplicate columns."""
    std = x_train.std(axis=0)
    constant = std == 0

    # Exact duplicates: identical value vectors in train and test.
    seen = {}
    duplicates = []
    for index, name in enumerate(feature_names):
        if constant[index]:
            continue
        key = hash(x_train[:, index].tobytes()) ^ hash(x_test[:, index].tobytes())
        if key in seen:
            duplicates.append((name, feature_names[seen[key]]))
        else:
            seen[key] = index

    drop = {name for name, _ in duplicates} | {
        name for name, flag in zip(feature_names, constant) if flag
    }
    keep_index = [i for i, name in enumerate(feature_names) if name not in drop]
    kept_names = [feature_names[i] for i in keep_index]
    info = {
        "dropped_constant": [n for n, f in zip(feature_names, constant) if f],
        "dropped_duplicates": [{"dropped": a, "identical_to": b} for a, b in duplicates],
        "n_before": len(feature_names),
        "n_after": len(kept_names),
    }
    return x_train[:, keep_index], x_test[:, keep_index], kept_names, info


def correlation_report(
    x_train: np.ndarray, feature_names: list[str], threshold: float = 0.98
) -> list[dict]:
    """Report strongly correlated feature pairs (diagnostics only, nothing dropped)."""
    sample = x_train[:: max(1, len(x_train) // 100000)]
    with np.errstate(invalid="ignore"):
        corr = np.corrcoef(np.nan_to_num(sample, nan=0.0), rowvar=False)
    pairs = []
    n = len(feature_names)
    for i in range(n):
        for j in range(i + 1, n):
            value = corr[i, j]
            if np.isfinite(value) and abs(value) >= threshold:
                pairs.append(
                    {
                        "left": feature_names[i],
                        "right": feature_names[j],
                        "correlation": round(float(value), 4),
                    }
                )
    pairs.sort(key=lambda row: -abs(row["correlation"]))
    return pairs


# --------------------------------------------------------------------------- #
# 5. orchestration
# --------------------------------------------------------------------------- #
def build(
    use_target_encoding: bool = True,
    verbose: bool = True,
    keep_blocks: list[str] | None = None,
    te_alpha: float = TE_ALPHA,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run the full pipeline and return (train_frame, test_frame, metadata).

    All feature blocks are built so that the ablation in ``validate_features.py`` can
    slice them; ``keep_blocks`` then restricts what is written to disk (``None`` keeps
    the recommended set defined by ``RECOMMENDED_BLOCKS``).
    """
    train_raw, test_raw, _ = load_raw()
    feature_columns = [c for c in train_raw.columns if c not in (ID_COL, TARGET_COL)]
    train_ids = train_raw[ID_COL].to_numpy()
    test_ids = test_raw[ID_COL].to_numpy()

    info: dict = {
        "n_train_rows": int(len(train_raw)),
        "n_test_rows": int(len(test_raw)),
        "n_raw_features": len(feature_columns),
        "target_positive_rate": float(train_raw[TARGET_COL].mean()),
        "metric": "Normalized Gini = 2 * ROC AUC - 1",
    }
    groups = column_groups(feature_columns)

    train, test, clean_info = clean(train_raw, test_raw)
    info.update(clean_info)
    info["column_groups_raw"] = groups
    del train_raw, test_raw

    x_train, x_test, y, feature_names, info = build_features(
        train, test, info, use_target_encoding=use_target_encoding, te_alpha=te_alpha
    )
    x_train, x_test, feature_names, prune_info = prune_columns(
        x_train, x_test, feature_names
    )
    info["pruning"] = prune_info
    info["n_features_final"] = len(feature_names)
    if verbose:
        log("checking correlation structure")
        info["high_correlation_pairs"] = correlation_report(x_train, feature_names)

    block_of = info["feature_blocks"]
    if keep_blocks is not None:
        selected = [c for c in feature_names if block_of.get(c) in set(keep_blocks)]
        index = [feature_names.index(c) for c in selected]
        x_train = np.ascontiguousarray(x_train[:, index])
        x_test = np.ascontiguousarray(x_test[:, index])
        feature_names = selected
        info["blocks_kept"] = keep_blocks
        info["n_features_final"] = len(feature_names)
    else:
        info["blocks_kept"] = "all"

    train_out = pd.DataFrame(x_train, columns=feature_names)
    train_out.insert(0, TARGET_COL, y.astype(np.int8))
    train_out.insert(0, ID_COL, train_ids)
    test_out = pd.DataFrame(x_test, columns=feature_names)
    test_out.insert(0, ID_COL, test_ids)
    return train_out, test_out, info


def save_artifacts(
    train_out: pd.DataFrame,
    test_out: pd.DataFrame,
    info: dict,
    tag: str = "",
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_%s" % tag if tag else ""
    train_path = OUT_DIR / ("train_features{0}.parquet".format(suffix))
    test_path = OUT_DIR / ("test_features{0}.parquet".format(suffix))
    manifest_path = OUT_DIR / ("feature_manifest{0}.json".format(suffix))
    log("writing %s" % train_path)
    train_out.to_parquet(train_path, index=False, compression="zstd")
    log("writing %s" % test_path)
    test_out.to_parquet(test_path, index=False, compression="zstd")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)
    log("manifest: %s" % manifest_path)
    log(
        "features: %d train rows x %d columns (target encodings: %s)"
        % (len(train_out), train_out.shape[1] - 2, info["target_encoding"]["columns"] != [])
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-blocks",
        action="store_true",
        help="persist every feature block (used as the input of the ablation study)",
    )
    parser.add_argument(
        "--linear",
        action="store_true",
        help="persist the tree set plus target encodings (for linear / neural models)",
    )
    parser.add_argument(
        "--blocks",
        default="",
        help="comma separated feature blocks to persist (default: recommended set)",
    )
    parser.add_argument("--tag", default="", help="suffix for the output files")
    parser.add_argument(
        "--te-alpha",
        type=float,
        default=TE_ALPHA,
        help="smoothing strength of the target encoder (larger = more shrinkage)",
    )
    args = parser.parse_args()

    if args.blocks:
        keep_blocks = [b.strip() for b in args.blocks.split(",") if b.strip()]
    elif args.all_blocks:
        keep_blocks = None
    elif args.linear:
        keep_blocks = RECOMMENDED_BLOCKS + NON_TREE_BLOCKS
    else:
        keep_blocks = RECOMMENDED_BLOCKS
    # Target encodings are only computed when the requested blocks need them.
    use_te = keep_blocks is None or "te" in keep_blocks

    tag = args.tag or ("" if args.blocks or not args.all_blocks else "all")
    train_out, test_out, info = build(
        use_target_encoding=use_te, keep_blocks=keep_blocks, te_alpha=args.te_alpha
    )
    save_artifacts(train_out, test_out, info, tag=tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
