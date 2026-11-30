"""
features.py - Feature selection, decided on TRAINING data only.

correlation_filter: if two features are highly correlated (|r| > threshold),
keep the first and drop the other. Similar in spirit to Kara et al. (2025),
who removed highly correlated features but did not give their threshold.

Used by run_all.py when --select-features is given.
"""
from __future__ import annotations

import numpy as np


def correlation_filter(X_train: np.ndarray, threshold: float = 0.95,
                       sample_rows: int = 200_000, seed: int = 0) -> np.ndarray:
    """Return the column positions to KEEP.

    Correlations are computed on a random sample of training rows (for speed).
    Features are checked in their original order: a feature is kept unless it
    is correlated above `threshold` (in absolute value) with one already kept.
    """
    rng = np.random.default_rng(seed)
    n = len(X_train)
    rows = rng.choice(n, size=min(sample_rows, n), replace=False)
    sample = np.asarray(X_train[rows], dtype=np.float64)

    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(sample, rowvar=False)
    corr = np.nan_to_num(np.abs(corr), nan=0.0)   # constant columns -> treat as uncorrelated

    keep: list[int] = []
    for j in range(sample.shape[1]):
        if all(corr[j, k] <= threshold for k in keep):
            keep.append(j)
    return np.array(keep)


def apply_selection(split, keep: np.ndarray):
    """Keep only the selected columns in train, val and test (in place)."""
    split.X_train = split.X_train[:, keep]
    split.X_val = split.X_val[:, keep]
    split.X_test = split.X_test[:, keep]
    split.feature_names = [split.feature_names[i] for i in keep]
    return split