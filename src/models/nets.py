"""
nets.py - Shared pieces for the MLP and DQL models.

Both models MUST build their network with make_net(), so the only difference
between them is how the network is trained (labels vs rewards).

    from models.nets import make_net, set_seed, subsample_indices
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn

# Architecture from Kara et al. (2025): three hidden layers, ReLU.
HIDDEN = (128, 64, 32)


def make_net(n_features: int, n_outputs: int = 2, hidden=HIDDEN,
             dropout: float = 0.0) -> nn.Sequential:
    """n_features -> 128 -> 64 -> 32 -> n_outputs (ReLU between layers).

    n_outputs = 2 for benign / attack.
    MLP: the 2 outputs are class scores (logits).
    DQL: the 2 outputs are Q-values for the actions "say benign" / "say attack".

    dropout > 0 adds a Dropout layer after each hidden layer (used only by the
    tuned MLP). The default 0 is the paper setup. Dropout has no weights, so
    with the same seed the starting weights are identical either way.
    """
    layers, d = [], n_features
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = h
    layers.append(nn.Linear(d, n_outputs))
    return nn.Sequential(*layers)


def set_seed(seed: int) -> None:
    """Fix every source of randomness, so a run with the same seed is repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def subsample_indices(y: np.ndarray, max_rows: int | None, seed: int) -> np.ndarray:
    """Row positions of a random subset of at most max_rows rows, keeping the
    benign/attack ratio. Returns all rows if max_rows is None or larger than y.

    Use the SAME max_rows and seed for the MLP and DQL so both train on the
    exact same rows.
    """
    n = len(y)
    if max_rows is None or max_rows >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    picked = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        k = max(1, round(len(idx) * max_rows / n))
        picked.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
    out = np.concatenate(picked)
    rng.shuffle(out)
    return out