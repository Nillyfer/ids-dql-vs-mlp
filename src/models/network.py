"""
network.py - The neural network shared by the MLP and the DQL.

Architecture follows Kara et al. (2025), Section V:
    input (one neuron per feature)
    -> 128 -> ReLU -> 64 -> ReLU -> 32 -> ReLU
    -> output (linear, one neuron per class / action)

The MLP reads the outputs as class scores (logits); the DQL reads them as
Q-values. Using the same class for both keeps the two models identical in size.
"""
from torch import nn


def build_network(n_features, n_outputs=2, hidden_sizes=(128, 64, 32), dropout=0.0):
    """dropout > 0 adds a Dropout layer after each hidden layer (0 = paper setup)."""
    layers = []
    size_in = n_features
    for size_out in hidden_sizes:
        layers.append(nn.Linear(size_in, size_out))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        size_in = size_out

    # Last layer is linear (no activation)
    layers.append(nn.Linear(size_in, n_outputs))
    return nn.Sequential(*layers)
