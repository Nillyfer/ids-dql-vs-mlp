"""
mlp.py - Plain MLP baseline (no cost sensitivity).

Same network and training settings as the DQL in Kara et al. (2025), Section V-D:
    hidden layers 128-64-32 with ReLU, Adam (lr=0.001), batch size 64, 10 epochs
Differences from the paper's DQL, because this is a supervised classifier:
    - 2 outputs (benign, attack) trained with cross-entropy instead of
      MSE on Q-values
    - no epsilon-greedy, discount factor, replay buffer or rewards
Settings the paper does not give use the PyTorch defaults (weight init,
Adam betas/eps), and there is no dropout, weight decay or learning-rate schedule.
"""
import numpy as np
import torch
from torch import nn

from models.network import build_network


class MLPModel:
    """Wraps the trained network so it has .predict() like the sklearn models."""

    def __init__(self, network, device):
        self.network = network
        self.device = device
        self.history = []   # one dict per epoch: train_loss, val_loss

    def predict(self, X, batch_size=8192):
        # Predict in batches so the large test set fits in memory
        self.network.eval()
        predictions = []
        with torch.no_grad():
            for start in range(0, len(X), batch_size):
                batch = torch.as_tensor(X[start:start + batch_size], device=self.device)
                logits = self.network(batch)
                predictions.append(logits.argmax(dim=1).cpu().numpy())   # larger output wins
        return np.concatenate(predictions)


def average_loss(network, loss_function, X, y, device, batch_size=8192):
    """Mean loss over a whole dataset (used for the validation loss)."""
    network.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[start:start + batch_size], device=device)
            yb = torch.as_tensor(y[start:start + batch_size], device=device)
            total += loss_function(network(xb), yb).item() * len(xb)
    return total / len(X)


def train_mlp(
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    hidden_sizes=(128, 64, 32),
    learning_rate=0.001,
    batch_size=64,
    epochs=10,
    device="cpu",
    random_state=42
):
    # Make the run reproducible (weight init + shuffling)
    torch.manual_seed(random_state)
    generator = torch.Generator().manual_seed(random_state)

    # Build the network and the training tools
    network = build_network(X_train.shape[1], n_outputs=2, hidden_sizes=hidden_sizes).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()   # plain loss, no class weights

    X = torch.as_tensor(X_train, device=device)
    y = torch.as_tensor(y_train, dtype=torch.long, device=device)
    model = MLPModel(network, device)

    for epoch in range(1, epochs + 1):
        # ---------- One pass over the training data, in shuffled mini-batches ----------
        network.train()
        order = torch.randperm(len(X), generator=generator).to(device)
        total_loss = 0.0
        for start in range(0, len(X), batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_function(network(X[idx]), y[idx])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        train_loss = total_loss / len(X)

        # ---------- Validation loss (only to watch training, not to pick the model) ----------
        log = {"epoch": epoch, "train_loss": train_loss}
        if X_val is not None:
            y_val_long = y_val.astype(np.int64)
            log["val_loss"] = average_loss(network, loss_function, X_val, y_val_long, device)
        model.history.append(log)

        val_text = f" | val loss {log['val_loss']:.4f}" if "val_loss" in log else ""
        print(f"  epoch {epoch}/{epochs} | train loss {train_loss:.4f}{val_text}")

    return model
