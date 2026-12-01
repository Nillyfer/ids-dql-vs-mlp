"""
mlp.py - MLP models: plain (train_mlp), cost-sensitive (train_mlp_cost)
and tuned (train_mlp_tuned: settings chosen by tune.py, threshold set for a
fixed false-alarm rate on validation).

Same network and training settings as the DQL in Kara et al. (2025), Section V-D:
    hidden layers 128-64-32 with ReLU, Adam (lr=0.001), batch size 64, 10 epochs
Differences from the paper's DQL, because this is a supervised classifier:
    - 2 outputs (benign, attack) trained with cross-entropy instead of
      MSE on Q-values
    - no epsilon-greedy, discount factor, replay buffer or rewards
Settings the paper does not give use the PyTorch defaults (weight init,
Adam betas/eps), and there is no dropout, weight decay or learning-rate schedule.
"""
import time

import numpy as np
import torch
from torch import nn

from models.nets import make_net, set_seed


def rewards_to_class_weights(r_correct_benign=1.0, r_correct_attack=1.0, p_fp=-1.0, p_fn=-2.0):
    """Turn the paper's DQL rewards into cross-entropy class weights.

    Default values are the paper's baseline rewards (Section V-E):
    correct benign +1, correct known attack +1, false positive -1, false negative -2.

    The weight of a class is how much reward is lost by getting a row of that
    class wrong instead of right:
        benign: r_correct_benign - p_fp = 1 - (-1) = 2
        attack: r_correct_attack - p_fn = 1 - (-2) = 3
    So a missed attack costs 1.5x as much as a false alarm.
    (The paper's +2 reward for unknown attacks cannot be used: unknown attacks
    are never in the training data.)
    """
    return [r_correct_benign - p_fp, r_correct_attack - p_fn]


class MLPModel:
    """Wraps the trained network so it has .predict() like the sklearn models."""

    def __init__(self, network, device, threshold=0.5):
        self.network = network
        self.device = device
        self.threshold = threshold   # predict "attack" if P(attack) > threshold
        self.history = []            # one dict per epoch: train_loss, val_loss, seconds

    def predict_attack_probability(self, X, batch_size=8192):
        # Predict in batches so the large test set fits in memory
        self.network.eval()
        probabilities = []
        with torch.no_grad():
            for start in range(0, len(X), batch_size):
                batch = torch.as_tensor(X[start:start + batch_size], device=self.device)
                logits = self.network(batch)
                probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        return np.concatenate(probabilities)

    def score(self, X):
        """Attack score per row (higher = more likely attack), used by evaluate.py
        for roc_auc, roc_auc_unseen and recall_unseen_at_1pct_fpr."""
        return self.predict_attack_probability(X)

    def predict(self, X):
        # With threshold 0.5 this is the same as "the larger output wins"
        return (self.predict_attack_probability(X) > self.threshold).astype(np.int64)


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
    class_weights=None,   # None = plain MLP; [w_benign, w_attack] = cost-sensitive
    # Extra options for the tuned MLP; these defaults are the paper setup
    dropout=0.0,
    weight_decay=0.0,
    threshold=0.5,
    verbose=True,
    device="cpu",
    random_state=42,
    on_epoch_end=None,    # optional function(model, epoch), e.g. to score every epoch (tune.py)
):
    # Make the run reproducible (weight init + shuffling)
    set_seed(random_state)
    generator = torch.Generator().manual_seed(random_state)

    # Build the network and the training tools
    network = make_net(X_train.shape[1], n_outputs=2, hidden=hidden_sizes,
                       dropout=dropout).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if class_weights is None:
        loss_function = nn.CrossEntropyLoss()   # plain loss, every row counts the same
    else:
        # Rows of each class count class_weights[class] times in the loss
        weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
        loss_function = nn.CrossEntropyLoss(weight=weights)

    X = torch.as_tensor(X_train, device=device)
    y = torch.as_tensor(y_train, dtype=torch.long, device=device)
    model = MLPModel(network, device, threshold=threshold)

    start_time = time.perf_counter()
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
        log["seconds"] = time.perf_counter() - start_time   # time since training started
        model.history.append(log)

        val_text = f" | val loss {log['val_loss']:.4f}" if "val_loss" in log else ""
        if verbose:
            print(f"  epoch {epoch}/{epochs} | train loss {train_loss:.4f}{val_text}")
        if on_epoch_end is not None:
            on_epoch_end(model, epoch)

    return model


def train_mlp_cost(X_train, y_train, **kwargs):
    """Cost-sensitive MLP: same as train_mlp, but the loss uses class weights
    taken from the paper's DQL rewards (benign 2, attack 3)."""
    return train_mlp(X_train, y_train, class_weights=rewards_to_class_weights(), **kwargs)


def train_mlp_tuned(X_train, y_train, tuned_config, X_val=None, y_val=None, **kwargs):
    """Tuned MLP: train_mlp with the settings tune.py picked for this held-out family.

    The decision threshold is NOT taken from tuning: after training, it is set
    so that tuned_config["target_fpr"] (e.g. 1%) of the validation benign rows
    are flagged. The threshold therefore fits this exact trained network.
    No class weights: the cost of a missed attack is studied separately.
    """
    from evaluate import threshold_at_fpr   # src/ is on the path when run from src/

    if X_val is None or y_val is None:
        raise ValueError("mlp_tuned needs X_val / y_val to set its threshold")
    settings = dict(tuned_config["settings"])
    if "hidden_sizes" in settings:
        settings["hidden_sizes"] = tuple(settings["hidden_sizes"])
    model = train_mlp(X_train, y_train, X_val, y_val, **settings, **kwargs)
    benign_val = model.predict_attack_probability(X_val[y_val == 0])
    model.threshold = threshold_at_fpr(benign_val, tuned_config["target_fpr"])
    return model
