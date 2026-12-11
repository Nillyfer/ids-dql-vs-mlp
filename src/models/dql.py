"""
dql.py - Deep Q-Learning intrusion detector, following Kara et al. (2025).

How it learns (one training step):
  1. Take the next 64 flows from the shuffled training stream (the states).
  2. For each flow, pick an action: 0 = "benign", 1 = "attack".
     With probability epsilon the action is random (exploration),
     otherwise it is the action with the higher Q-value.
  3. Give a reward by checking the true label (see REWARDS).
  4. Store (state, action, reward, next state) in the replay buffer.
  5. Sample 64 stored experiences and move Q(s, a) toward
         reward + gamma * max_a' Q_target(next state, a')
     using mean squared error (the Bellman / TD update).
  6. Decay epsilon; every `target_update` steps copy the network into the
     target network.

At test time the model picks the action with the higher Q-value.
score(X) returns Q(attack) - Q(benign): above 0 means "attack".
The tuned DQL (train_dql_tuned) instead flags "score > threshold", with the
threshold set for a fixed false-alarm rate on validation (like mlp_tuned).

Settings from the paper: network 128-64-32 (ReLU), Adam, lr 0.001,
gamma 0.95, epsilon 1.0 -> 0.01 with decay 0.995, replay buffer 2000,
batch 64, 10 epochs, rewards +1 correct / -2 missed attack / -1 false alarm.
NOT stated in the paper (our choices, report them): target-network update
interval, that epsilon decays once per training step, and how the next state
is chosen (the next flow in the shuffled stream).

Quick test from the project root (small sample, extended setup):
    python src/models/dql.py --family PortScan --seed 0 --rows 50000
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from models.nets import make_net, set_seed, subsample_indices  # noqa: E402

# Rewards from the paper's baseline preset (+2, +1, -2, -1).
# The +2 for a correctly detected UNKNOWN attack can never be earned during
# training (unknown attacks are not in the training data), so it is not used.
REWARDS = {
    "correct_benign": 1.0,   # said benign, was benign
    "correct_attack": 1.0,   # said attack, was attack
    "false_negative": -2.0,  # said benign, was attack (missed attack)
    "false_positive": -1.0,  # said attack, was benign (false alarm)
}


class DQL:
    def __init__(self, n_features: int, *, lr=1e-3, gamma=0.95,
                 eps_start=1.0, eps_min=0.01, eps_decay=0.995,
                 buffer_size=2000, batch_size=64, epochs=10, target_update=100,
                 rewards: dict | None = None, max_train_rows: int | None = None,
                 threshold: float = 0.0, device="cpu", seed=0, verbose=True):
        self.n_features = n_features
        self.lr, self.gamma = lr, gamma
        self.eps_start, self.eps_min, self.eps_decay = eps_start, eps_min, eps_decay
        self.buffer_size, self.batch_size = buffer_size, batch_size
        self.epochs, self.target_update = epochs, target_update
        self.rewards = {**REWARDS, **(rewards or {})}
        self.max_train_rows = max_train_rows
        self.threshold = threshold   # "attack" if score > threshold (paper: 0)
        self.device = torch.device(device)
        self.seed, self.verbose = seed, verbose
        self.history = []        # one dict per epoch
        self.train_time = None   # seconds

    # ------------------------------------------------------------ helpers
    def _reward_table(self) -> torch.Tensor:
        """table[true_label, action] -> reward."""
        r = self.rewards
        return torch.tensor([[r["correct_benign"], r["false_positive"]],
                             [r["false_negative"], r["correct_attack"]]],
                            dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def _q_values(self, X: np.ndarray, chunk=65536) -> np.ndarray:
        self.net.eval()
        out = []
        for i in range(0, len(X), chunk):
            xb = torch.as_tensor(X[i:i + chunk], dtype=torch.float32, device=self.device)
            out.append(self.net(xb).cpu().numpy())
        self.net.train()
        return np.concatenate(out)

    # ------------------------------------------------------------ training
    def fit(self, X, y, X_val=None, y_val=None, on_epoch_end=None):
        """on_epoch_end: optional function(model, epoch), e.g. to score every
        epoch during tuning (tune_dql.py)."""
        set_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        keep = subsample_indices(np.asarray(y), self.max_train_rows, self.seed)
        X_t = torch.as_tensor(np.asarray(X)[keep], dtype=torch.float32, device=self.device)
        y_t = torch.as_tensor(np.asarray(y)[keep], dtype=torch.long, device=self.device)
        n, B = len(y_t), self.batch_size

        self.net = make_net(self.n_features, 2).to(self.device)
        target_net = copy.deepcopy(self.net)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        table = self._reward_table()

        # Replay buffer (circular): states, actions, rewards, next states
        buf_s = torch.zeros(self.buffer_size, self.n_features, device=self.device)
        buf_a = torch.zeros(self.buffer_size, dtype=torch.long, device=self.device)
        buf_r = torch.zeros(self.buffer_size, device=self.device)
        buf_s2 = torch.zeros(self.buffer_size, self.n_features, device=self.device)
        ptr, filled = 0, 0

        eps, step = self.eps_start, 0
        t0 = time.perf_counter()
        for epoch in range(1, self.epochs + 1):
            order = torch.as_tensor(rng.permutation(n), device=self.device)
            ep_reward, ep_loss, n_updates = 0.0, 0.0, 0

            for start in range(0, n, B):
                pos = torch.arange(start, min(start + B, n), device=self.device)
                s = X_t[order[pos]]
                s2 = X_t[order[(pos + 1) % n]]          # next flow in the stream
                labels = y_t[order[pos]]

                # 1-2. epsilon-greedy actions
                with torch.no_grad():
                    greedy = self.net(s).argmax(1)
                random_a = torch.randint(0, 2, greedy.shape, device=self.device)
                explore = torch.rand(len(greedy), device=self.device) < eps
                a = torch.where(explore, random_a, greedy)

                # 3. rewards from the true labels
                r = table[labels, a]
                ep_reward += r.sum().item()

                # 4. store in the replay buffer
                k = len(a)
                slots = (torch.arange(k, device=self.device) + ptr) % self.buffer_size
                buf_s[slots], buf_a[slots], buf_r[slots], buf_s2[slots] = s, a, r, s2
                ptr = (ptr + k) % self.buffer_size
                filled = min(filled + k, self.buffer_size)

                # 5. learn from a random batch of past experiences
                if filled >= B:
                    j = torch.randint(0, filled, (B,), device=self.device)
                    q_sa = self.net(buf_s[j]).gather(1, buf_a[j].unsqueeze(1)).squeeze(1)
                    with torch.no_grad():
                        target = buf_r[j] + self.gamma * target_net(buf_s2[j]).max(1).values
                    loss = nn.functional.mse_loss(q_sa, target)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    ep_loss += loss.item()
                    n_updates += 1

                # 6. exploration decay and target-network sync
                eps = max(self.eps_min, eps * self.eps_decay)
                step += 1
                if step % self.target_update == 0:
                    target_net.load_state_dict(self.net.state_dict())

            row = {"epoch": epoch, "avg_reward": ep_reward / n,
                   "loss": ep_loss / max(1, n_updates), "epsilon": eps,
                   "seconds": time.perf_counter() - t0}
            if X_val is not None:
                pred = (self.score(X_val) > 0).astype(int)
                yv = np.asarray(y_val)
                row["val_recall"] = float((pred[yv == 1] == 1).mean())
                row["val_fpr"] = float((pred[yv == 0] == 1).mean())
            self.history.append(row)
            if self.verbose:
                extra = (f"  val recall {row['val_recall']:.4f}  val FPR {row['val_fpr']:.4f}"
                         if "val_recall" in row else "")
                print(f"epoch {epoch:>2}  avg reward {row['avg_reward']:+.4f}  "
                      f"loss {row['loss']:.4f}  eps {eps:.3f}  {row['seconds']:.0f}s{extra}")
            if on_epoch_end is not None:
                on_epoch_end(self, epoch)

        self.train_time = time.perf_counter() - t0
        return self

    # ------------------------------------------------------------ prediction
    def score(self, X) -> np.ndarray:
        """Q(attack) - Q(benign). Higher = more likely attack; > 0 means 'attack'."""
        q = self._q_values(np.asarray(X))
        return q[:, 1] - q[:, 0]

    def predict(self, X) -> np.ndarray:
        return (self.score(X) > self.threshold).astype(int)


def train_dql(X_train, y_train, random_state=0):
    """Same shape as train_rf: takes the training data, returns a fitted model."""
    return DQL(X_train.shape[1], seed=random_state).fit(X_train, y_train)


def train_dql_gamma0(X_train, y_train, random_state=0):
    """The paper DQL with gamma = 0 (no future-reward term), everything else
    unchanged. The next flow does not depend on the action, so in theory the
    gamma term is the same for both actions and cannot change the decision;
    this model checks that in practice."""
    return DQL(X_train.shape[1], gamma=0.0, seed=random_state).fit(X_train, y_train)


def train_dql_tuned(X_train, y_train, tuned_config, X_val=None, y_val=None, random_state=0):
    """Tuned DQL: the paper DQL with the learning rate and epochs tune_dql.py
    picked for this held-out family (same method as mlp_tuned).

    The decision threshold is NOT taken from tuning: after training, it is set
    so that tuned_config["target_fpr"] (e.g. 1%) of the validation benign rows
    are flagged. The validation rows are only used for that, not during
    training, so train time stays comparable with the plain DQL.
    """
    from evaluate import threshold_at_fpr   # src/ is on the path when run from src/

    if X_val is None or y_val is None:
        raise ValueError("dql_tuned needs X_val / y_val to set its threshold")
    settings = tuned_config["settings"]
    model = DQL(X_train.shape[1], lr=settings["learning_rate"], epochs=settings["epochs"],
                seed=random_state).fit(X_train, y_train)
    model.threshold = threshold_at_fpr(model.score(X_val[y_val == 0]),
                                       tuned_config["target_fpr"])
    return model


# ---------------------------------------------------------------- quick test
def main() -> None:
    from splits import load_split

    ap = argparse.ArgumentParser(description="Quick DQL run on one split.")
    ap.add_argument("--family", default="PortScan")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=50000, help="max training rows (0 = all)")
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()

    s = load_split(args.family, args.seed, setup="extended")
    print(f"Held out: {s.holdout} | seed {s.seed} | train rows {len(s.y_train):,} "
          f"(using {args.rows or 'all'}) | features {s.X_train.shape[1]}")

    model = DQL(s.X_train.shape[1], epochs=args.epochs,
                max_train_rows=args.rows or None, seed=args.seed)
    model.fit(s.X_train, s.y_train, s.X_val, s.y_val)

    t0 = time.perf_counter()
    pred = model.predict(s.X_test)
    predict_time = time.perf_counter() - t0

    unseen = s.unseen_mask()
    benign = s.y_test == 0
    known_attack = (s.y_test == 1) & ~unseen
    print(f"\nTrain time {model.train_time:.1f}s | predict time {predict_time:.2f}s")
    print(f"Recall on UNKNOWN {s.holdout}: {pred[unseen].mean():.4f}  "
          f"({pred[unseen].sum():,} of {unseen.sum():,} caught)")
    print(f"Recall on known attacks:   {pred[known_attack].mean():.4f}")
    print(f"False positive rate:       {pred[benign].mean():.4f}  "
          f"({pred[benign].sum():,} of {benign.sum():,} benign flagged)")


if __name__ == "__main__":
    main()