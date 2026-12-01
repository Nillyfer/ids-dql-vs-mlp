"""
tune.py - Pick the MLP's learning rate and number of epochs so that it
generalizes to UNKNOWN attacks, without ever looking at the unknown family.

Run from the project root (after splits.py), before run_all.py --models mlp_tuned:
    python src/tune.py                          # paper setup
    python src/tune.py --setup extended         # extended setup (more inner folds)
    python src/tune.py --families PortScan      # only one held-out family

How it works, for each real held-out family F (e.g. PortScan):
  1. Inner folds ("practice exams"): splits.inner_folds() uses only F's
     training and validation rows. It hides one KNOWN attack family G at a
     time (e.g. DoS) and treats it as a pretend zero-day: train without G,
     test on G + benign/known rows. One fold per known attack family.
  2. Grid search: every learning rate in LEARNING_RATES is trained on every
     inner fold, with SEEDS seeds, on --subsample of the training rows.
     The network is the same as the DQL's (128-64-32, batch 64, no dropout or
     weight decay): only HOW it is trained is tuned, never its architecture.
  3. Epochs for free: each run trains for max(EPOCHS) epochs and is scored
     after each epoch in EPOCHS, so 1, 2, 3, 5 and 10 epochs cost one run.
  4. Score: inner AUC of pretend zero-day vs benign (threshold-free: does the
     model rank unknown attacks above benign traffic?). The (learning rate,
     epochs) pair with the best average over folds and seeds wins.
     The paper's setting (lr 0.001, 10 epochs) is in the grid, so the winner
     is at least as good as the plain MLP on the practice exams.
  5. The threshold is not tuned: every model flags the share TARGET_FPR (1%)
     of benign validation rows (see evaluate.threshold_at_fpr). The final
     mlp_tuned sets it on its own validation set (models/mlp.py).

Saves:
    results/<setup>/tuning.csv       one row per (learning rate, epochs, seed, inner fold)
    results/<setup>/tuning_time.csv  total tuning time per held-out family
    results/<setup>/mlp_tuned.json   chosen settings per held-out family, with
                                     their inner scores per pretend zero-day
                                     (compare them with the real test scores)

The tuning time is a real cost of mlp_tuned: report it next to train_time_s,
which only covers the final training run.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluate import TARGET_FPR, threshold_at_fpr
from models.mlp import train_mlp
from models.nets import HIDDEN
from splits import inner_folds, load_config

ROOT = Path(__file__).resolve().parents[1]

# The grid: 4 learning rates x 5 epoch counts = 20 settings
LEARNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3]
EPOCHS = [1, 2, 3, 5, 10]          # scored during one 10-epoch run
SEEDS = [0, 1, 2]
# Fixed: same network and batch size as the DQL (Kara et al.)
FIXED = {"hidden_sizes": HIDDEN, "batch_size": 64}

METRICS = ["inner_auc_unseen", "inner_recall_unseen", "inner_fpr", "inner_recall_known"]
SELECT = "inner_auc_unseen"        # ties broken by inner_recall_unseen


def config_path(setup):
    return ROOT / "results" / setup / "mlp_tuned.json"


def load_tuned_config(holdout, setup):
    """Chosen settings for one held-out family (used by train.py)."""
    path = config_path(setup)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run: python src/tune.py --setup {setup}")
    configs = json.loads(path.read_text())
    if holdout not in configs:
        raise KeyError(f"No tuned settings for {holdout!r} in {path} - run tune.py for it")
    if "settings" not in configs[holdout]:
        raise KeyError(f"{path} is in an old format - rerun: python src/tune.py --setup {setup}")
    return configs[holdout]


def subsample(X, y, fraction, seed):
    """Random part of the training rows, to make tuning faster."""
    if fraction >= 1:
        return X, y
    rng = np.random.default_rng(seed)
    keep = rng.random(len(X)) < fraction
    return X[keep], y[keep]


def score_on_fold(model, fold, target_fpr):
    """How well a trained model catches the pretend zero-day of one inner fold."""
    # Threshold from the inner VALIDATION benign rows: target_fpr of them flagged
    threshold = threshold_at_fpr(
        model.predict_attack_probability(fold.X_val[fold.y_val == 0]), target_fpr)

    p_attack = model.predict_attack_probability(fold.X_test)
    unseen = fold.unseen_mask()
    benign = fold.y_test == 0
    known_attack = (fold.y_test == 1) & ~unseen
    flagged = p_attack > threshold
    rows = unseen | benign   # pretend zero-day vs benign only
    return {
        "inner_auc_unseen": roc_auc_score(fold.y_test[rows], p_attack[rows]),
        "inner_recall_unseen": flagged[unseen].mean(),
        "inner_fpr": flagged[benign].mean(),
        "inner_recall_known": flagged[known_attack].mean() if known_attack.any() else np.nan,
    }


def tune_family(holdout, setup, fraction, target_fpr):
    """Grid search for one real held-out family.
    Returns (chosen entry for mlp_tuned.json, rows for tuning.csv, timing row)."""
    family_start = time.time()
    folds = list(inner_folds(holdout, 0, setup=setup))   # built from outer seed 0
    print(f"\n=== held-out {holdout}: pretend zero-days = {[f.holdout for f in folds]} ===")

    rows = []
    for lr in LEARNING_RATES:
        for seed in SEEDS:
            for fold in folds:
                start = time.time()
                X_tr, y_tr = subsample(fold.X_train, fold.y_train, fraction, seed)

                def score_epoch(model, epoch):
                    if epoch in EPOCHS:
                        rows.append({"holdout": holdout, "learning_rate": lr, "epochs": epoch,
                                     "seed": seed, "fold": fold.holdout,
                                     **score_on_fold(model, fold, target_fpr)})

                train_mlp(X_tr, y_tr, learning_rate=lr, epochs=max(EPOCHS), **FIXED,
                          verbose=False, random_state=seed, on_epoch_end=score_epoch)
                print(f"lr {lr:g} | seed {seed} | pretend {fold.holdout}: "
                      f"AUC after {EPOCHS} epochs = "
                      f"{[round(r['inner_auc_unseen'], 4) for r in rows[-len(EPOCHS):]]} "
                      f"({time.time() - start:.0f}s)")

    # Average over seeds and folds; best AUC wins
    table = pd.DataFrame(rows)
    means = (table.groupby(["learning_rate", "epochs"])[METRICS].mean()
                  .sort_values([SELECT, "inner_recall_unseen"], ascending=False))
    best_lr, best_epochs = means.index[0]
    best = table[(table["learning_rate"] == best_lr) & (table["epochs"] == best_epochs)]
    entry = {
        "settings": {"learning_rate": float(best_lr), "epochs": int(best_epochs),
                     "hidden_sizes": list(FIXED["hidden_sizes"]),
                     "batch_size": FIXED["batch_size"]},
        "target_fpr": target_fpr,
        "selected_by": SELECT,
        "inner": {m: float(best[m].mean()) for m in METRICS},
        "inner_per_fold": {fold: {m: float(part[m].mean()) for m in METRICS}
                           for fold, part in best.groupby("fold")},
    }

    total_time = time.time() - family_start   # includes loading the inner folds
    timing = {"holdout": holdout, "setup": setup, "inner_folds": len(folds),
              "settings_tried": len(means), "seeds": len(SEEDS), "subsample": fraction,
              "tuning_time_s": total_time}
    print(f"\nInner AUC per setting (mean over folds and seeds):\n"
          f"{means[SELECT].unstack().round(4).to_string()}")
    print(f"chosen for {holdout}: lr {best_lr:g}, {best_epochs} epochs "
          f"| inner AUC {entry['inner'][SELECT]:.4f} | tuning took {total_time / 60:.1f} min")
    return entry, rows, timing


def merge_csv(file, new, families):
    """Replace the rows of `families` in a CSV and keep the others
    (old files with different columns are replaced entirely)."""
    new = pd.DataFrame(new)
    if file.exists():
        old = pd.read_csv(file)
        if set(old.columns) == set(new.columns):
            new = pd.concat([old[~old["holdout"].isin(families)], new], ignore_index=True)
    new.to_csv(file, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", choices=["paper", "extended"], default="paper")
    parser.add_argument("--families", nargs="+", default=None)   # default: every held-out family
    parser.add_argument("--subsample", type=float, default=0.2)
    parser.add_argument("--target-fpr", type=float, default=TARGET_FPR)
    args = parser.parse_args()

    families = args.families or load_config(args.setup)["holdout_families"]

    # Keep settings already found for other families (current format only)
    path = config_path(args.setup)
    path.parent.mkdir(parents=True, exist_ok=True)
    configs = json.loads(path.read_text()) if path.exists() else {}
    configs = {k: v for k, v in configs.items() if "settings" in v}
    all_rows, timings = [], []

    for family in families:
        entry, rows, timing = tune_family(family, args.setup, args.subsample, args.target_fpr)
        configs[family] = entry
        all_rows += rows
        timings.append(timing)
        path.write_text(json.dumps(configs, indent=2))   # save after each family

    merge_csv(path.parent / "tuning.csv", all_rows, families)
    merge_csv(path.parent / "tuning_time.csv", timings, families)
    print(f"\nSaved {path}, tuning.csv and tuning_time.csv in {path.parent}")


if __name__ == "__main__":
    main()
