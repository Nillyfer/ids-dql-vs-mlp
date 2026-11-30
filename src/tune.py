"""
tune.py - Pick MLP settings that generalize to UNKNOWN attacks.

Run from the project root (after splits.py), before run_all.py --models mlp_tuned:
    python src/tune.py                       # paper setup, 20 trials per held-out family
    python src/tune.py --trials 40
    python src/tune.py --families PortScan   # only one held-out family

How it works, for each real held-out family F (e.g. PortScan):
  1. The real test set is never used. Tuning only uses F's training and
     validation rows, through splits.inner_folds().
  2. inner_folds() hides one KNOWN attack family G at a time (e.g. DoS) and
     treats it as a pretend zero-day: train without G, test on G + some
     benign/known rows.
  3. Each trial draws random settings, trains on every inner fold and scores
     them by the average F1 on the inner test sets (F1 rewards catching the
     pretend zero-day without too many false alarms).
  4. The decision threshold costs nothing to try (no retraining), so every
     trained model is scored at each threshold in THRESHOLDS.
  5. The best settings are saved per held-out family; run_all.py then trains
     "mlp_tuned" with them on the full training set, for every seed.

To keep this fast, tuning uses seed 0 and a random part of the inner training
rows (--subsample, default 20%). Final training uses all rows.

Saves:
    results/<setup>/tuning.csv           (every trial and threshold, with trial_time_s)
    results/<setup>/tuning_time.csv      (total tuning time per held-out family)
    results/<setup>/mlp_tuned.json       (best settings per held-out family)

The tuning time is a real cost of mlp_tuned: report it next to train_time_s,
which only covers the final training run.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from models.mlp import train_mlp
from splits import inner_folds, load_config

ROOT = Path(__file__).resolve().parents[1]

# Settings that are tried (one value of each is drawn per trial)
SEARCH_SPACE = {
    "hidden_sizes": [(128, 64, 32), (64, 32), (256, 128, 64), (512, 256, 128)],
    "learning_rate": [1e-4, 3e-4, 1e-3, 3e-3],
    "batch_size": [64, 256, 1024],
    "epochs": [3, 5, 10],
    "dropout": [0.0, 0.1, 0.3],
    "weight_decay": [0.0, 1e-5, 1e-4, 1e-3],
    "attack_weight": [1.0, 1.5, 3.0, 5.0, 10.0],   # benign weight is always 1
}
# Tried for every trained model (cheap, no retraining)
THRESHOLDS = [0.5, 0.3, 0.1, 0.05, 0.01]


def config_path(setup):
    return ROOT / "results" / setup / "mlp_tuned.json"


def load_tuned_config(holdout, setup):
    """Best settings for one held-out family (used by train.py)."""
    path = config_path(setup)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run: python src/tune.py --setup {setup}")
    configs = json.loads(path.read_text())
    if holdout not in configs:
        raise KeyError(f"No tuned settings for {holdout!r} in {path} - run tune.py for it")
    return configs[holdout]


def subsample(X, y, fraction, seed):
    """Random part of the training rows, to make tuning faster."""
    if fraction >= 1:
        return X, y
    rng = np.random.default_rng(seed)
    keep = rng.random(len(X)) < fraction
    return X[keep], y[keep]


def tune_family(holdout, setup, n_trials, fraction, seed=0):
    """Random search for one real held-out family.
    Returns (best config, trial rows, timing row)."""
    family_start = time.time()
    # The inner folds (one per known attack family), loaded once and reused
    folds = list(inner_folds(holdout, seed, setup=setup))
    print(f"\n=== held-out {holdout}: pretend zero-days = {[f.holdout for f in folds]} ===")

    rng = random.Random(seed)
    rows = []
    configs = []   # settings of each trial
    for trial in range(n_trials):
        config = {name: rng.choice(values) for name, values in SEARCH_SPACE.items()}
        configs.append(config)
        start = time.time()

        # Train on every inner fold, keep the scores for every threshold
        scores = {t: {"f1": [], "recall_unseen": [], "fpr": []} for t in THRESHOLDS}
        for fold in folds:
            X_tr, y_tr = subsample(fold.X_train, fold.y_train, fraction, seed)
            settings = dict(config)
            attack_weight = settings.pop("attack_weight")
            model = train_mlp(X_tr, y_tr, class_weights=[1.0, attack_weight],
                              verbose=False, random_state=seed, **settings)

            p_attack = model.predict_attack_probability(fold.X_test)
            unseen = fold.unseen_mask()
            benign = fold.y_test == 0
            for t in THRESHOLDS:
                y_pred = (p_attack > t).astype(np.int64)
                scores[t]["f1"].append(f1_score(fold.y_test, y_pred, zero_division=0))
                scores[t]["recall_unseen"].append((y_pred[unseen] == 1).mean())
                scores[t]["fpr"].append((y_pred[benign] == 1).mean())

        trial_time = time.time() - start
        for t in THRESHOLDS:
            rows.append({
                "holdout": holdout, "trial": trial, "threshold": t,
                **{k: str(v) if isinstance(v, tuple) else v for k, v in config.items()},
                "inner_f1": np.mean(scores[t]["f1"]),
                "inner_recall_unseen": np.mean(scores[t]["recall_unseen"]),
                "inner_fpr": np.mean(scores[t]["fpr"]),
                "trial_time_s": trial_time,   # same for every threshold of a trial
            })

        best_t = max(THRESHOLDS, key=lambda t: np.mean(scores[t]["f1"]))
        print(f"trial {trial + 1}/{n_trials} ({trial_time:.0f}s) {config} "
              f"| best threshold {best_t}: inner f1 {np.mean(scores[best_t]['f1']):.4f}, "
              f"inner recall_unseen {np.mean(scores[best_t]['recall_unseen']):.4f}")

    # Best = highest average inner F1 (ties: higher inner recall on the pretend zero-day)
    table = pd.DataFrame(rows)
    best = table.sort_values(["inner_f1", "inner_recall_unseen"], ascending=False).iloc[0]
    best_config = dict(configs[int(best["trial"])])
    best_config["hidden_sizes"] = list(best_config["hidden_sizes"])   # tuple -> list for JSON
    best_config["threshold"] = float(best["threshold"])

    total_time = time.time() - family_start   # includes loading the inner folds
    timing = {"holdout": holdout, "setup": setup, "trials": n_trials,
              "inner_folds": len(folds), "subsample": fraction,
              "tuning_time_s": total_time, "mean_trial_time_s": total_time / n_trials}
    print(f"best for {holdout}: {best_config} (inner f1 {best['inner_f1']:.4f}) "
          f"| tuning took {total_time / 60:.1f} min")
    return best_config, rows, timing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", choices=["paper", "extended"], default="paper")
    parser.add_argument("--families", nargs="+", default=None)   # default: every held-out family
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--subsample", type=float, default=0.2)
    args = parser.parse_args()

    families = args.families or load_config(args.setup)["holdout_families"]

    # Keep settings already found for other families
    path = config_path(args.setup)
    path.parent.mkdir(parents=True, exist_ok=True)
    configs = json.loads(path.read_text()) if path.exists() else {}
    all_rows, timings = [], []

    for family in families:
        best, rows, timing = tune_family(family, args.setup, args.trials, args.subsample)
        configs[family] = best
        all_rows += rows
        timings.append(timing)
        path.write_text(json.dumps(configs, indent=2))   # save after each family

    trials_file = path.parent / "tuning.csv"
    new = pd.DataFrame(all_rows)
    if trials_file.exists():
        old = pd.read_csv(trials_file)
        new = pd.concat([old[~old["holdout"].isin(families)], new], ignore_index=True)
    new.to_csv(trials_file, index=False)

    time_file = path.parent / "tuning_time.csv"
    new_time = pd.DataFrame(timings)
    if time_file.exists():
        old = pd.read_csv(time_file)
        new_time = pd.concat([old[~old["holdout"].isin(families)], new_time], ignore_index=True)
    new_time.to_csv(time_file, index=False)
    print(f"\nSaved {path}, {trials_file} and {time_file}")


if __name__ == "__main__":
    main()
