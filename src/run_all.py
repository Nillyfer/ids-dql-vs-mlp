"""
run_all.py - Run the whole pipeline: every model x held-out family x seed.

Run from the project root (after preprocess.py and splits.py):
    python src/run_all.py                          # paper setup, all seeds
    python src/run_all.py --setup extended
    python src/run_all.py --models rf --seeds 0    # quick test

Saves:
    results/runs_<setup>.csv      (one row per run, updated after every run)
    results/summary_<setup>.csv   (mean and std over seeds)
    results/history_<setup>.csv   (per-epoch training curves of the MLPs and DQL)
    results/family_recall_<setup>.csv (share of each test family flagged as attack)
    results/roc_<setup>.csv       (ROC curve points, for models that give scores)
"""
import argparse
from pathlib import Path

import pandas as pd

from evaluate import compare_models, evaluate_model, family_recall, roc_points
from splits import load_config, load_split
from train import MODELS, train_model

ROOT = Path(__file__).resolve().parents[1]


def save_rows(new_rows, file, model, holdout, seed):
    """Add the rows of one run to a CSV. Rows already there for the same
    (model, holdout, seed) are replaced, so re-running never creates duplicates."""
    new_rows = pd.DataFrame(new_rows)
    if file.exists():
        old = pd.read_csv(file)
        same_run = ((old["model"] == model) & (old["holdout"] == holdout)
                    & (old["seed"] == seed))
        new_rows = pd.concat([old[~same_run], new_rows], ignore_index=True)
    new_rows.to_csv(file, index=False)


def save_run(results, runs_file):
    """Add one run (one row of metrics) to the runs CSV."""
    save_rows([results], runs_file, results["model"], results["holdout"], results["seed"])


def save_history(model, model_name, family, seed, history_file):
    """Save the per-epoch training curve (models without one, like RF, are skipped)."""
    history = getattr(model, "history", None)
    if not history:
        return
    rows = [{"model": model_name, "holdout": family, "seed": seed, **epoch_row}
            for epoch_row in history]
    save_rows(rows, history_file, model_name, family, seed)


def main():
    # ---------- Read the command-line arguments ----------
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", choices=["paper", "extended"], default="paper")
    parser.add_argument("--models", nargs="+", choices=MODELS.keys(), default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)   # default: from splits.py
    args = parser.parse_args()

    config = load_config(args.setup)
    families = config["holdout_families"]
    seeds = args.seeds if args.seeds is not None else config["seeds"]

    runs_file = ROOT / f"results/runs_{args.setup}.csv"
    history_file = ROOT / f"results/history_{args.setup}.csv"
    family_file = ROOT / f"results/family_recall_{args.setup}.csv"
    roc_file = ROOT / f"results/roc_{args.setup}.csv"
    runs_file.parent.mkdir(parents=True, exist_ok=True)

    for family in families:
        for seed in seeds:
            # ---------- 1. Load the split (family is only in the test set) ----------
            split = load_split(family, seed, setup=args.setup)

            for model_name in args.models:
                print(f"\n{model_name} | held-out: {family} | seed: {seed}")

                # ---------- 2. Train ----------
                model, train_time = train_model(model_name, split, seed, setup=args.setup)

                # ---------- 3. Evaluate ----------
                results, y_pred, scores = evaluate_model(model, split, return_predictions=True)
                results["train_time_s"] = train_time
                print(f"  f1 {results['f1']:.4f} | recall_unseen {results['recall_unseen']:.4f} "
                      f"| train {train_time:.1f}s")

                # ---------- 4. Save this run (right away, so a crash keeps it) ----------
                results = {"model": model_name, "holdout": family, "seed": seed, **results}
                save_run(results, runs_file)
                save_history(model, model_name, family, seed, history_file)
                save_rows([{"model": model_name, "holdout": family, "seed": seed, **row}
                           for row in family_recall(y_pred, split)],
                          family_file, model_name, family, seed)
                if scores is not None:
                    save_rows([{"model": model_name, "holdout": family, "seed": seed, **row}
                               for row in roc_points(split.y_test, scores, split.unseen_mask())],
                              roc_file, model_name, family, seed)

    # ---------- 5. Compare the models (uses every run in the CSV) ----------
    compare_models(runs_file, ROOT / f"results/summary_{args.setup}.csv")


if __name__ == "__main__":
    main()
