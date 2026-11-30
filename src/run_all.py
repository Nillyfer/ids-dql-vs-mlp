"""
run_all.py - Run the whole pipeline: every model x held-out family x seed.

Run from the project root (after preprocess.py and splits.py):
    python src/run_all.py                          # paper setup, all seeds
    python src/run_all.py --setup extended
    python src/run_all.py --models rf --seeds 0    # quick test

Saves:
    results/runs_<setup>.csv      (one row per run, updated after every run)
    results/summary_<setup>.csv   (mean and std over seeds)
"""
import argparse
from pathlib import Path

import pandas as pd

from evaluate import compare_models, evaluate_model
from splits import load_config, load_split
from train import MODELS, train_model
from features import apply_selection, correlation_filter


ROOT = Path(__file__).resolve().parents[1]


def save_run(results, runs_file):
    """Add one run to the CSV. If the same (model, holdout, seed) is already
    there, the old row is replaced, so re-running never creates duplicates."""
    new_row = pd.DataFrame([results])
    if runs_file.exists():
        runs = pd.read_csv(runs_file)
        same_run = ((runs["model"] == results["model"])
                    & (runs["holdout"] == results["holdout"])
                    & (runs["seed"] == results["seed"]))
        runs = pd.concat([runs[~same_run], new_row], ignore_index=True)
    else:
        runs = new_row
    runs.to_csv(runs_file, index=False)


def main():
    # ---------- Read the command-line arguments ----------
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", choices=["paper", "extended"], default="paper")
    parser.add_argument("--models", nargs="+", choices=MODELS.keys(), default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)   # default: from splits.py
    parser.add_argument("--drop-port", action="store_true", help="remove Destination Port from the features")
    parser.add_argument("--select-features", action="store_true",
                        help="drop highly correlated features (decided on training data only)")
    parser.add_argument("--corr-threshold", type=float, default=0.95)
    args = parser.parse_args()

    config = load_config(args.setup)
    families = config["holdout_families"]
    seeds = args.seeds if args.seeds is not None else config["seeds"]
    
    tag = ("_noport" if args.drop_port else "") + ("_fs" if args.select_features else "")
    runs_file = ROOT / f"results/runs_{args.setup}{tag}.csv"
    runs_file.parent.mkdir(parents=True, exist_ok=True)

    for family in families:
        for seed in seeds:
            # ---------- 1. Load the split (family is only in the test set) ----------
            split = load_split(family, seed, setup=args.setup, drop_port=args.drop_port or None)
            if args.select_features:
                n_before = split.X_train.shape[1]
                keep = correlation_filter(split.X_train, args.corr_threshold, seed=seed)
                apply_selection(split, keep)
                print(f"  feature selection: kept {len(keep)} of {n_before} features")
            for model_name in args.models:
                print(f"\n{model_name} | held-out: {family} | seed: {seed}")

                # ---------- 2. Train ----------
                model, train_time = train_model(model_name, split, seed)

                # ---------- 3. Evaluate ----------
                results = evaluate_model(model, split)
                results["train_time_s"] = train_time
                results["n_features"] = split.X_train.shape[1]
                print(f"  f1 {results['f1']:.4f} | recall_unseen {results['recall_unseen']:.4f} "
                      f"| train {train_time:.1f}s")

                # ---------- 4. Save this run (right away, so a crash keeps it) ----------
                results = {"model": model_name, "holdout": family, "seed": seed, **results}
                save_run(results, runs_file)

    # ---------- 5. Compare the models (uses every run in the CSV) ----------
    compare_models(runs_file, ROOT / f"results/summary_{args.setup}{tag}.csv")

if __name__ == "__main__":
    main()
