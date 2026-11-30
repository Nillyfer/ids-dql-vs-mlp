"""
tune_dql.py - Try different DQL settings WITHOUT touching the real test data.

How it stays fair:
  We take one outer split (e.g. Bot held out, seed 0) and never look at its
  test set. Inside its training data, each KNOWN attack family takes a turn
  as a "pretend unknown" attack (inner_folds in splits.py). Settings are judged
  on how well they catch these pretend-unknown attacks.

Run from the project root:
    python src/tune_dql.py                         # all candidates
    python src/tune_dql.py --only baseline gamma0  # just some of them
    python src/tune_dql.py --rows 200000           # rows per training run (speed)

Saves every result to results/tuning_dql.csv (one row per setting x pretend family)
and prints a summary table. Record how many settings you tried: the MLP should
get the same tuning budget for a fair comparison.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluate import evaluate_model   # noqa: E402
from models.dql import DQL            # noqa: E402
from splits import inner_folds        # noqa: E402

OUT_FILE = ROOT / "results/tuning_dql.csv"

# Settings to try. "baseline" = the paper's settings .
# Add or remove entries freely; each one is tried on every pretend family.
CANDIDATES = {
    "baseline": {},
    "gamma0": {"gamma": 0.0},                                   # no future reward
    "soft": {"rewards": {"false_negative": -1.0}},              # paper preset
    "aggressive": {"rewards": {"correct_attack": 2.0,
                               "false_negative": -3.0}},        # paper preset
    "fn_heavy": {"rewards": {"false_negative": -5.0}},          # paper preset
    "lr_3e-4": {"lr": 3e-4},
    "target_1000": {"target_update": 1000},
    "buffer_50k": {"buffer_size": 50_000},
}


def main():
    ap = argparse.ArgumentParser(description="Tune DQL on pretend-unknown families.")
    ap.add_argument("--outer", default="Bot", help="outer held-out family (never looked at)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=200_000,
                    help="max training rows per run (0 = all; smaller = faster)")
    ap.add_argument("--only", nargs="+", choices=list(CANDIDATES), default=None,
                    help="only try these candidates")
    args = ap.parse_args()

    names = args.only or list(CANDIDATES)
    print(f"Outer split: {args.outer} held out, seed {args.seed} (its test set is NOT used)")
    print(f"Trying {len(names)} settings: {', '.join(names)}\n")

    rows = []
    for fold in inner_folds(args.outer, args.seed, setup="extended"):
        print(f"--- pretend unknown: {fold.holdout} "
              f"({fold.unseen_mask().sum():,} rows in its test) ---")
        for name in names:
            t0 = time.perf_counter()
            model = DQL(fold.X_train.shape[1], seed=args.seed, verbose=False,
                        max_train_rows=args.rows or None, **CANDIDATES[name])
            model.fit(fold.X_train, fold.y_train)
            res = evaluate_model(model, fold)
            res.update({"setting": name, "pretend_unknown": fold.holdout,
                        "outer": args.outer, "seed": args.seed, "rows": args.rows,
                        "train_time_s": time.perf_counter() - t0})
            rows.append(res)
            print(f"  {name:<12} recall_unseen {res['recall_unseen']:.4f}  "
                  f"FPR {res['false_positive_rate']:.4f}  "
                  f"recall@1%FPR {res.get('recall_unseen_at_1pct_fpr', float('nan')):.4f}  "
                  f"({res['train_time_s']:.0f}s)")
            pd.DataFrame(rows).to_csv(OUT_FILE, index=False)   # save as we go

    table = pd.DataFrame(rows)
    cols = ["recall_unseen", "false_positive_rate", "recall_unseen_at_1pct_fpr",
            "roc_auc_unseen", "recall_known"]
    summary = (table.groupby("setting")[cols].mean()
               .sort_values("recall_unseen", ascending=False).round(4))
    print("\nAverage over the pretend-unknown families (higher recall, lower FPR = better):")
    print(summary.to_string())
    print(f"\nSaved {OUT_FILE}")


if __name__ == "__main__":
    main()