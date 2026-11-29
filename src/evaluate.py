"""
evaluate.py - Test the trained models and compare their performance.

Labels: 0 = benign, 1 = attack (attack is the positive class).
"""
import time

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def compute_metrics(y_true, y_pred, unseen_mask):
    """
    y_true      : true labels of the test rows
    y_pred      : predicted labels of the test rows
    unseen_mask : True for test rows from the held-out (zero-day) family
    """
    benign = y_true == 0

    return {
        # Same four metrics as the paper
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),

        # Share of held-out (zero-day) attacks that were detected
        "recall_unseen": (y_pred[unseen_mask] == 1).mean(),

        # Share of benign traffic wrongly flagged as attack (false alarms)
        "false_positive_rate": (y_pred[benign] == 1).mean(),
    }


def evaluate_model(model, split):
    """Predict the test rows of a split and return the metrics."""
    start = time.time()
    y_pred = model.predict(split.X_test)
    predict_time = time.time() - start

    results = compute_metrics(split.y_test, y_pred, split.unseen_mask())
    results["predict_time_s"] = predict_time

    # numpy numbers -> plain floats
    return {name: float(value) for name, value in results.items()}


def compare_models(runs_file, out_file):
    """Average each metric over the seeds, per model and held-out family.

    runs_file : CSV with one row per run ("model", "holdout", "seed" + metrics)
    out_file  : where to save the summary CSV
    """
    table = pd.read_csv(runs_file)
    summary = (table.drop(columns="seed")
                    .groupby(["holdout", "model"])
                    .agg(["mean", "std"])
                    .round(4))

    summary.to_csv(out_file)
    print(f"\nSaved {out_file}")

    # Print the main metrics (mean over seeds)
    main_metrics = ["accuracy", "precision", "recall", "f1", "recall_unseen", "false_positive_rate"]
    print(table.groupby(["holdout", "model"])[main_metrics].mean().round(4).to_string())

    return summary
