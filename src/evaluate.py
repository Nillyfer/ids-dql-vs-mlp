"""
evaluate.py - Test the trained models and compare their performance.

Labels: 0 = benign, 1 = attack (attack is the positive class).
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

# False-alarm budget: share of benign traffic an operator accepts being flagged.
# Used for the "fixed_*" metrics below and by tune.py / the tuned MLP.
TARGET_FPR = 0.01


def threshold_at_fpr(benign_scores, target_fpr=TARGET_FPR):
    """Threshold t such that flagging "score > t" flags at most target_fpr of
    these benign rows. Call it with VALIDATION benign scores, never test ones."""
    return float(np.quantile(np.asarray(benign_scores), 1 - target_fpr, method="higher"))


def attack_scores(model, X):
    """A score per row: higher = more likely attack. None if the model has none."""
    if hasattr(model, "predict_proba"):          # RF and other scikit-learn models
        return model.predict_proba(X)[:, 1]
    try:
        return np.asarray(model.score(X))        # DQL: Q(attack) - Q(benign)
    except (TypeError, AttributeError):
        return None


def compute_metrics(y_true, y_pred, unseen_mask, scores=None):
    """
    y_true      : true labels of the test rows
    y_pred      : predicted labels of the test rows
    unseen_mask : True for test rows from the held-out (zero-day) family
    scores      : optional attack scores, for the threshold-free metrics
    """
    benign = y_true == 0
    # Known attacks: attack rows from families the model saw during training
    known_attack = (y_true == 1) & ~unseen_mask

    # Overall confusion-matrix counts (labels fixed so it is always 2x2)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    res = {
        # Same four metrics as the paper
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),

        # Share of known (seen in training) attacks that were detected
        "recall_known": (y_pred[known_attack] == 1).mean(),

        # Share of held-out (zero-day) attacks that were detected
        "recall_unseen": (y_pred[unseen_mask] == 1).mean(),

        # Share of benign traffic wrongly flagged as attack (false alarms)
        "false_positive_rate": (y_pred[benign] == 1).mean(),

        # Overall counts over the whole test set
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,

        # Counts for the held-out (zero-day) family only
        "unseen_caught": (y_pred[unseen_mask] == 1).sum(),
        "unseen_total": unseen_mask.sum(),
    }

    # Threshold-free metrics: compare models at the same false-alarm level
    if scores is not None:
        res["roc_auc"] = roc_auc_score(y_true, scores)
        m = unseen_mask | benign                       # unknown attacks vs benign only
        res["roc_auc_unseen"] = roc_auc_score(y_true[m], scores[m])
        fpr, tpr, _ = roc_curve(y_true[m], scores[m])
        res["recall_unseen_at_1pct_fpr"] = tpr[fpr <= 0.01].max()
    return res


def fixed_fpr_metrics(model, split, scores, target_fpr=TARGET_FPR):
    """Metrics at the SAME false-alarm budget for every model.

    The threshold is chosen on the validation benign rows so that target_fpr
    of them are flagged; it is then applied to the test rows. Unlike
    recall_unseen_at_1pct_fpr (which picks the threshold on the test set),
    this is what an operator could actually do, so it is a fair comparison of
    models whose default thresholds differ (DQL: Q-difference > 0, MLP/RF: 0.5).
    """
    threshold = threshold_at_fpr(attack_scores(model, split.X_val[split.y_val == 0]), target_fpr)
    y_pred = (scores > threshold).astype(np.int64)
    unseen = split.unseen_mask()
    benign = split.y_test == 0
    known_attack = (split.y_test == 1) & ~unseen
    return {
        "fixed_target_fpr": target_fpr,
        "fixed_threshold": threshold,
        "fixed_fpr": (y_pred[benign] == 1).mean(),            # close to target_fpr
        "fixed_recall_unseen": (y_pred[unseen] == 1).mean(),
        "fixed_recall_known": (y_pred[known_attack] == 1).mean(),
        "fixed_precision": precision_score(split.y_test, y_pred, zero_division=0),
        "fixed_f1": f1_score(split.y_test, y_pred, zero_division=0),
    }


def evaluate_model(model, split, return_predictions=False):
    """Predict the test rows of a split and return the metrics.

    With return_predictions=True, returns (metrics, y_pred, scores) so the
    predictions can be reused (e.g. by family_recall) without predicting again.
    """
    start = time.perf_counter()
    y_pred = np.asarray(model.predict(split.X_test))
    predict_time = time.perf_counter() - start

    scores = attack_scores(model, split.X_test)
    results = compute_metrics(split.y_test, y_pred, split.unseen_mask(), scores)
    results["predict_time_s"] = predict_time
    if scores is not None:
        results.update(fixed_fpr_metrics(model, split, scores))

    # numpy numbers -> plain Python numbers (counts stay whole numbers)
    counts = {"tp", "fp", "tn", "fn", "unseen_caught", "unseen_total"}
    results = {name: int(value) if name in counts else float(value)
               for name, value in results.items()}
    if return_predictions:
        return results, y_pred, scores
    return results


# FPR values where the ROC curves are saved: dense at low FPR (where an IDS
# has to work), the same grid for every run so curves can be averaged over seeds
ROC_FPR_GRID = np.unique(np.concatenate([[0.0], np.logspace(-5, 0, 151),
                                         np.linspace(0, 1, 51)]))


def roc_points(y_true, scores, unseen_mask):
    """ROC curves on ROC_FPR_GRID, as rows (curve, fpr, tpr).

    curve "all"    : every attack vs benign (whole test set)
    curve "unseen" : the unknown (held-out) family vs benign only
    """
    benign = y_true == 0
    rows = []
    for curve, mask in [("all", np.ones_like(benign)), ("unseen", unseen_mask | benign)]:
        fpr, tpr, _ = roc_curve(y_true[mask], scores[mask])
        # Best TPR reachable at each grid FPR (step function, like recall_unseen_at_1pct_fpr)
        idx = np.searchsorted(fpr, ROC_FPR_GRID, side="right") - 1
        rows += [{"curve": curve, "fpr": float(f), "tpr": float(tpr[i])}
                 for f, i in zip(ROC_FPR_GRID, idx)]
    return rows


def family_recall(y_pred, split):
    """One row per family in the test set: how many rows were flagged as attack.

    For attack families this is the detection rate (recall) of that family;
    for Benign it is the false positive rate. "unseen" marks the held-out family.
    """
    rows = []
    for family in pd.unique(split.fam_test):
        rows_of_family = split.fam_test == family
        flagged = int((y_pred[rows_of_family] == 1).sum())
        total = int(rows_of_family.sum())
        rows.append({
            "family": str(family),
            "unseen": bool(family == split.holdout),
            "rows": total,
            "flagged_as_attack": flagged,
            "flagged_rate": flagged / total,
        })
    return rows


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
    main_metrics = ["accuracy", "precision", "recall", "f1",
                    "recall_known", "recall_unseen", "false_positive_rate"]
    print(table.groupby(["holdout", "model"])[main_metrics].mean().round(4).to_string())

    return summary