"""
plots.py - Figures and tables for the report, made from the CSVs in results/.

Run from the project root, after run_all.py (and tune.py for the tuning plots):
    python src/plots.py                  # paper setup
    python src/plots.py --setup extended

Saves to report/figures/<setup>/ (each figure as .png and .pdf):
    main_metrics       F1, recall on the unknown family and FPR per model
    known_vs_unseen    recall on known attacks vs on the unknown family
    cost_vs_f1         training time vs F1
    seed_spread        every run (one dot per seed), to show the spread
    dataset            rows per family after cleaning
    tuning_grid        inner AUC for each learning rate x epochs (grid search)
    tuning_inner_vs_test  chosen setting: inner (pretend zero-day) vs real recall
    roc                ROC curves (all attacks, and unknown family only) vs benign
    training_curves    MLP train/val loss and DQL reward/loss per epoch
    family_recall      share of each test family flagged as attack, per model
    threshold_effect   unknown-family recall at the default threshold vs at a
                       threshold set on validation for 1% FPR (needs fixed_* columns)
and results/<setup>/report_table.csv (mean +- std per model, ready to paste).

A figure is skipped (with a message) when its input file does not exist yet.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.colors
import matplotlib.ticker

matplotlib.use("Agg")   # no window, only files
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# ---------- Style ----------
# One fixed color per model (the same in every figure), from a palette checked
# for colorblind separation. Four of these are light on white, so bars get
# value labels and every figure has a legend.
MODEL_ORDER = ["dql", "dql_g0", "dql_tuned", "mlp", "mlp_cost", "mlp_tuned", "rf"]
MODEL_COLORS = {
    "dql": "#257de0",        # blue
    "mlp": "#f47230",        # orange
    "mlp_cost": "#00b894",   # aqua
    "mlp_tuned": "#f2a600",  # yellow
    "rf": "#ee7fac",         # magenta
    "dql_tuned": "#008a17",  # green (next slot of the same palette)
    "dql_g0": "#8c564b",     # brown
}
MODEL_LABELS = {"dql": "DQL", "mlp": "MLP", "mlp_cost": "MLP (cost)",
                "mlp_tuned": "MLP (tuned)", "rf": "RF",
                "dql_tuned": "DQL (tuned)", "dql_g0": "DQL (γ=0)"}
MODEL_MARKERS = {"dql": "o", "mlp": "s", "mlp_cost": "D", "mlp_tuned": "^", "rf": "v",
                 "dql_tuned": "P", "dql_g0": "X"}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
# Sequential blue ramp (light -> dark), for ordered values like the threshold
BLUES = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.labelcolor": TEXT,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def models_in(table):
    """Models present in a table, in the fixed order."""
    return [m for m in MODEL_ORDER if m in set(table["model"])]


def label(model, runs=None):
    """Legend name; says how many seeds when a model has fewer than the others."""
    name = MODEL_LABELS.get(model, model)
    if runs is not None:
        seeds = runs.groupby("model")["seed"].nunique()
        if seeds[model] < seeds.max():
            name += f" ({seeds[model]} seed{'s' if seeds[model] > 1 else ''})"
    return name


def save(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"  saved {name}")


def read(path):
    if not path.exists():
        print(f"  skipped: {path.relative_to(ROOT)} not found")
        return None
    return pd.read_csv(path)


def grouped_bars(ax, runs, metric, holdouts, models):
    """Bars per held-out family (groups) and model (bars), with std over seeds."""
    stats = runs.groupby(["holdout", "model"])[metric].agg(["mean", "std"])
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        x = np.arange(len(holdouts)) + (i - (len(models) - 1) / 2) * width
        mean = [stats["mean"].get((h, model), np.nan) for h in holdouts]
        std = [stats["std"].get((h, model), np.nan) for h in holdouts]
        ax.bar(x, mean, width, color=MODEL_COLORS[model], label=label(model, runs),
                      edgecolor="white", linewidth=1)   # white gap between bars
        ax.errorbar(x, mean, yerr=np.nan_to_num(std), fmt="none", ecolor=TEXT_SECONDARY,
                    elinewidth=0.8, capsize=2)
    ax.set_xticks(np.arange(len(holdouts)), holdouts)
    ax.set_xlabel("Unknown (held-out) family")
    ax.tick_params(axis="x", length=0)


# ---------- Figures from runs.csv ----------
def plot_main_metrics(runs, out_dir):
    holdouts, models = sorted(runs["holdout"].unique()), models_in(runs)
    panels = [("f1", "F1 (whole test set)", (0, 1)),
              ("recall_unseen", "Recall on the unknown family", (0, 1)),
              ("false_positive_rate", "False positive rate (benign)", None)]
    fig, axes = plt.subplots(1, 3, figsize=(max(9, 2.2 * len(holdouts) * 1.5), 3.2))
    for ax, (metric, title, ylim) in zip(axes, panels):
        grouped_bars(ax, runs, metric, holdouts, models)
        ax.set_title(title, loc="left")
        if ylim:
            ax.set_ylim(*ylim)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.5, -0.1), ncol=len(models))
    fig.text(0.0, -0.16, "Bars: mean over seeds; whiskers: standard deviation. "
             "Exact values: results/<setup>/report_table.csv.",
             color=TEXT_SECONDARY, fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "main_metrics")


def plot_known_vs_unseen(runs, out_dir):
    holdouts, models = sorted(runs["holdout"].unique()), models_in(runs)
    fig, axes = plt.subplots(1, len(holdouts), figsize=(4.2 * len(holdouts), 3.2), sharey=True,
                             squeeze=False)
    means = runs.groupby(["holdout", "model"])[["recall_known", "recall_unseen"]].mean()
    for ax, holdout in zip(axes[0], holdouts):
        x = np.arange(len(models))
        for offset, metric, hatch in [(-0.2, "recall_known", None),
                                      (0.2, "recall_unseen", "////")]:
            values = [means[metric].get((holdout, m), np.nan) for m in models]
            bars = ax.bar(x + offset, values, 0.4, color=[MODEL_COLORS[m] for m in models],
                          hatch=hatch, edgecolor="white", linewidth=1)
            for bar, value in zip(bars, values):
                ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, value),
                            xytext=(0, 2), textcoords="offset points", ha="center",
                            fontsize=6.5, color=TEXT)
        ax.set_xticks(x, [label(m) for m in models], rotation=20, ha="right")
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"{holdout} unknown", loc="left")
        ax.set_ylim(0, 1.1)
    axes[0][0].set_ylabel("Recall (mean over seeds)")
    # Legend for the two bar styles (color already names the model on the x axis)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#bbbbbb", edgecolor="white", label="Known attacks (seen in training)"),
               Patch(facecolor="#bbbbbb", edgecolor="white", hatch="////",
                     label="Unknown family (zero-day)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    save(fig, out_dir, "known_vs_unseen")


def plot_cost_vs_f1(runs, out_dir, tuning_time=None):
    holdouts, models = sorted(runs["holdout"].unique()), models_in(runs)
    fig, axes = plt.subplots(1, len(holdouts), figsize=(4.6 * len(holdouts), 3.4),
                             squeeze=False)
    # Median time: a few runs were slowed down by the machine being busy
    stats = runs.groupby(["holdout", "model"]).agg(time=("train_time_s", "median"),
                                                   f1=("f1", "mean"))
    for ax, holdout in zip(axes[0], holdouts):
        for model in models:
            if (holdout, model) not in stats.index:
                continue
            t, f1 = stats.loc[(holdout, model)]
            ax.scatter(t, f1, s=60, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                       edgecolor="white", linewidth=1.5, zorder=3, label=label(model, runs))
            below = model == "mlp_cost"   # MLP and MLP (cost) often sit close together
            ax.annotate(label(model), (t, f1), xytext=(6, -11 if below else 4),
                        textcoords="offset points", fontsize=7.5, color=TEXT)
            # Tuned MLP: also show training + tuning time, joined by a line
            if model == "mlp_tuned" and tuning_time is not None:
                row = tuning_time[tuning_time["holdout"] == holdout]
                if len(row):
                    total = t + row["tuning_time_s"].iloc[0]
                    ax.plot([t, total], [f1, f1], color=TEXT_SECONDARY, lw=1, ls=":", zorder=2)
                    ax.scatter(total, f1, s=60, facecolor="white", edgecolor=MODEL_COLORS[model],
                               marker=MODEL_MARKERS[model], linewidth=1.5, zorder=3)
                    ax.annotate("+ tuning", (total, f1), xytext=(6, -9),
                                textcoords="offset points", fontsize=7.5, color=TEXT_SECONDARY)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.margins(x=0.25, y=0.15)
        ax.grid(True, axis="both")
        ax.set_title(f"{holdout} unknown", loc="left")
        ax.set_xlabel("Training time (s, median over seeds, log scale)")
        ax.set_ylabel("F1 (mean over seeds)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.08),
               ncol=len(labels), fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "cost_vs_f1")


def plot_seed_spread(runs, out_dir):
    holdouts, models = sorted(runs["holdout"].unique()), models_in(runs)
    metrics = [("f1", "F1"), ("recall_unseen", "Recall on the unknown family")]
    fig, axes = plt.subplots(len(metrics), len(holdouts),
                             figsize=(4.2 * len(holdouts), 2.6 * len(metrics)), squeeze=False)
    rng = np.random.default_rng(0)   # small sideways jitter so dots do not hide each other
    for row, (metric, name) in enumerate(metrics):
        for col, holdout in enumerate(holdouts):
            ax = axes[row][col]
            for i, model in enumerate(models):
                values = runs[(runs["holdout"] == holdout) & (runs["model"] == model)][metric]
                ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, s=22,
                           color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                           edgecolor="white", linewidth=0.8, zorder=3)
                if len(values):
                    ax.hlines(values.mean(), i - 0.25, i + 0.25, color=TEXT, lw=1, zorder=4)
            ax.set_xticks(range(len(models)), [label(m) for m in models], rotation=20, ha="right")
            ax.tick_params(axis="x", length=0)
            if row == 0:
                ax.set_title(f"{holdout} unknown", loc="left")
            if col == 0:
                ax.set_ylabel(name)
    fig.text(0.0, -0.03, "Each dot is one seed; the black line is the mean.",
             color=TEXT_SECONDARY, fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "seed_spread")


def plot_threshold_effect(runs, out_dir):
    """Unknown-family recall at the default threshold (hollow) vs at the threshold
    set on VALIDATION benign rows for a fixed FPR (filled), per model and held-out
    family. Same model, no retraining: only the threshold moves.
    Needs the fixed_* columns written by evaluate.py (fixed_recall_unseen)."""
    if "fixed_recall_unseen" not in runs.columns or runs["fixed_recall_unseen"].isna().all():
        print("  skipped threshold_effect: no fixed_recall_unseen column in runs.csv")
        return
    # Only meaningful when most models were also evaluated at the fixed FPR
    # (the paper setup only has it for the tuned models, which use it by default)
    if runs.dropna(subset=["fixed_recall_unseen"])["model"].nunique() < 0.5 * runs["model"].nunique():
        print("  skipped threshold_effect: most models have no fixed_recall_unseen")
        return
    runs = runs.dropna(subset=["fixed_recall_unseen"])
    models = models_in(runs)
    means = runs.groupby(["holdout", "model"])[["recall_unseen", "fixed_recall_unseen"]].mean()
    target = runs["fixed_target_fpr"].iloc[0] if "fixed_target_fpr" in runs.columns else 0.01
    # Held-out families sorted by the largest gain any model gets from the threshold
    gain = (means["fixed_recall_unseen"] - means["recall_unseen"]).groupby("holdout").max()
    holdouts = list(gain.sort_values(ascending=False).index)

    row_gap, group_gap = 1.0, 1.2
    fig, ax = plt.subplots(figsize=(7.5, 0.15 * len(models) * len(holdouts) + 1.4))
    y, yticks = 0.0, []
    for holdout in holdouts:
        start = y
        for model in models:
            if (holdout, model) not in means.index:
                continue
            default, fixed = means.loc[(holdout, model)]
            color = MODEL_COLORS[model]
            ax.plot([default, fixed], [y, y], color=color, lw=1.5, alpha=0.6, zorder=2)
            ax.scatter(default, y, s=34, facecolor="white", edgecolor=color,
                       marker=MODEL_MARKERS[model], linewidth=1.4, zorder=3)
            ax.scatter(fixed, y, s=34, color=color, marker=MODEL_MARKERS[model],
                       edgecolor="white", linewidth=0.6, zorder=4, label=label(model, runs))
            if model == "rf" and fixed - default > 0.1:   # label the big jumps
                ax.annotate(f"{default:.1%} → {fixed:.1%}", (fixed, y), xytext=(6, -3),
                            textcoords="offset points", fontsize=7.5, color=TEXT)
            y += row_gap
        yticks.append(((start + y - row_gap) / 2, holdout))
        y += group_gap
    ax.set_yticks([p for p, _ in yticks], [f"{h} unknown" for _, h in yticks])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.set_xlim(-0.02, 1.08)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Recall on the unknown family (mean over seeds)")
    ax.set_title(f"Same models, only the threshold moves: default vs {target:.0%} FPR "
                 "set on validation", loc="left")
    # One legend entry per model (filled marker), plus the hollow/filled meaning
    handles, labels = {}, {}
    for h, l in zip(*ax.get_legend_handles_labels()):
        handles.setdefault(l, h)
    ax.legend(list(handles.values()), list(handles), loc="lower right", fontsize=7.5)
    fig.text(0.0, -0.06, f"Hollow: default threshold (0.5; DQL: Q(attack) > Q(benign)). "
             f"Filled: threshold flagging {target:.0%} of benign validation rows,\n"
             "applied to test (no retraining). MLP (tuned) already uses this threshold, so its markers coincide.", color=TEXT_SECONDARY, fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "threshold_effect")


def plot_port_ablation(with_port, no_port, out_dir, model="dql", seed=0):
    """Destination-port ablation: recall on the unknown family (left) and on the
    known attacks (right) with and without the Destination Port feature, per
    held-out family. with_port / no_port are runs tables of the same setup;
    the grey band is the range over every seed of `with_port`, to show seed noise."""
    with_port = with_port[with_port["model"] == model]
    no_port = no_port[(no_port["model"] == model) & (no_port["seed"] == seed)]
    one = with_port[with_port["seed"] == seed].set_index("holdout")
    no = no_port.set_index("holdout")
    holdouts = [h for h in one.index if h in no.index]
    # Sorted by how much unknown-family recall falls without the port
    holdouts.sort(key=lambda h: no.loc[h, "recall_unseen"] - one.loc[h, "recall_unseen"])
    band = with_port.groupby("holdout")[["recall_unseen", "recall_known"]].agg(["min", "max"])
    n_seeds = with_port["seed"].nunique()
    color = MODEL_COLORS.get(model, TEXT)

    panels = [("recall_unseen", "Recall on the unknown family"),
              ("recall_known", "Recall on known attacks")]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 0.5 * len(holdouts) + 1.4), sharey=True,
                             gridspec_kw={"width_ratios": [2, 1]})
    y = np.arange(len(holdouts))
    for ax, (metric, title) in zip(axes, panels):
        for i, h in enumerate(holdouts):
            lo, hi = band.loc[h, (metric, "min")], band.loc[h, (metric, "max")]
            ax.barh(i, max(hi - lo, 0.004), left=lo, height=0.45, color="#bbbbbb", alpha=0.45,
                    zorder=1, label=f"With port, range over {n_seeds} seeds" if i == 0 else None)
            a, b = one.loc[h, metric], no.loc[h, metric]
            ax.plot([a, b], [i, i], color=TEXT_SECONDARY, lw=1.2, zorder=2)
            ax.scatter(a, i, s=40, facecolor="white", edgecolor=TEXT_SECONDARY, linewidth=1.4,
                       zorder=3, label=f"With port (seed {seed})" if i == 0 else None)
            ax.scatter(b, i, s=40, color=color, edgecolor="white", linewidth=0.6, zorder=4,
                       label=f"Without port (seed {seed})" if i == 0 else None)
            if metric == "recall_unseen" and abs(a - b) > 0.02:
                ax.annotate(f"{a:.1%} → {b:.1%}", (max(a, b), i), xytext=(8, -3),
                            textcoords="offset points", fontsize=7.5, color=TEXT)
        ax.set_title(title, loc="left")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlim(-0.02, 0.85)
    axes[1].set_xlim(0.9, 1.0)
    axes[1].set_xticks([0.9, 0.95, 1.0])
    axes[0].set_yticks(y, [f"{h} unknown" for h in holdouts])
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=7.5)
    avg_with, avg_no = one.loc[holdouts, "recall_unseen"].mean(), no["recall_unseen"].mean()
    fig.suptitle(f"{label(model)} without Destination Port: unknown-family recall falls "
                 f"from {avg_with:.1%} to {avg_no:.1%} on average", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.text(0.0, -0.03, f"Extended setup, seed {seed}, one model only. Known-attack recall "
             "barely changes (note the zoomed axis, 90-100%).",
             color=TEXT_SECONDARY, fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "port_ablation")


def report_table(runs, setup):
    """mean +- std per held-out family and model, for the report."""
    metrics = ["accuracy", "precision", "recall", "f1", "recall_known", "recall_unseen",
               "false_positive_rate", "roc_auc_unseen", "recall_unseen_at_1pct_fpr",
               "train_time_s"]
    metrics = [m for m in metrics if m in runs.columns]
    rows = []
    for (holdout, model), group in runs.groupby(["holdout", "model"]):
        row = {"holdout": holdout, "model": MODEL_LABELS.get(model, model),
               "seeds": group["seed"].nunique()}
        for m in metrics:
            values = group[m].dropna()
            if values.empty:
                row[m] = ""
            elif len(values) == 1:
                row[m] = f"{values.mean():.4f}"
            else:
                row[m] = f"{values.mean():.4f} ± {values.std():.4f}"
        rows.append(row)
    out = ROOT / "results" / setup / "report_table.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  saved {out.relative_to(ROOT)}")


# ---------- Figures from the other result files ----------
def plot_dataset(counts, out_dir):
    per_family = counts.groupby("family")["rows_clean"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 3))
    bars = ax.barh(per_family.index, per_family.values, color=MODEL_COLORS["dql"], height=0.6)
    for bar, value in zip(bars, per_family.values):
        ax.annotate(f"{value:,.0f}", (value, bar.get_y() + bar.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5,
                    color=TEXT)
    ax.set_xscale("log")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.set_xlabel("Rows after cleaning (log scale)")
    ax.set_title("CIC-IDS2017 rows per family", loc="left")
    save(fig, out_dir, "dataset")


def load_chosen(setup):
    """mlp_tuned.json (new format only), or {}."""
    config_file = ROOT / "results" / setup / "mlp_tuned.json"
    chosen = json.loads(config_file.read_text()) if config_file.exists() else {}
    return {k: v for k, v in chosen.items() if "settings" in v}


def plot_tuning_grid(tuning, out_dir, setup):
    """Heatmap of the grid search: learning rate x epochs, cell = inner AUC
    (mean over inner folds and seeds). The chosen cell is outlined; the
    paper's setting (lr 0.001, 10 epochs) is marked with a *."""
    if not {"learning_rate", "epochs", "fold"} <= set(tuning.columns) or "stage" in tuning:
        print("  skipped: tuning.csv is in an old format - rerun tune.py")
        return
    chosen = load_chosen(setup)
    holdouts = sorted(tuning["holdout"].unique())
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#f4f8fd"] + BLUES)

    fig, axes = plt.subplots(1, len(holdouts), figsize=(4.0 * len(holdouts), 3.0),
                             squeeze=False)
    for ax, holdout in zip(axes[0], holdouts):
        table = (tuning[tuning["holdout"] == holdout]
                 .groupby(["learning_rate", "epochs"])["inner_auc_unseen"].mean().unstack())
        values = table.values
        ax.imshow(values, cmap=cmap, vmin=np.nanmin(values), vmax=np.nanmax(values),
                  aspect="auto")
        middle = (np.nanmin(values) + np.nanmax(values)) / 2
        for i, lr in enumerate(table.index):
            for j, ep in enumerate(table.columns):
                star = "*" if (np.isclose(lr, 1e-3) and ep == 10) else ""
                ax.text(j, i, f"{values[i, j]:.3f}{star}", ha="center", va="center",
                        fontsize=7.5, color="white" if values[i, j] > middle else TEXT)
        if holdout in chosen:
            settings = chosen[holdout]["settings"]
            i = int(np.argmin(np.abs(np.log(table.index.to_numpy()) -
                                     np.log(settings["learning_rate"]))))
            j = list(table.columns).index(settings["epochs"])
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor=TEXT, linewidth=2))
        ax.set_xticks(range(len(table.columns)), table.columns)
        ax.set_yticks(range(len(table.index)), [f"{lr:g}" for lr in table.index])
        ax.set_xlabel("Epochs")
        ax.tick_params(length=0)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{holdout} unknown (inner folds)", loc="left")
    axes[0][0].set_ylabel("Learning rate")
    fig.text(0.0, -0.06, "Inner AUC (pretend zero-day vs benign), mean over inner folds and "
             "seeds. Box = chosen setting; * = paper setting.",
             color=TEXT_SECONDARY, fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "tuning_grid")


def plot_tuning_inner_vs_test(runs, out_dir, setup):
    """Does the practice-exam score predict the real one? Inner recall of the
    chosen setting (per pretend zero-day) next to mlp_tuned's real unseen recall."""
    chosen = load_chosen(setup)
    tuned = runs[runs["model"] == "mlp_tuned"]
    holdouts = [h for h in sorted(chosen) if h in set(tuned["holdout"])]
    if not holdouts:
        print("  skipped: tuning_inner_vs_test needs the new mlp_tuned.json and mlp_tuned runs")
        return

    fig, axes = plt.subplots(1, len(holdouts), figsize=(3.6 * len(holdouts), 3.2),
                             sharey=True, squeeze=False)
    for ax, holdout in zip(axes[0], holdouts):
        per_fold = chosen[holdout]["inner_per_fold"]
        names = [f"pretend {f}" for f in per_fold] + [f"real {holdout}"]
        values = [v["inner_recall_unseen"] for v in per_fold.values()]
        values.append(tuned[tuned["holdout"] == holdout]["recall_unseen"].mean())
        colors = [BLUES[1]] * len(per_fold) + [MODEL_COLORS["mlp_tuned"]]
        bars = ax.bar(names, values, color=colors)
        ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2)
        ax.set_ylim(0, 1.08)
        ax.tick_params(axis="x", labelsize=7.5, rotation=20)
        ax.set_title(f"{holdout} unknown", loc="left")
    axes[0][0].set_ylabel("Recall at fixed false-alarm rate")
    fig.text(0.0, -0.08, "Blue: chosen setting on the inner folds (practice exams). "
             "Yellow: the same setting on the real unknown family (test, mean over seeds).",
             color=TEXT_SECONDARY, fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "tuning_inner_vs_test")


def plot_roc(roc, out_dir):
    """Mean ROC curve over seeds, per model; log FPR axis (low FPR is what matters)."""
    holdouts, models = sorted(roc["holdout"].unique()), models_in(roc)
    curves = [("all", "All attacks vs benign"), ("unseen", "Unknown family vs benign")]
    fig, axes = plt.subplots(len(curves), len(holdouts),
                             figsize=(4.2 * len(holdouts), 3.1 * len(curves)),
                             sharex=True, sharey=True, squeeze=False)
    mean = roc.groupby(["holdout", "model", "curve", "fpr"])["tpr"].mean().reset_index()
    for row, (curve, name) in enumerate(curves):
        for col, holdout in enumerate(holdouts):
            ax = axes[row][col]
            for model in models:
                part = mean[(mean["holdout"] == holdout) & (mean["model"] == model)
                            & (mean["curve"] == curve) & (mean["fpr"] > 0)]
                if len(part):
                    ax.step(part["fpr"], part["tpr"], where="post", lw=2,
                            color=MODEL_COLORS[model], label=label(model, roc))
            ax.axvline(0.01, color=TEXT_SECONDARY, lw=0.8, ls="--")
            ax.set_xscale("log")
            ax.set_xlim(1e-4, 1)
            ax.set_ylim(0, 1.02)
            ax.grid(True, axis="both")
            if row == 0:
                ax.set_title(f"{holdout} unknown", loc="left")
            if col == 0:
                ax.set_ylabel(f"{name}\nTrue positive rate")
            if row == len(curves) - 1:
                ax.set_xlabel("False positive rate (log scale)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05),
               ncol=len(labels))
    fig.text(0.0, -0.08, "Mean over seeds. Dashed line: 1% false positive rate. "
             "RF curves are coarse because RF scores are vote shares.",
             color=TEXT_SECONDARY, fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "roc")


def plot_training_curves(history, out_dir):
    """Mean over seeds, per epoch. MLPs and DQL optimise different things, so they
    get separate panels (never two scales on one axis)."""
    holdouts = sorted(history["holdout"].unique())
    panels = [("mlp", "train_loss", "Training loss (cross-entropy)"),
              ("mlp", "val_loss", "Validation loss (cross-entropy)"),
              ("dql", "avg_reward", "DQL average reward per row"),
              ("dql", "loss", "DQL loss (MSE on Q-values)")]
    panels = [(kind, col, title) for kind, col, title in panels if col in history.columns
              and history[col].notna().any()]
    if not panels:
        print("  skipped training_curves: no curves in history file")
        return
    fig, axes = plt.subplots(len(holdouts), len(panels),
                             figsize=(3.3 * len(panels), 2.6 * len(holdouts)), squeeze=False)
    for row, holdout in enumerate(holdouts):
        for col, (kind, column, title) in enumerate(panels):
            ax = axes[row][col]
            part = history[(history["holdout"] == holdout) & history[column].notna()]
            for model in models_in(part):
                if (kind == "dql") != model.startswith("dql"):
                    continue
                curve = part[part["model"] == model].groupby("epoch")[column].mean()
                ax.plot(curve.index, curve.values, lw=2, marker=MODEL_MARKERS[model],
                        markersize=4, color=MODEL_COLORS[model], label=label(model, history))
            ax.grid(True, axis="both")
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            if row == 0:
                ax.set_title(title, loc="left", fontsize=9)
            if row == len(holdouts) - 1:
                ax.set_xlabel("Epoch")
            if col == 0:
                ax.set_ylabel(f"{holdout} unknown")
    handles, labels = {}, {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(list(handles.values()), list(handles), loc="lower center",
               bbox_to_anchor=(0.5, -0.06), ncol=len(handles))
    fig.text(0.0, -0.09, "Mean over seeds. MLP (tuned) uses the learning rate and "
             "number of epochs chosen by tune.py.",
             color=TEXT_SECONDARY, fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "training_curves")


def plot_family_recall(family, out_dir):
    """Heatmap: rows = models, columns = test families, cell = share flagged as attack."""
    holdouts = sorted(family["holdout"].unique())
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#f4f8fd"] + BLUES)
    fig, axes = plt.subplots(1, len(holdouts), figsize=(4.6 * len(holdouts), 3.0),
                             squeeze=False)
    for ax, holdout in zip(axes[0], holdouts):
        part = family[family["holdout"] == holdout]
        models = models_in(part)
        unseen = part.loc[part["unseen"].astype(str) == "True", "family"].iloc[0]
        known = sorted(f for f in part["family"].unique() if f not in ("Benign", unseen))
        columns = known + [unseen, "Benign"]
        table = (part.groupby(["model", "family"])["flagged_rate"].mean()
                     .unstack().reindex(index=models, columns=columns))
        ax.imshow(table.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(len(models)):
            for j in range(len(columns)):
                value = table.values[i, j]
                if np.isnan(value):
                    continue
                text = f"{value:.3f}" if value < 0.1 else f"{value:.2f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=7.5,
                        color="white" if value > 0.6 else TEXT)
        names = [f"{c}\n(known)" for c in known] + [f"{unseen}\n(UNKNOWN)", "Benign\n(= FPR)"]
        ax.set_xticks(range(len(columns)), names, fontsize=7.5)
        ax.set_yticks(range(len(models)), [label(m, part) for m in models])
        ax.tick_params(length=0)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        # White gaps between cells
        ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(models)), minor=True)
        ax.grid(True, which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        ax.set_title(f"{holdout} unknown", loc="left")
    fig.text(0.0, -0.04, "Share of each test family flagged as attack (mean over seeds): "
             "recall for attack families, false positive rate for Benign.",
             color=TEXT_SECONDARY, fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "family_recall")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", choices=["paper", "extended"], default="paper")
    args = parser.parse_args()

    out_dir = ROOT / f"report/figures/{args.setup}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing figures to {out_dir.relative_to(ROOT)}")

    results_dir = ROOT / "results" / args.setup
    runs = read(results_dir / "runs.csv")
    tuning_time = read(results_dir / "tuning_time.csv")
    if runs is not None:
        plot_main_metrics(runs, out_dir)
        plot_known_vs_unseen(runs, out_dir)
        plot_cost_vs_f1(runs, out_dir, tuning_time)
        plot_seed_spread(runs, out_dir)
        plot_threshold_effect(runs, out_dir)
        report_table(runs, args.setup)

    counts = read(ROOT / "results/dataset/dataset_counts.csv")
    if counts is not None:
        plot_dataset(counts, out_dir)

    history = read(results_dir / "history.csv")
    if history is not None:
        plot_training_curves(history, out_dir)

    family = read(results_dir / "family_recall.csv")
    if family is not None:
        plot_family_recall(family, out_dir)

    roc = read(results_dir / "roc.csv")
    if roc is not None:
        plot_roc(roc, out_dir)

    tuning = read(results_dir / "tuning.csv")
    if tuning is not None:
        plot_tuning_grid(tuning, out_dir, args.setup)
    if runs is not None:
        plot_tuning_inner_vs_test(runs, out_dir, args.setup)


if __name__ == "__main__":
    main()
