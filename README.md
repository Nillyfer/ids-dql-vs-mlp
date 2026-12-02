# Is Deep Reinforcement Learning Necessary for Detecting Unknown Network Attacks?

CS 9833A - Machine Learning in Cybersecurity, Western University (Fall 2026)

Authors: Nilufer Karaman, Mona Sabeti

## Overview

Kara et al. (IEEE Access, 2025) found that Deep Q-Learning (DQL) detects unseen attacks better than Decision Trees and Random Forests. DQL uses a neural network, so it is unclear whether the gain comes from reinforcement learning or from the network itself.

This project compares five models on CIC-IDS2017:

- **Random Forest (RF):** a traditional supervised baseline (100 trees, Gini, full depth, as in the paper)
- **DQL:** a reinforcement learning agent following Kara et al. (rewards +1 correct, −1 false alarm, −2 missed attack; replay buffer, target network, ε-greedy)
- **MLP:** a supervised neural network with the same architecture and training settings as the DQL network (128-64-32 ReLU, Adam lr 0.001, batch 64, 10 epochs), trained with cross-entropy
- **Cost-sensitive MLP:** the same MLP with class weights benign 2, attack 3 in the loss. The weights come from the DQL rewards (reward lost by a wrong answer), so a missed attack costs 1.5× a false alarm
- **Tuned MLP:** the same network, with learning rate and number of epochs chosen by a grid search on leave-one-family-out folds of the known families, and its threshold set for a 1% false-alarm rate on validation data

To simulate zero-day attacks, one whole attack family is removed from training and validation and used only for testing. This is repeated for several held-out families and 5 random seeds, in two setups. Both setups scale the features with StandardScaler.

| Setup | Families used | Held-out families |
| --- | --- | --- |
| `paper` | Benign, DoS, DDoS, PortScan (as in Kara et al.) | PortScan, DDoS |
| `extended` | All families | DoS, DDoS, PortScan, BruteForce, WebAttack, Bot |

The `Rare` family (Infiltration + Heartbleed, 47 rows) is kept in the extended setup but never held out.

## Repository structure

```
ids-dql-vs-mlp/
├── README.md
├── requirements.txt       # pinned package versions
├── config.yaml            # optional overrides for the `splits:` settings (see Configuration)
├── data/
│   ├── raw/               # original CIC-IDS2017 CSVs (NOT in Git, see Data)
│   └── processed/         # clean.parquet + saved split indices (NOT in Git)
├── src/
│   ├── preprocess.py      # clean, deduplicate, drop columns, map labels to families
│   ├── splits.py          # hold-one-family-out splits, scaling, inner folds for tuning
│   ├── models/
│   │   ├── nets.py        # shared 128-64-32 network, seeding, subsampling
│   │   ├── rf.py          # Random Forest
│   │   ├── mlp.py         # plain, cost-sensitive and tuned MLP
│   │   └── dql.py         # Deep Q-Learning agent
│   ├── tune.py            # grid search for the tuned MLP (inner folds only)
│   ├── train.py           # trains one model on one split
│   ├── evaluate.py        # metrics, fixed-FPR thresholds, ROC points, per-family recall
│   ├── run_all.py         # every model × held-out family × seed
│   └── plots.py           # report figures and summary table
├── results/
│   ├── dataset/           # dataset counts and cleaning log
│   ├── paper/             # paper setup: runs, summary, tuning, ROC, training curves
│   └── extended/          # extended setup: same files
└── report/
    └── figures/           # figures written by plots.py, one folder per setup
```

## Setup

Tested with **Python 3.13** on macOS. The pinned versions in `requirements.txt` (NumPy 2.5, pandas 3.1, PyTorch 2.15) need a recent Python, so use 3.11 or newer.

```bash
git clone https://github.com/Nillyfer/ids-dql-vs-mlp.git
cd ids-dql-vs-mlp
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

The dataset is not stored in this repository because the files are too large for GitHub.

1. **Raw data:** download `MachineLearningCSV.zip` from the [CIC-IDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html) and place the 8 CSV files in `data/raw/`.
2. **Google Drive copy** (raw data, processed data, results): https://drive.google.com/drive/folders/1j2WK_qFh6PAGAxD0T1plzELeCuawvYTt?usp=sharing

We use the **original** CIC-IDS2017 release (the `MachineLearningCSV` files from UNB), not the corrected version by Engelen et al. (2021). The known problems of the original release that our cleaning addresses are duplicate rows, rows with identical features but different labels, NaN/infinite values, and the duplicated `Fwd Header Length.1` column. Labelling errors in the original flows are not corrected.

## How to run

Run all commands from the project root with the virtual environment active. Steps 2–5 are run once per setup (`--setup paper` is the default; add `--setup extended` for the extension).

```bash
python src/preprocess.py                  # 1. clean data -> data/processed/clean.parquet
python src/splits.py --setup extended     # 2. build and save the split indices
python src/tune.py --setup extended       # 3. grid search for the tuned MLP -> results/<setup>/mlp_tuned.json
python src/run_all.py --setup extended    # 4. train and evaluate every model × family × seed
python src/plots.py --setup extended      # 5. figures -> report/figures/<setup>/, table -> results/<setup>/report_table.csv
```

`tune.py` must run before `run_all.py` if `mlp_tuned` is included. `run_all.py` saves after every run and replaces earlier rows for the same (model, family, seed), so it can be stopped and restarted.

**Approximate run times** (CPU, on our machine, from `train_time_s` and `tuning_time.csv`):

| Step | `paper` | `extended` |
| --- | --- | --- |
| `preprocess.py` | a few minutes (shared by both setups) | |
| `tune.py` | ~13 min per held-out family (~26 min) | ~33 min per held-out family (~3.4 h) |
| `run_all.py`, per run | RF ~1 min, MLP ~3 min, tuned MLP ~1–2 min, DQL ~1.5 min | RF ~1 min, MLP ~3 min, tuned MLP ~1 min, DQL ~4 min |
| `run_all.py`, all runs | ~1.5–2 h | ~6 h |

To run a smaller experiment, choose models and seeds (every held-out family of the setup is always run):

```bash
python src/run_all.py --models mlp --seeds 0                       # one model, one seed
python src/run_all.py --setup extended --models rf mlp_cost --seeds 0 1
python src/tune.py --setup extended --families PortScan            # tune for one family only
```

Model names: `rf`, `dql`, `mlp`, `mlp_cost`, `mlp_tuned`.

## Configuration

The experiment settings live in `src/splits.py` (`DEFAULTS` and `SETUPS`): seeds, split sizes (64/16/20% train/val/test of the known rows), and held-out families. Any of them can be overridden in the `splits:` section of `config.yaml` (empty by default), for example:

```yaml
splits:
  seeds: [0, 1, 2]
```

An override in `config.yaml` applies to **both** setups. Model hyperparameters are set in `src/models/`, the tuning grid in `src/tune.py`, and the 1% false-alarm budget (`TARGET_FPR`) in `src/evaluate.py`.

## Evaluation

Every model gives each test row an attack score. Results are reported in three ways:

- **Default threshold:** each model's own decision rule (MLP and RF: P(attack) > 0.5; DQL: Q(attack) > Q(benign); tuned MLP: its 1% FPR threshold). Gives accuracy, precision, recall, F1, FPR, and recall on the held-out family.
- **Fixed 1% false-alarm rate (`fixed_*` columns):** the threshold is set on the *validation* benign rows so that 1% of them are flagged, then applied to the test set. This compares all models at the same false-alarm budget, as an operator could do in practice.
- **Threshold-free:** ROC AUC on all attacks and on the held-out family only, and `recall_unseen_at_1pct_fpr` (best recall on the held-out family at 1% FPR, threshold picked on the test set, so an upper bound).

## Reproducibility

- Random seeds: **0, 1, 2, 3, 4** (set in `src/splits.py`)
- The same split indices are used by every model and saved in `data/processed/splits/<setup>/`
- Features are scaled with StandardScaler, fit on training data only
- The held-out family never appears in training, validation or tuning. Only the tuned MLP is tuned; it uses inner leave-one-family-out folds built from the known families (3 seeds, 20% subsample of the training rows). All other models use the paper's fixed settings
- All thresholds are set on validation data, except `recall_unseen_at_1pct_fpr`, which is reported as an upper bound

## Preprocessing summary

Starting from 2,830,743 rows and 79 columns in the 8 CSV files:

| Step | Effect |
| --- | --- |
| Duplicate column `Fwd Header Length.1` | 1 column dropped |
| NaN / infinite values | 5,734 values in 2,867 rows replaced with the column mean (no rows removed) |
| Exact duplicate rows | 308,381 rows removed |
| Identical features with conflicting labels | 1,396 rows removed |
| Constant columns | 8 columns dropped |
| **Final dataset** | **2,520,966 rows, 69 features** (2,095,786 benign, 425,180 attack) |

Rows per family after cleaning: Benign 2,095,786 · DoS 193,617 · DDoS 128,013 · PortScan 90,255 · BruteForce 9,152 · WebAttack 2,143 · Bot 1,953 · Rare 47.

(The numbers come from `results/dataset/cleaning_log.txt`.)

## Results

Each setup's folder in `results/` contains:

| File | Contents |
| --- | --- |
| `runs.csv` | one row per model, held-out family and seed, with every metric and the training time |
| `summary.csv` | mean and standard deviation across seeds |
| `report_table.csv` | mean ± std per model, formatted for the report (from `plots.py`) |
| `family_recall.csv` | share of each test family flagged as attack, per run |
| `roc.csv` | ROC curve points (all attacks, and held-out family only) |
| `history.csv` | per-epoch training curves of the MLPs and DQL |
| `tuning.csv`, `tuning_time.csv`, `mlp_tuned.json` | grid search scores, tuning time, and the chosen settings per held-out family |
| `split_summary.csv` | rows per family in each split |

The tuning time in `tuning_time.csv` is part of the cost of the tuned MLP and should be read next to its `train_time_s`.

## References

1. A. Okutan Kara, M. Kara, and A. Boyaci, "A Comparative Analysis of Machine Learning and Deep Reinforcement Learning Approaches for Adaptive Intrusion Detection," *IEEE Access*, vol. 13, 2025.
2. I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," *ICISSP*, 2018 (CIC-IDS2017).
3. G. Engelen, V. Rimmer, and W. Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study," *IEEE SPW*, 2021.
