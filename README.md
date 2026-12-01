# Is Deep Reinforcement Learning Necessary for Detecting Unknown Network Attacks?

CS 9833A – Machine Learning in Cybersecurity, Western University (Fall 2026)
Authors: TODO Name 1, TODO Name 2

## Overview

Kara et al. (IEEE Access, 2025) found that Deep Q-Learning (DQL) detects unseen attacks better than Decision Trees and Random Forests. DQL uses a neural network, so it is unclear whether the gain comes from reinforcement learning or from the network itself.

This project compares, on CIC-IDS2017:

- **Random Forest (RF):** a traditional supervised baseline
- **DQL:** a reinforcement learning agent following Kara et al.
- **MLP:** a supervised neural network with the same architecture as the DQL network
- **Cost-sensitive MLP:** an MLP whose loss penalizes missed attacks more heavily
- **Tuned MLP:** the same MLP, with learning rate and number of epochs chosen by a grid search on leave-one-family-out folds of the known families, and its threshold set for a 1% false-alarm rate on validation data

To simulate zero-day attacks, one whole attack family is removed from training and validation and used only for testing. This is repeated for several families and 5 random seeds.

## Repository structure

```
ids-dql-vs-mlp/
├── README.md
├── requirements.txt       # pinned package versions
├── config.yaml            # seeds, held-out families, hyperparameters, costs
├── data/
│   ├── raw/               # original CIC-IDS2017 CSVs (NOT in Git, see Data)
│   └── processed/         # cleaned parquet + split indices (NOT in Git)
├── src/
│   ├── preprocess.py      # clean, deduplicate, drop columns, map families
│   ├── splits.py          # hold-one-family-out splits, scaling
│   ├── models/            # rf.py, mlp.py, dql.py
│   ├── train.py           # one run = (model, family, seed)
│   ├── evaluate.py        # metrics and timing
│   └── run_all.py         # all models × families × seeds
├── results/
│   ├── dataset/           # shared dataset counts and cleaning log
│   ├── paper/             # paper setup runs, summaries, and tuning outputs
│   └── extended/          # extended setup results
├── notebooks/             # 01_eda.ipynb, 02_figures.ipynb
└── report/                # LaTeX source (IEEE two-column)
```

## Setup

Tested with **Python 3.9** on macOS. Python 3.9–3.12 should work.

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
2. **Google Drive copy** (raw data, processed data, results): TODO add link

TODO: state whether the original or the corrected (Engelen et al., 2021) version was used.

## How to run

Run all commands from the project root with the virtual environment active.

```bash
python src/preprocess.py     # 1. clean data -> data/processed/clean.parquet
python src/run_all.py        # 2. train and evaluate every model × family × seed
```

TODO: add the notebook step for figures and the expected run time for each step.

To run a single experiment:

```bash
python src/train.py --model mlp --family DoS --seed 0   # TODO confirm arguments
```

## Reproducibility

- Random seeds: **0, 1, 2, 3, 4** (set in `config.yaml`)
- The same split indices are used by every model and saved in `data/processed/`
- The scaler is fit on training data only
- Hyperparameters are tuned on validation data from known attack families only, never on the held-out family

## Preprocessing summary

| Step | Rows removed |
| --- | --- |
| NaN / infinite values | TODO |
| Exact duplicate rows | TODO |
| Identical features with conflicting labels | TODO |
| **Final dataset** | TODO rows, TODO features |

(The numbers come from `results/dataset/cleaning_log.txt`.)

## Results

See `results/paper/summary.csv` and `results/extended/summary.csv` for mean and standard deviation across seeds. Each setup's `runs.csv` contains one row per model, held-out family, and seed.

## References

1. A. Okutan Kara, M. Kara, and A. Boyaci, "A Comparative Analysis of Machine Learning and Deep Reinforcement Learning Approaches for Adaptive Intrusion Detection," *IEEE Access*, vol. 13, 2025.
2. I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," *ICISSP*, 2018 (CIC-IDS2017).
3. G. Engelen, V. Rimmer, and W. Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study," *IEEE SPW*, 2021.
