"""
splits.py - Hold-one-family-out train/val/test splits for CIC-IDS2017.

Build and save every split once (can be run from any folder):
    python src/splits.py                    # setup "paper" (default)
    python src/splits.py --setup extended   # setup "extended"
    python src/splits.py --rebuild          # rebuild all (only if clean.parquet changed)

Two setups:
    paper    - matches Kara et al.: only Benign, DoS, DDoS, PortScan;
               PortScan and DDoS held out; plain StandardScaler
    extended - every family; 6 families held out; signed log + StandardScaler

Use from other code (train.py, notebooks, ...):
    from splits import load_split, inner_folds
    s = load_split("PortScan", seed=0)                      # paper setup
    s = load_split("Bot", seed=0, setup="extended")         # extended setup
    model.fit(s.X_train, s.y_train)
    scores = model.score(s.X_test)
    unseen = s.unseen_mask()          # True for test rows of the held-out family

Protocol for held-out family F and seed s
  1. Every row of F goes to TEST only. No model sees F during training or
     validation, which simulates a zero-day attack.
  2. All other rows (Benign + the known attack families) are split, stratified
     by family, into train / val / test (64 / 16 / 20 % by default).
  3. The scaler is fit on TRAIN only, then applied to val and test.
  4. Split indices are saved in data/processed/splits/ and reused, so every
     model and both teammates get identical splits. The seed only changes how
     the known rows are divided; F is always entirely in test.

Needs: data/processed/clean.parquet (from preprocess.py).
Optional: data/processed/features.json, config.yaml (a `splits:` section).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer, StandardScaler

# Paths are relative to the project root, so this works from notebooks/ too.
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data/processed/clean.parquet"
FEATURES_FILE = ROOT / "data/processed/features.json"
SPLIT_DIR = ROOT / "data/processed/splits"
SUMMARY_FILE = ROOT / "results/split_summary.csv"
CONFIG_FILE = ROOT / "config.yaml"

DEFAULTS = {
    "setup": "paper",            # "paper" or "extended" (see SETUPS)
    "seeds": [0, 1, 2, 3, 4],
    "test_size": 0.20,           # share of known rows that go to test
    "val_size": 0.20,            # share of the remaining known rows that go to val
    "drop_port": False,          # True = remove "Destination Port" from the features
    "never_holdout": ["Benign", "Rare"],   # never used as the unknown family
}

# Settings that differ between the two setups
SETUPS = {
    # Setup 1: same as the paper (4 classes, PortScan / DDoS unknown, StandardScaler)
    "paper": {
        "keep_families": ["Benign", "DoS", "DDoS", "PortScan"],
        "holdout_families": ["PortScan", "DDoS"],
        "scaler": "standard",
    },
    # Setup 2: our extension (every family)
    "extended": {
        "keep_families": None,   # None = keep every family
        "holdout_families": ["DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot"],
        "scaler": "log_standard",    # "standard" | "log_standard" | "quantile"
    },
}
META_COLS = ["Label", "Family", "y"]
PORT_COL = "Destination Port"


def load_config(setup: str | None = None) -> dict:
    """Defaults + the chosen setup, overridden by the `splits:` section of config.yaml."""
    cfg = dict(DEFAULTS)
    user = {}
    if CONFIG_FILE.exists():
        import yaml  # pip install pyyaml
        user = (yaml.safe_load(CONFIG_FILE.read_text()) or {}).get("splits") or {}
    setup = setup or user.get("setup") or cfg["setup"]
    if setup not in SETUPS:
        raise ValueError(f"Unknown setup {setup!r}; choose from {list(SETUPS)}")
    cfg.update(SETUPS[setup])
    cfg.update(user)
    cfg["setup"] = setup
    return cfg


# ---------------------------------------------------------------- loading
@lru_cache(maxsize=1)
def _load():
    """Load the cleaned data once per process -> (X_all float32, meta, feature names)."""
    if not DATA_FILE.exists():
        raise SystemExit(f"{DATA_FILE} not found - run src/preprocess.py first")
    meta = pd.read_parquet(DATA_FILE, columns=META_COLS)
    if FEATURES_FILE.exists():
        feats = json.loads(FEATURES_FILE.read_text())
    else:
        import pyarrow.parquet as pq
        feats = [c for c in pq.read_schema(DATA_FILE).names if c not in META_COLS]
    X = pd.read_parquet(DATA_FILE, columns=feats).to_numpy(dtype=np.float32)
    return X, meta, feats


def _feature_columns(feats: list[str], drop_port: bool):
    keep = [i for i, f in enumerate(feats) if not (drop_port and f == PORT_COL)]
    return np.array(keep), [feats[i] for i in keep]


def _split(idx: np.ndarray, size: float, strata: np.ndarray, seed: int):
    """Stratified split; falls back to unstratified if a class has < 2 rows."""
    try:
        return train_test_split(idx, test_size=size, stratify=strata, random_state=seed)
    except ValueError:
        return train_test_split(idx, test_size=size, random_state=seed)


# ---------------------------------------------------------------- indices
def _kept_mask(fam: np.ndarray, cfg: dict) -> np.ndarray:
    """True for rows of the families used in this setup."""
    if cfg["keep_families"] is None:
        return np.ones(len(fam), dtype=bool)
    return np.isin(fam, cfg["keep_families"])


def _make_indices(fam: np.ndarray, holdout: str, seed: int, cfg: dict):
    kept = _kept_mask(fam, cfg)       # rows outside the setup's families are not used
    unseen = np.flatnonzero(kept & (fam == holdout))
    known = np.flatnonzero(kept & (fam != holdout))
    known_rest, known_test = _split(known, cfg["test_size"], fam[known], seed)
    train, val = _split(known_rest, cfg["val_size"], fam[known_rest], seed)
    test = np.concatenate([known_test, unseen])
    # train/val keep the shuffled order (important for DQL, which reads rows in order)
    return train, val, test


def _check(fam, holdout, train, val, test, n_rows=None):
    assert not np.any(fam[train] == holdout), "held-out family leaked into train"
    assert not np.any(fam[val] == holdout), "held-out family leaked into val"
    all_idx = np.concatenate([train, val, test])
    assert len(np.unique(all_idx)) == len(all_idx), "a row appears in two splits"
    if n_rows is not None:
        assert len(all_idx) == n_rows, "some rows are missing from the splits"


def get_indices(holdout: str, seed: int, rebuild: bool = False, setup: str | None = None):
    """Row indices (into clean.parquet) for train, val, test. Saved on first use."""
    cfg = load_config(setup)
    _, meta, _ = _load()
    fam = meta["Family"].to_numpy()
    kept = _kept_mask(fam, cfg)
    allowed = sorted(set(np.unique(fam[kept])) - set(cfg["never_holdout"]))
    if holdout not in allowed:
        raise ValueError(f"Cannot hold out {holdout!r} in setup {cfg['setup']!r}; "
                         f"choose from {allowed}")

    # Each setup has its own folder: data/processed/splits/paper/, .../extended/
    path = SPLIT_DIR / cfg["setup"] / f"{holdout}_seed{seed}.npz"
    if path.exists() and not rebuild:
        z = np.load(path)
        same = (int(z["n_rows"]) == len(fam)
                and float(z["test_size"]) == cfg["test_size"]
                and float(z["val_size"]) == cfg["val_size"])
        if not same:
            raise SystemExit(f"{path.name} was built with different data or sizes; "
                             "run `python src/splits.py --rebuild`")
        train, val, test = z["train"], z["val"], z["test"]
    else:
        train, val, test = _make_indices(fam, holdout, seed, cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        # n_rows = rows in clean.parquet (to detect stale files)
        # n_used = rows this setup uses (train + val + test)
        np.savez_compressed(path, train=train, val=val, test=test, n_rows=len(fam),
                            n_used=len(train) + len(val) + len(test),
                            test_size=cfg["test_size"], val_size=cfg["val_size"])
    _check(fam, holdout, train, val, test, n_rows=int(kept.sum()))
    return train, val, test


# ---------------------------------------------------------------- scaling
def _signed_log(x):
    """log1p that keeps the sign, for the heavily skewed byte/packet/time features."""
    return np.sign(x) * np.log1p(np.abs(x))


def make_scaler(kind: str):
    if kind == "standard":
        return StandardScaler()
    if kind == "log_standard":
        return Pipeline([("log", FunctionTransformer(_signed_log)),
                         ("std", StandardScaler())])
    if kind == "quantile":
        return QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                                   subsample=200_000, random_state=0)
    raise ValueError(f"Unknown scaler {kind!r}")


# ---------------------------------------------------------------- result object
@dataclass
class Split:
    holdout: str              # family that is unknown to the models
    seed: int
    feature_names: list
    X_train: np.ndarray
    y_train: np.ndarray       # 0 = benign, 1 = attack
    fam_train: np.ndarray     # family name per row (for per-family analysis)
    X_val: np.ndarray
    y_val: np.ndarray
    fam_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    fam_test: np.ndarray
    idx_train: np.ndarray     # row numbers in clean.parquet
    idx_val: np.ndarray
    idx_test: np.ndarray
    scaler: object            # fitted on X_train only

    def unseen_mask(self) -> np.ndarray:
        """True for test rows from the held-out (zero-day) family."""
        return self.fam_test == self.holdout

    def counts(self) -> pd.DataFrame:
        """Rows per family in each split."""
        return pd.DataFrame({
            "train": pd.Series(self.fam_train).value_counts(),
            "val": pd.Series(self.fam_val).value_counts(),
            "test": pd.Series(self.fam_test).value_counts(),
        }).fillna(0).astype(int)


def _assemble(holdout, seed, train, val, test, scaler_kind, drop_port) -> Split:
    X_all, meta, feats = _load()
    cols, names = _feature_columns(feats, drop_port)
    y = meta["y"].to_numpy().astype(np.int64)
    fam = meta["Family"].to_numpy()

    def take(idx):
        return X_all[np.ix_(idx, cols)] if len(cols) < X_all.shape[1] else X_all[idx]

    scaler = make_scaler(scaler_kind)
    X_tr = scaler.fit_transform(take(train)).astype(np.float32)   # fit on train ONLY
    X_va = scaler.transform(take(val)).astype(np.float32)
    X_te = scaler.transform(take(test)).astype(np.float32)
    return Split(holdout, seed, names,
                 X_tr, y[train], fam[train],
                 X_va, y[val], fam[val],
                 X_te, y[test], fam[test],
                 train, val, test, scaler)


# ---------------------------------------------------------------- public API
def load_split(holdout: str, seed: int, scaler: str | None = None,
               drop_port: bool | None = None, setup: str | None = None) -> Split:
    """Scaled train/val/test for one held-out family and seed."""
    cfg = load_config(setup)
    train, val, test = get_indices(holdout, seed, setup=cfg["setup"])
    return _assemble(holdout, seed, train, val, test,
                     scaler or cfg["scaler"],
                     cfg["drop_port"] if drop_port is None else drop_port)


def inner_folds(holdout: str, seed: int, families: list[str] | None = None,
                scaler: str | None = None, drop_port: bool | None = None,
                setup: str | None = None):
    """Leave-one-family-out folds INSIDE the known families, for choosing costs.

    For each known attack family G (treated as a pseudo-unknown attack):
      train = outer train rows without G
      val   = half of the outer val rows without G (known classes only)
      test  = the other half of those val rows + every outer train/val row of G
    The outer test set, and so the real held-out family, is never touched.
    Each fold is a Split with .holdout == G, so evaluation code works unchanged.
    """
    cfg = load_config(setup)
    _, meta, _ = _load()
    fam = meta["Family"].to_numpy()
    train, val, _ = get_indices(holdout, seed, setup=cfg["setup"])
    known = sorted(set(np.unique(fam[train])) - set(cfg["never_holdout"]))
    for g in (families or known):
        if g not in known:
            raise ValueError(f"{g!r} is not a known family here; choose from {known}")
        tr_g = fam[train] == g
        va_g = fam[val] == g
        val_known = val[~va_g]
        inner_val, inner_test_known = _split(val_known, 0.5, fam[val_known], seed)
        inner_test = np.concatenate([inner_test_known, train[tr_g], val[va_g]])
        _check(fam, g, train[~tr_g], inner_val, inner_test)
        yield _assemble(g, seed, train[~tr_g], inner_val, inner_test,
                        scaler or cfg["scaler"],
                        cfg["drop_port"] if drop_port is None else drop_port)


# ---------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="Build and save hold-one-family-out splits.")
    ap.add_argument("--rebuild", action="store_true", help="rebuild even if saved")
    ap.add_argument("--setup", choices=list(SETUPS), default=None,
                    help="which setup to build (default: paper, or config.yaml)")
    args = ap.parse_args()
    cfg = load_config(args.setup)

    _, meta, feats = _load()
    fam = meta["Family"].to_numpy()
    kept = _kept_mask(fam, cfg)
    print(f"Setup: {cfg['setup']}  |  scaler: {cfg['scaler']}")
    print(f"Loaded {len(fam):,} rows, {len(feats)} features; "
          f"using {kept.sum():,} rows from {cfg['keep_families'] or 'every family'}")
    print("Rows per family:\n" + pd.Series(fam[kept]).value_counts().to_string() + "\n")

    rows = []
    for h in cfg["holdout_families"]:
        for s in cfg["seeds"]:
            tr, va, te = get_indices(h, s, rebuild=args.rebuild, setup=cfg["setup"])
            for part, idx in (("train", tr), ("val", va), ("test", te)):
                for f, n in pd.Series(fam[idx]).value_counts().items():
                    rows.append({"holdout": h, "seed": s, "split": part, "family": f, "rows": n})
            print(f"{h:<11} seed {s}: train {len(tr):>9,}  val {len(va):>8,}  "
                  f"test {len(te):>9,}  (held-out rows in test: {(fam[te] == h).sum():,})")

    summary_file = SUMMARY_FILE.with_name(f"split_summary_{cfg['setup']}.csv")
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary = (pd.DataFrame(rows)
               .pivot_table(index=["holdout", "seed", "family"], columns="split",
                            values="rows", fill_value=0)[["train", "val", "test"]])
    summary.to_csv(summary_file)
    print(f"\nSaved {summary_file}")

    # End-to-end check of the scaled arrays on the first split
    s = load_split(cfg["holdout_families"][0], cfg["seeds"][0], setup=cfg["setup"])
    print(f"Scaled check ({s.holdout}, seed {s.seed}): {s.X_train.shape[1]} features, "
          f"train mean {s.X_train.mean():.3f}, train std {s.X_train.std():.3f}, "
          f"NaN/inf in test: {not np.isfinite(s.X_test).all()}")


if __name__ == "__main__":
    main()