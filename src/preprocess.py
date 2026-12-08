"""
preprocess.py - Clean CIC-IDS2017 (MachineLearningCSV version).

Run from any folder:
    python src/preprocess.py

Input : data/raw/**/*.csv            (the 8 CIC-IDS2017 CSV files)
Output: data/processed/clean.parquet (cleaned rows, used by the code - Drive only)
        data/processed/clean.csv     (same rows as CSV, readable - Drive only, large)
        data/processed/clean_sample.csv (1,000 random rows, opens in Excel)
        results/dataset/dataset_counts.csv (row counts per label/family - for the report)
        results/dataset/cleaning_log.txt   (how many rows each step removed)
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Paths are relative to the project root, so this works from any folder.
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data/raw"
OUT_FILE = ROOT / "data/processed/clean.parquet"      # used by the code
CSV_FILE = ROOT / "data/processed/clean.csv"          # same data, human-readable
SAMPLE_FILE = ROOT / "data/processed/clean_sample.csv"  # small sample for Excel
SAMPLE_ROWS = 1000
COUNTS_FILE = ROOT / "results/dataset/dataset_counts.csv"
LOG_FILE = ROOT / "results/dataset/cleaning_log.txt"

# Columns that identify hosts/time instead of describing behaviour.
# (Not present in MachineLearningCSV, but present in the TrafficLabelling
#  version - dropped if found.)
ID_COLUMNS = ["Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP",
              "Source Port", "Src Port", "Timestamp"]

# Known duplicate column in CIC-IDS2017 (identical copy of "Fwd Header Length").
DUPLICATE_COLUMNS = ["Fwd Header Length.1"]

log_lines = []


def log(msg: str) -> None:
    print(msg)
    log_lines.append(msg)


def label_to_family(label: str) -> str:
    """Map the 15 original labels to attack families."""
    if label == "BENIGN":
        return "Benign"
    if label.startswith("DoS"):            # Hulk, GoldenEye, slowloris, Slowhttptest
        return "DoS"
    if label == "DDoS":
        return "DDoS"
    if label == "PortScan":
        return "PortScan"
    if label in ("FTP-Patator", "SSH-Patator"):
        return "BruteForce"
    if label.startswith("Web Attack"):     # Brute Force, XSS, Sql Injection
        return "WebAttack"
    if label == "Bot":
        return "Bot"
    if label in ("Infiltration", "Heartbleed"):
        return "Rare"                      # too few rows to hold out on their own
    raise ValueError(f"Unknown label: {label!r}")


def clean_label(label: str) -> str:
    """Fix the broken dash in web-attack labels, e.g. 'Web Attack \\x96 Brute Force'."""
    label = str(label).strip()
    if label.startswith("Web Attack"):
        for name in ("Brute Force", "XSS", "Sql Injection"):
            if name in label:
                return f"Web Attack - {name}"
    return label


def main() -> None:
    # ---------- 1. Load ----------
    files = sorted(RAW_DIR.rglob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files found under {RAW_DIR.resolve()}")
    log(f"Found {len(files)} CSV files:")
    frames = []
    for f in files:
        # latin-1 avoids a UnicodeDecodeError on the web-attack labels
        part = pd.read_csv(f, encoding="latin-1", low_memory=False)
        part.columns = part.columns.str.strip()   # names have stray spaces
        log(f"  {f.name}: {len(part):,} rows")
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    del frames
    log(f"Total rows loaded: {len(df):,}  |  columns: {df.shape[1]}")

    # ---------- 2. Labels and families ----------
    df["Label"] = df["Label"].map(clean_label)
    df = df[df["Label"].notna() & (df["Label"] != "nan")]
    df["Family"] = df["Label"].map(label_to_family)
    raw_counts = df["Label"].value_counts()

    # ---------- 3. Drop identifier and duplicate columns ----------
    drop_cols = [c for c in ID_COLUMNS + DUPLICATE_COLUMNS if c in df.columns]
    df = df.drop(columns=drop_cols)
    log(f"Dropped identifier/duplicate columns: {drop_cols or 'none found'}")

    feature_cols = [c for c in df.columns if c not in ("Label", "Family")]
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    # ---------- 4. Mark inf as missing (NaN) ----------
    # NaN is NOT filled here: the column means must come from the training rows
    # only, so splits.py fills NaN with the train means of each split (filling
    # here with whole-dataset means would leak test information into training).
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    n_missing = int(df[feature_cols].isna().sum().sum())
    rows_missing = int(df[feature_cols].isna().any(axis=1).sum())
    log(f"Marked NaN/inf as missing: {n_missing:,} values in {rows_missing:,} rows "
        "(filled later with the training-split column mean, in splits.py)")

    # ---------- 5. Remove duplicates ----------
    before = len(df)
    df = df.drop_duplicates(subset=feature_cols + ["Label"])
    log(f"Removed exact duplicate rows: {before - len(df):,}")

    # Same features but different labels -> the label is unreliable, drop them all
    before = len(df)
    conflict = df.duplicated(subset=feature_cols, keep=False)
    df = df[~conflict]
    log(f"Removed rows with identical features but conflicting labels: {before - len(df):,}")

    # ---------- 6. Drop constant columns ----------
    constant = [c for c in feature_cols if df[c].nunique() <= 1]
    df = df.drop(columns=constant)
    feature_cols = [c for c in feature_cols if c not in constant]
    log(f"Dropped constant columns ({len(constant)}): {constant}")

    # ---------- 7. Final types and binary label ----------
    df[feature_cols] = df[feature_cols].astype(np.float32)   # halves memory
    df["y"] = (df["Family"] != "Benign").astype(np.int8)     # 0 = benign, 1 = attack
    df = df.reset_index(drop=True)

    # ---------- 8. Save ----------
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    COUNTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_FILE, index=False)                 # fast, used by the code
    log(f"Saved {OUT_FILE}")
    df.to_csv(CSV_FILE, index=False)                     # readable copy (large)
    log(f"Saved {CSV_FILE}")

    counts = pd.DataFrame({
        "rows_raw": raw_counts,
        "rows_clean": df["Label"].value_counts(),
    }).fillna(0).astype(int)
    counts["family"] = [label_to_family(l) for l in counts.index]
    counts["removed_pct"] = (100 * (1 - counts["rows_clean"] / counts["rows_raw"])).round(1)
    counts = counts.sort_values(["family", "rows_clean"], ascending=[True, False])
    counts.to_csv(COUNTS_FILE, index_label="label")

    log("")
    log(f"Final dataset: {len(df):,} rows, {len(feature_cols)} features")
    log(f"Benign: {(df['y'] == 0).sum():,}  |  Attack: {(df['y'] == 1).sum():,}")
    log("\nRows per family after cleaning:")
    log(df["Family"].value_counts().to_string())
    log(f"\nAlso saved: {COUNTS_FILE}  |  {LOG_FILE}")

    LOG_FILE.write_text("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
