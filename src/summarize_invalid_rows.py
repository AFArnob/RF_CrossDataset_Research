
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data/CIC-IDS2017")

for file in sorted(DATA_DIR.glob("*.csv")):
    print(f"\n{'=' * 70}")
    print(file.name)

    df = pd.read_csv(
        file,
        low_memory=False,
        encoding="utf-8-sig"
    )
    df.columns = df.columns.str.strip()

    if "Label" not in df.columns:
        print("Label column missing; skipping.")
        continue

    labels = df["Label"].astype("string").str.strip()

    flow_cols = ["Flow Bytes/s", "Flow Packets/s"]
    present = [c for c in flow_cols if c in df.columns]

    numeric = df[present].apply(
        pd.to_numeric, errors="coerce"
    )
    invalid = numeric.isna() | np.isinf(numeric)

    affected = invalid.any(axis=1)

    print("Total rows:", len(df))
    print("Rows with missing/inf in flow-rate columns:",
          int(affected.sum()))
    print("Affected-row labels:")
    print(labels[affected].value_counts(dropna=False).to_string())

    print("Rows with no issue in these columns:",
          int((~affected).sum()))
