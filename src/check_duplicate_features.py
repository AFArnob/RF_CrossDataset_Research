
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/CIC-IDS2017")

files = sorted(DATA_DIR.glob("*.csv"))

if not files:
    raise FileNotFoundError(
        f"No CSV files found in {DATA_DIR.resolve()}"
    )

for file in files:
    print(f"\nChecking: {file.name}")

    df = pd.read_csv(
        file,
        nrows=10000,
        low_memory=False,
        encoding="utf-8-sig"
    )
    df.columns = df.columns.str.strip()

    pairs = [
        ("Fwd Header Length", "Fwd Header Length.1"),
    ]

    for col1, col2 in pairs:
        if col1 not in df.columns or col2 not in df.columns:
            print(f"{col1} / {col2}: one or both columns not found")
            continue

        a = pd.to_numeric(df[col1], errors="coerce")
        b = pd.to_numeric(df[col2], errors="coerce")

        both_present = a.notna() & b.notna()
        equal = a[both_present].eq(b[both_present])

        print("Columns:", col1, "vs", col2)
        print("Rows checked:", len(df))
        print("Both values present:", int(both_present.sum()))
        print("Equal where both present:", int(equal.sum()))
        print("Different where both present:",
              int((~equal).sum()))
        print("Missing in first column:", int(a.isna().sum()))
        print("Missing in second column:", int(b.isna().sum()))
