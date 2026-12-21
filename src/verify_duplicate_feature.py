
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/CIC-IDS2017")

for file in sorted(DATA_DIR.glob("*.csv")):
    print(f"\nChecking full file: {file.name}")

    equal_count = 0
    different_count = 0
    missing_count = 0
    rows_checked = 0

    for chunk in pd.read_csv(
        file,
        chunksize=100_000,
        low_memory=False,
        encoding="utf-8-sig"
    ):
        chunk.columns = chunk.columns.str.strip()

        a = pd.to_numeric(
            chunk["Fwd Header Length"], errors="coerce"
        )
        b = pd.to_numeric(
            chunk["Fwd Header Length.1"], errors="coerce"
        )

        both = a.notna() & b.notna()

        equal_count += int((a[both] == b[both]).sum())
        different_count += int((a[both] != b[both]).sum())
        missing_count += int((~both).sum())
        rows_checked += len(chunk)

    print("Total rows:", rows_checked)
    print("Equal values:", equal_count)
    print("Different values:", different_count)
    print("At least one missing:", missing_count)

    if different_count == 0 and missing_count == 0:
        print("Decision: safe to remove Fwd Header Length.1")
    else:
        print("Decision: investigate before removing")

