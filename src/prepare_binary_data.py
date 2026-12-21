
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data/CIC-IDS2017")
OUT_DIR = Path("results/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*.csv"))

if not files:
    raise FileNotFoundError(
        f"No CSV files found in {DATA_DIR.resolve()}"
    )

reports = []

for file in files:
    print(f"Checking: {file.name}")

    df = pd.read_csv(
        file,
        low_memory=False,
        encoding="utf-8-sig"
    )
    df.columns = df.columns.str.strip()

    if "Label" not in df.columns:
        print("WARNING: Label column missing")
        continue

    labels = df["Label"].astype("string").str.strip()

    binary_labels = labels.map(
        lambda x: (
            "BENIGN" if x == "BENIGN"
            else "ATTACK" if pd.notna(x)
            else "MISSING"
        )
    )

    counts = binary_labels.value_counts(dropna=False)

    for label, count in counts.items():
        reports.append({
            "file": file.name,
            "binary_label": label,
            "count": int(count),
            "percent": round(
                count / len(df) * 100, 4
            )
        })

report = pd.DataFrame(reports)
output = OUT_DIR / "binary_label_distribution.csv"
report.to_csv(output, index=False)

print("\nBinary label distribution:")
print(report.to_string(index=False))
print("\nSaved to:", output.resolve())

