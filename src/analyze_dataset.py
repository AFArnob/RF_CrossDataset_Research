
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/CIC-IDS2017")
RESULTS_DIR = Path("results/tables")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

csv_files = sorted(DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {DATA_DIR.resolve()}")

summary = []
label_summaries = []

for file in csv_files:
    print(f"\n{'=' * 60}")
    print(f"Analyzing: {file.name}")

    df = pd.read_csv(file, low_memory=False, encoding="utf-8-sig")

    # Remove accidental spaces around column names
    df.columns = df.columns.str.strip()

    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    # Missing values
    missing_cells = int(df.isna().sum().sum())
    print("Missing cells:", missing_cells)

    # Duplicate rows
    duplicate_rows = int(df.duplicated().sum())
    print("Duplicate rows within this file:", duplicate_rows)

    summary.append({
        "file": file.name,
        "rows": len(df),
        "columns": len(df.columns),
        "missing_cells": missing_cells,
        "duplicate_rows": duplicate_rows,
    })

    if "Label" in df.columns:
        df["Label"] = df["Label"].astype("string").str.strip()
        counts = df["Label"].value_counts(dropna=False)

        print("\nLabel distribution:")
        print(counts.to_string())

        for label, count in counts.items():
            label_summaries.append({
                "file": file.name,
                "label": str(label),
                "count": int(count),
            })
    else:
        print("WARNING: Label column not found!")

    del df

# Save reports
pd.DataFrame(summary).to_csv(
    RESULTS_DIR / "data_quality_summary.csv", index=False
)

pd.DataFrame(label_summaries).to_csv(
    RESULTS_DIR / "label_distribution.csv", index=False
)

print("\nAnalysis complete.")
print("Reports saved in:", RESULTS_DIR.resolve())
