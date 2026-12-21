
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data/CIC-IDS2017")
OUT_DIR = Path("results/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*.csv"))
issue_reports = []

for file in files:
    print(f"Inspecting: {file.name}")

    df = pd.read_csv(
        file, low_memory=False, encoding="utf-8-sig"
    )
    df.columns = df.columns.str.strip()

    features = df.drop(columns=["Label"], errors="ignore")

    for col in features.columns:
        original = features[col]
        numeric = pd.to_numeric(original, errors="coerce")

        missing = int(numeric.isna().sum())
        infinite = int(
            np.isinf(numeric.to_numpy(dtype=float)).sum()
        )

        if missing > 0 or infinite > 0:
            issue_reports.append({
                "file": file.name,
                "column": col,
                "missing_after_conversion": missing,
                "infinite_values": infinite,
                "original_dtype": str(original.dtype),
            })

report = pd.DataFrame(issue_reports)
output = OUT_DIR / "feature_issues_by_column.csv"
report.to_csv(output, index=False)

if report.empty:
    print("No missing or infinite feature values found.")
else:
    print("\nColumns with missing or infinite values:")
    print(
        report.sort_values(
            ["file", "missing_after_conversion"],
            ascending=[True, False]
        ).to_string(index=False)
    )

print("\nSaved to:", output.resolve())
