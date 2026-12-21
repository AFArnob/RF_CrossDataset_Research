
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data/CIC-IDS2017")
OUT_DIR = Path("results/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*.csv"))
reports = []

if not files:
    raise FileNotFoundError(
        f"No CSV files found in {DATA_DIR.resolve()}"
    )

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
    y = labels.map(
        lambda value: (
            "BENIGN" if value == "BENIGN"
            else "ATTACK" if pd.notna(value)
            else pd.NA
        )
    )

    features = df.drop(columns=["Label"])
    numeric = features.apply(
        pd.to_numeric, errors="coerce"
    )

    inf_count = int(
        np.isinf(numeric.to_numpy(dtype=float)).sum()
    )
    missing_count = int(numeric.isna().sum().sum())

    nonnumeric = [
        col for col in features.columns
        if pd.to_numeric(features[col], errors="coerce").isna().sum()
        > features[col].isna().sum()
    ]

    reports.append({
        "file": file.name,
        "rows": len(df),
        "feature_columns": len(features.columns),
        "missing_feature_cells_after_numeric_conversion": missing_count,
        "infinite_values": inf_count,
        "missing_labels": int(labels.isna().sum()),
        "nonnumeric_feature_columns": "; ".join(nonnumeric),
        "binary_benign_rows": int((y == "BENIGN").sum()),
        "binary_attack_rows": int((y == "ATTACK").sum()),
    })

report = pd.DataFrame(reports)
output = OUT_DIR / "feature_quality_audit.csv"
report.to_csv(output, index=False)

print("\nFeature quality audit:")
print(report.to_string(index=False))
print("\nSaved to:", output.resolve())
