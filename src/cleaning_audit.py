
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/CIC-IDS2017")
OUT_DIR = Path("results/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

summary = []

for file in sorted(DATA_DIR.glob("*.csv")):
    print("Auditing:", file.name)

    df = pd.read_csv(file, low_memory=False, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()

    df["Label"] = df["Label"].astype("string").str.strip()

    # Count exact duplicate rows within each file
    exact_duplicates = int(df.duplicated().sum())

    # Check whether identical feature vectors have different labels.
    # Exclude labels and the redundant header-duplicate feature.
    features = df.drop(
        columns=["Label", "Fwd Header Length.1"],
        errors="ignore"
    )

    feature_hash = pd.util.hash_pandas_object(
        features, index=False
    )

    label_counts = (
        pd.DataFrame({
            "feature_hash": feature_hash,
            "label": df["Label"]
        })
        .groupby("feature_hash")["label"]
        .nunique()
    )

    conflicting_groups = int((label_counts > 1).sum())

    summary.append({
        "file": file.name,
        "rows": len(df),
        "exact_duplicate_rows": exact_duplicates,
        "conflicting_feature_groups": conflicting_groups,
    })

result = pd.DataFrame(summary)
output = OUT_DIR / "cleaning_audit_summary.csv"
result.to_csv(output, index=False)

print("\n=== CLEANING AUDIT SUMMARY ===")
print(result.to_string(index=False))
print("\nSaved to:", output.resolve())
