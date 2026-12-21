
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/CIC-IDS2017")
OUT_DIR = Path("results/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*.csv"))

if not files:
    raise FileNotFoundError(f"No CSV files found in {DATA_DIR.resolve()}")

results = []

for file in files:
    print(f"\nAuditing: {file.name}")

    df = pd.read_csv(file, low_memory=False, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()

    if "Label" not in df.columns:
        print("WARNING: Label column missing; skipping.")
        continue

    df["Label"] = df["Label"].astype("string").str.strip()

    # Exact duplicate rows: features AND label are identical
    exact_duplicates = int(df.duplicated().sum())

    # Check identical feature rows carrying different labels
    features = df.drop(columns=["Label"])
    feature_hash = pd.util.hash_pandas_object(
        features, index=False
    )

    audit = pd.DataFrame({
        "feature_hash": feature_hash.to_numpy(),
        "label": df["Label"].fillna("<MISSING_LABEL>").to_numpy()
    })

    labels_per_feature = audit.groupby(
        "feature_hash"
    )["label"].nunique()

    conflicting_hashes = labels_per_feature[
        labels_per_feature > 1
    ].index

    conflict_groups = len(conflicting_hashes)
    conflict_rows = int(
        audit["feature_hash"].isin(conflicting_hashes).sum()
    )

    print("Rows:", len(df))
    print("Exact duplicate rows:", exact_duplicates)
    print("Feature groups with conflicting labels:", conflict_groups)
    print("Rows in conflicting feature groups:", conflict_rows)

    results.append({
        "file": file.name,
        "rows": len(df),
        "exact_duplicate_rows": exact_duplicates,
        "conflicting_feature_groups": conflict_groups,
        "rows_in_conflicting_groups": conflict_rows,
    })

report = pd.DataFrame(results)
output_file = OUT_DIR / "duplicate_audit.csv"
report.to_csv(output_file, index=False)

print("\nAudit complete.")
print("Report saved to:", output_file.resolve())
