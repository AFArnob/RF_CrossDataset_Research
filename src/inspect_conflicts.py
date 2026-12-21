
from pathlib import Path
import pandas as pd

file = Path(
    "data/CIC-IDS2017/"
    "Wednesday-workingHours.pcap_ISCX.csv"
)

out_dir = Path("results/tables")
out_dir.mkdir(parents=True, exist_ok=True)

print("Loading Wednesday CSV...")
df = pd.read_csv(file, low_memory=False, encoding="utf-8-sig")
df.columns = df.columns.str.strip()

df["Label"] = df["Label"].astype("string").str.strip()

# Hash feature columns, excluding the target label
features = df.drop(columns=["Label"])
feature_hash = pd.util.hash_pandas_object(
    features, index=False
)

audit = pd.DataFrame({
    "feature_hash": feature_hash.to_numpy(),
    "label": df["Label"].fillna("<MISSING_LABEL>").to_numpy()
})

# Find feature hashes associated with multiple labels
label_counts = audit.groupby("feature_hash")["label"].nunique()
conflicting_hashes = label_counts[label_counts > 1].index

mask = audit["feature_hash"].isin(conflicting_hashes)

# Export original rows so we can inspect their feature values and labels
conflicts = df.loc[mask].copy()
conflicts.insert(
    0, "feature_hash",
    feature_hash.loc[mask].to_numpy()
)

output = out_dir / "wednesday_conflicting_rows.csv"
conflicts.to_csv(output, index=False)

print("Conflicting feature groups:", len(conflicting_hashes))
print("Rows exported:", len(conflicts))
print("Labels involved:")
print(conflicts["Label"].value_counts(dropna=False).to_string())
print("Saved to:", output.resolve())
