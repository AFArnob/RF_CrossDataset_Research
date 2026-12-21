
from pathlib import Path
import pandas as pd

file = Path(
    "data/CIC-IDS2017/"
    "Wednesday-workingHours.pcap_ISCX.csv"
)

df = pd.read_csv(file, low_memory=False, encoding="utf-8-sig")
df.columns = df.columns.str.strip()
df["Label"] = df["Label"].astype("string").str.strip()

# Remove the duplicate header feature from the comparison.
features = df.drop(
    columns=["Label", "Fwd Header Length.1"],
    errors="ignore"
)

# Group identical feature vectors and inspect their labels.
grouped = df.groupby(
    list(features.columns),
    dropna=False,
    sort=False
)["Label"].agg(["nunique", lambda s: " | ".join(sorted(s.dropna().unique()))])

conflicts = grouped[grouped["nunique"] > 1].copy()
conflicts.columns = ["number_of_labels", "labels"]

output = Path("results/tables/wednesday_label_conflicts.csv")
conflicts.to_csv(output)

print("Conflicting feature groups:", len(conflicts))
print(conflicts["labels"].value_counts().to_string())
print("\nSaved to:", output.resolve())

