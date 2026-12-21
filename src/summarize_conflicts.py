

from pathlib import Path
import pandas as pd

file = Path("results/tables/wednesday_conflicting_rows.csv")
df = pd.read_csv(file, low_memory=False)

# Summarize labels associated with each feature hash
summary = (
    df.groupby("feature_hash")["Label"]
    .agg(lambda x: sorted(set(x.dropna().astype(str))))
)

conflicts = summary[summary.apply(len) > 1]

print("Number of conflicting feature groups:", len(conflicts))
print("\nLabel combinations:")

print(
    conflicts.astype(str)
    .value_counts()
    .to_string()
)

# Show selected fields for a few conflicting groups
cols = [
    c for c in [
        "Destination Port",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Label",
    ]
    if c in df.columns
]

print("\nExample conflicting records:")
for feature_hash in conflicts.index[:3]:
    group = df[df["feature_hash"] == feature_hash]
    print("\nLabels:", group["Label"].tolist())
    print(group[cols].to_string(index=False))
