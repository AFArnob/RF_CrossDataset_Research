
from pathlib import Path
from collections import Counter
import pandas as pd

PROJECT = Path(r"D:\RF_CrossDataset_Research")

CIC18_DIR = Path(
    r"D:\RF_CrossDataset_Research\data for research\CSE-CIC-IDS2018"
)

# Support either of the CIC-IDS2017 locations used in this project.
CIC17_CANDIDATES = [
    Path(r"D:\RF_CrossDataset_Research\data for research\CICIDS2017"),
    Path(r"D:\RF_CrossDataset_Research\data\CIC-IDS2017"),
]

OUT_DIR = PROJECT / "results" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000


def find_csvs(folder):
    if not folder.exists():
        return []
    return sorted(folder.glob("*.csv"))


cic18_files = find_csvs(CIC18_DIR)

if len(cic18_files) != 10:
    raise RuntimeError(
        f"Expected 10 CSE-CIC-IDS2018 CSV files, found {len(cic18_files)}. "
        "Complete and verify the download before auditing."
    )

cic17_dir = next(
    (
        folder
        for folder in CIC17_CANDIDATES
        if len(find_csvs(folder)) >= 8
    ),
    None,
)

if cic17_dir is None:
    raise FileNotFoundError(
        "Could not find the eight CIC-IDS2017 CSV files. "
        "Check CIC17_CANDIDATES in this script."
    )

datasets = {
    "CIC-IDS2017": find_csvs(cic17_dir),
    "CSE-CIC-IDS2018": cic18_files,
}

schema_rows = []
label_rows = []
schemas_by_dataset = {}
aggregate_labels = {}

for dataset_name, files in datasets.items():
    print(f"\n=== Auditing {dataset_name} ===")
    print("Files:", len(files))

    file_schemas = []
    dataset_label_counts = Counter()

    for file in files:
        print("Reading labels:", file.name)

        header = pd.read_csv(
            file,
            nrows=0,
            encoding="utf-8-sig",
        )

        original_columns = list(header.columns)
        normalized_columns = [str(c).strip() for c in original_columns]

        label_indices = [
            i for i, name in enumerate(normalized_columns)
            if name.lower() == "label"
        ]

        if len(label_indices) != 1:
            raise ValueError(
                f"Expected exactly one Label column in {file.name}; "
                f"found {len(label_indices)}."
            )

        label_column = original_columns[label_indices[0]]

        features = {
            name
            for name in normalized_columns
            if name.lower() != "label"
        }

        file_schemas.append(features)
        counts = Counter()
        valid_label_rows = 0

        for chunk in pd.read_csv(
            file,
            usecols=[label_column],
            chunksize=CHUNK_SIZE,
            dtype="string",
            encoding="utf-8-sig",
        ):
            labels = chunk.iloc[:, 0].str.strip()
            labels = labels[labels.notna() & labels.ne("")]

            for label, count in labels.value_counts().items():
                counts[str(label)] += int(count)
                valid_label_rows += int(count)

        dataset_label_counts.update(counts)

        for label, count in counts.items():
            label_rows.append({
                "dataset": dataset_name,
                "file": file.name,
                "label": label,
                "rows": count,
            })

        schema_rows.append({
            "dataset": dataset_name,
            "file": file.name,
            "feature_count": len(features),
            "valid_label_rows": valid_label_rows,
            "file_size_gb": round(file.stat().st_size / 1e9, 3),
            "feature_columns": " | ".join(sorted(features)),
        })

        print(
            f"  Features: {len(features)}, "
            f"valid labelled rows: {valid_label_rows:,}"
        )

    schemas_by_dataset[dataset_name] = file_schemas
    aggregate_labels[dataset_name] = dataset_label_counts

# Compare feature names present in every file within each dataset.
cic17_schema_list = schemas_by_dataset["CIC-IDS2017"]
cic18_schema_list = schemas_by_dataset["CSE-CIC-IDS2018"]

cic17_common = set.intersection(*cic17_schema_list)
cic18_common = set.intersection(*cic18_schema_list)

cic17_union = set.union(*cic17_schema_list)
cic18_union = set.union(*cic18_schema_list)

all_features = sorted(cic17_union | cic18_union)

comparison_rows = []
for feature in all_features:
    in17_all = feature in cic17_common
    in18_all = feature in cic18_common

    comparison_rows.append({
        "feature": feature,
        "in_all_CIC2017_files": in17_all,
        "in_all_CSE2018_files": in18_all,
        "in_any_CIC2017_file": feature in cic17_union,
        "in_any_CSE2018_file": feature in cic18_union,
        "exact_name_match_in_all_files": in17_all and in18_all,
    })

pd.DataFrame(schema_rows).to_csv(
    OUT_DIR / "cross_dataset_schema_by_file.csv",
    index=False,
)

pd.DataFrame(label_rows).to_csv(
    OUT_DIR / "cross_dataset_label_counts.csv",
    index=False,
)

pd.DataFrame(comparison_rows).to_csv(
    OUT_DIR / "cross_dataset_feature_comparison.csv",
    index=False,
)

print("\n=== DATASET SUMMARY ===")
print("CIC-IDS2017 folder:", cic17_dir)
print("CSE-CIC-IDS2018 folder:", CIC18_DIR)
print("CIC17 features present in every file:", len(cic17_common))
print("CIC18 features present in every file:", len(cic18_common))
print("Exact feature names shared by all files:",
      len(cic17_common & cic18_common))

for dataset_name, counts in aggregate_labels.items():
    print(f"\n{dataset_name} label counts:")
    print(pd.Series(counts).sort_values(ascending=False).to_string())

print("\nReports saved in:", OUT_DIR.resolve())

