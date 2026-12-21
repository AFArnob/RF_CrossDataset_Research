
from pathlib import Path
from collections import Counter

import pandas as pd

DATA_DIR = Path("data/CIC-IDS2017")
OUT_DIR = Path("results/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_FILES = {
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
}

files = sorted(DATA_DIR.glob("*.csv"))
if not files:
    raise FileNotFoundError(f"No CSV files found: {DATA_DIR.resolve()}")

counts_by_split = {
    "TRAIN": Counter(),
    "TEST": Counter(),
}
counts_by_file = []

for file in files:
    split = "TEST" if file.name in TEST_FILES else "TRAIN"
    print(f"Reading labels: {file.name} [{split}]")

    # Detect the actual label-column spelling before chunked reading.
    header = pd.read_csv(file, nrows=0, encoding="utf-8-sig")
    label_columns = [
        col for col in header.columns
        if col.strip() == "Label"
    ]
    if len(label_columns) != 1:
        raise ValueError(
            f"Expected one Label column in {file.name}, "
            f"found {label_columns}"
        )

    label_column = label_columns[0]
    file_counts = Counter()

    for chunk in pd.read_csv(
        file,
        usecols=[label_column],
        chunksize=100_000,
        low_memory=False,
        encoding="utf-8-sig",
    ):
        labels = chunk.iloc[:, 0].astype("string").str.strip()
        labels = labels[labels.notna() & labels.ne("")]

        chunk_counts = labels.value_counts()
        for label, count in chunk_counts.items():
            file_counts[str(label)] += int(count)
            counts_by_split[split][str(label)] += int(count)

    for label, count in file_counts.items():
        counts_by_file.append({
            "file": file.name,
            "split": split,
            "original_label": label,
            "rows": count,
        })

all_labels = sorted(
    set(counts_by_split["TRAIN"])
    | set(counts_by_split["TEST"])
)

coverage = pd.DataFrame([
    {
        "original_label": label,
        "train_rows": counts_by_split["TRAIN"].get(label, 0),
        "test_rows": counts_by_split["TEST"].get(label, 0),
    }
    for label in all_labels
])

coverage["present_in_train"] = coverage["train_rows"] > 0
coverage["present_in_test"] = coverage["test_rows"] > 0

coverage_path = OUT_DIR / "attack_label_coverage.csv"
file_path = OUT_DIR / "original_label_counts_by_file.csv"

coverage.to_csv(coverage_path, index=False)
pd.DataFrame(counts_by_file).to_csv(file_path, index=False)

print("\n=== ORIGINAL LABEL COVERAGE ===")
print(
    coverage[
        (coverage["train_rows"] > 0)
        | (coverage["test_rows"] > 0)
    ].to_string(index=False)
)

print("\n=== TEST LABELS ABSENT FROM TRAINING ===")
print(
    coverage[
        (coverage["test_rows"] > 0)
        & (coverage["train_rows"] == 0)
    ].to_string(index=False)
)

print("\nSaved:", coverage_path.resolve())
print("Saved:", file_path.resolve())
