
from pathlib import Path
import sqlite3
import gc

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    f1_score,
    matthews_corrcoef,
    classification_report,
    confusion_matrix,
)

DATA_DIR = Path("data/CIC-IDS2017")
OUT_DIR = Path("results/tables")
DB_PATH = OUT_DIR / "cross_file_audit_temp.sqlite"
OUT_FILE = OUT_DIR / "rf_overlap_controlled_metrics.csv"

TEST_FILES = {
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
}
CHUNK_SIZE = 50_000

files = sorted(DATA_DIR.glob("*.csv"))
if not files:
    raise FileNotFoundError(f"No CSV files found: {DATA_DIR.resolve()}")
if not DB_PATH.exists():
    raise FileNotFoundError(f"Audit database not found: {DB_PATH.resolve()}")

header = pd.read_csv(files[0], nrows=0, encoding="utf-8-sig")
header.columns = header.columns.str.strip()
feature_cols = [
    c for c in header.columns
    if c not in {"Label", "Fwd Header Length.1"}
]

# Recover the held-out test vectors from the existing audit database.
with sqlite3.connect(DB_PATH) as con:
    placeholders = ",".join("?" for _ in TEST_FILES)
    test_hashes = {
        row[0]
        for row in con.execute(
            f"""
            SELECT DISTINCT feature_hash
            FROM records
            WHERE file_name IN ({placeholders})
            """,
            tuple(sorted(TEST_FILES)),
        )
    }

print("Distinct held-out feature hashes:", len(test_hashes))

train_X_parts = []
train_y_parts = []
test_X_parts = []
test_y_parts = []

train_rows_seen = 0
train_rows_removed = 0
train_rows_kept = 0
test_rows_seen = 0
removed_by_file = {}

for file in files:
    is_test = file.name in TEST_FILES
    print("\nProcessing:", file.name)

    for chunk in pd.read_csv(
        file,
        chunksize=CHUNK_SIZE,
        low_memory=False,
        encoding="utf-8-sig",
    ):
        chunk.columns = chunk.columns.str.strip()

        missing = set(feature_cols) - set(chunk.columns)
        if missing:
            raise ValueError(
                f"{file.name} is missing columns: {sorted(missing)}"
            )

        labels = chunk["Label"].astype("string").str.strip()
        valid = labels.notna() & labels.ne("")
        chunk = chunk.loc[valid]
        labels = labels.loc[valid]

        X = chunk[feature_cols].apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)

        if is_test:
            # Keep the test data unchanged.
            test_rows_seen += len(chunk)
            test_X_parts.append(X.to_numpy(dtype=np.float32, copy=True))
            test_y_parts.append(
                (labels != "BENIGN").to_numpy(dtype=np.int8)
            )
        else:
            # Use exactly the feature normalization used by the audit.
            hashes = pd.util.hash_pandas_object(
                X, index=False
            ).to_numpy(dtype="uint64")

            keep_mask = np.fromiter(
                (f"{int(h):016x}" not in test_hashes for h in hashes),
                dtype=bool,
                count=len(hashes),
            )

            kept_positions = np.flatnonzero(keep_mask)
            removed = len(keep_mask) - len(kept_positions)

            train_rows_seen += len(keep_mask)
            train_rows_removed += removed
            train_rows_kept += len(kept_positions)
            removed_by_file[file.name] = (
                removed_by_file.get(file.name, 0) + removed
            )

            if len(kept_positions) > 0:
                train_X_parts.append(
                    X.iloc[kept_positions].to_numpy(
                        dtype=np.float32, copy=True
                    )
                )
                train_y_parts.append(
                    (labels.iloc[kept_positions] != "BENIGN")
                    .to_numpy(dtype=np.int8)
                )

        del chunk, labels, X
        gc.collect()

print("\n=== ROW COUNTS ===")
print("Training rows before filtering:", train_rows_seen)
print("Training rows removed:", train_rows_removed)
print("Training rows retained:", train_rows_kept)
print("Test rows (unchanged):", test_rows_seen)
print("\nRemoved training rows by file:")
for name, count in sorted(removed_by_file.items()):
    print(f"  {name}: {count}")

if not train_X_parts or not test_X_parts:
    raise ValueError("Training or test data is empty.")

X_train = np.concatenate(train_X_parts, axis=0)
y_train = np.concatenate(train_y_parts)
X_test = np.concatenate(test_X_parts, axis=0)
y_test = np.concatenate(test_y_parts)

del train_X_parts, train_y_parts, test_X_parts, test_y_parts
gc.collect()

# Remove any feature column that is entirely missing in the training data.
usable = np.array([
    not np.isnan(X_train[:, j]).all()
    for j in range(X_train.shape[1])
])
dropped_count = int((~usable).sum())

if dropped_count:
    print("\nDropping all-missing training features:", dropped_count)
    X_train = X_train[:, usable]
    X_test = X_test[:, usable]

if np.unique(y_train).size < 2 or np.unique(y_test).size < 2:
    raise ValueError("Both training and test sets must contain both classes.")

print("\nTraining shape:", X_train.shape)
print("Test shape:", X_test.shape)
print("Training class counts:", np.bincount(y_train, minlength=2))
print("Test class counts:", np.bincount(y_test, minlength=2))

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )),
])

print("\nTraining overlap-controlled Random Forest...")
model.fit(X_train, y_train)

print("\nPredicting the unchanged held-out test set...")
pred = model.predict(X_test)

macro_f1 = f1_score(
    y_test, pred, average="macro", zero_division=0
)
mcc = matthews_corrcoef(y_test, pred)

print("\n=== OVERLAP-CONTROLLED EVALUATION ===")
print("Macro-F1:", round(macro_f1, 4))
print("MCC:", round(mcc, 4))
print(classification_report(
    y_test,
    pred,
    labels=[0, 1],
    target_names=["BENIGN", "ATTACK"],
    zero_division=0,
))
print("Confusion matrix (rows=true, columns=predicted):")
print(confusion_matrix(y_test, pred, labels=[0, 1]))

pd.DataFrame([{
    "experiment": "CIC_IDS2017_overlap_controlled",
    "test_files": ";".join(sorted(TEST_FILES)),
    "train_rows_before_filtering": train_rows_seen,
    "train_rows_removed": train_rows_removed,
    "train_rows_retained": train_rows_kept,
    "test_rows": test_rows_seen,
    "features_retained": int(usable.sum()),
    "macro_f1": macro_f1,
    "mcc": mcc,
}]).to_csv(OUT_FILE, index=False)

print("\nMetrics saved to:", OUT_FILE.resolve())
