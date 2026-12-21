
from pathlib import Path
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
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_FILES = {
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
}
CHUNK_SIZE = 50_000

files = sorted(DATA_DIR.glob("*.csv"))
missing = TEST_FILES - {f.name for f in files}
if missing:
    raise FileNotFoundError(f"Missing test files: {sorted(missing)}")

header = pd.read_csv(files[0], nrows=0, encoding="utf-8-sig")
header.columns = header.columns.str.strip()
feature_cols = [
    c for c in header.columns
    if c not in {"Label", "Fwd Header Length.1"}
]

train_X_parts, train_y_parts = [], []
test_X_parts, test_y_parts = {}, {}

for name in TEST_FILES:
    test_X_parts[name] = []
    test_y_parts[name] = []

for file in files:
    is_test = file.name in TEST_FILES
    print("Loading:", file.name)

    for chunk in pd.read_csv(
        file,
        chunksize=CHUNK_SIZE,
        low_memory=False,
        encoding="utf-8-sig",
    ):
        chunk.columns = chunk.columns.str.strip()
        labels = chunk["Label"].astype("string").str.strip()

        valid = labels.notna() & labels.ne("")
        chunk = chunk.loc[valid]
        labels = labels.loc[valid]

        X = chunk[feature_cols].apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)
        y = (labels != "BENIGN").to_numpy(dtype=np.int8)
        X_values = X.to_numpy(dtype=np.float32, copy=True)

        if is_test:
            test_X_parts[file.name].append(X_values)
            test_y_parts[file.name].append(y)
        else:
            train_X_parts.append(X_values)
            train_y_parts.append(y)

        del chunk, labels, X, X_values, y
    gc.collect()

X_train = np.concatenate(train_X_parts)
y_train = np.concatenate(train_y_parts)
del train_X_parts, train_y_parts
gc.collect()

# Exclude features entirely missing from the training data.
usable = ~np.isnan(X_train).all(axis=0)
if not usable.any():
    raise ValueError("No usable features remain.")
if (~usable).any():
    print("Dropping all-missing training features:", int((~usable).sum()))
    X_train = X_train[:, usable]

print("\nTraining rows:", len(y_train))
print("Training features:", X_train.shape[1])
print("Training class counts:", np.bincount(y_train, minlength=2))

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )),
])

print("\nTraining Random Forest...")
model.fit(X_train, y_train)

results = []

for name in sorted(TEST_FILES):
    X_test = np.concatenate(test_X_parts[name])
    y_test = np.concatenate(test_y_parts[name])

    X_test = X_test[:, usable]

    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])

    macro_f1 = f1_score(
        y_test, pred, average="macro", zero_division=0
    )
    mcc = matthews_corrcoef(y_test, pred)

    benign_recall = (
        cm[0, 0] / cm[0].sum() if cm[0].sum() else 0.0
    )
    attack_recall = (
        cm[1, 1] / cm[1].sum() if cm[1].sum() else 0.0
    )

    print("\n====================================")
    print("TEST FILE:", name)
    print("Test rows:", len(y_test))
    print("Macro-F1:", round(macro_f1, 4))
    print("MCC:", round(mcc, 4))
    print("BENIGN recall:", round(benign_recall, 4))
    print("ATTACK recall:", round(attack_recall, 4))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(cm)
    print(classification_report(
        y_test,
        pred,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        zero_division=0,
    ))

    results.append({
        "test_file": name,
        "test_rows": len(y_test),
        "benign_rows": int((y_test == 0).sum()),
        "attack_rows": int((y_test == 1).sum()),
        "macro_f1": macro_f1,
        "mcc": mcc,
        "benign_recall": benign_recall,
        "attack_recall": attack_recall,
        "true_benign_pred_benign": int(cm[0, 0]),
        "true_benign_pred_attack": int(cm[0, 1]),
        "true_attack_pred_benign": int(cm[1, 0]),
        "true_attack_pred_attack": int(cm[1, 1]),
    })

    del X_test, y_test, pred
    gc.collect()

output = OUT_DIR / "rf_per_test_file_metrics.csv"
pd.DataFrame(results).to_csv(output, index=False)
print("\nPer-file results saved to:", output.resolve())
