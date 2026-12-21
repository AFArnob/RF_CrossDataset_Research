
from pathlib import Path
import gc
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score,
    matthews_corrcoef,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline

DATA_DIR = Path("data/CIC-IDS2017")
OUT_DIR = Path("results/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_FILES = {
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
}

CHUNK_SIZE = 50_000

files = sorted(DATA_DIR.glob("*.csv"))
if not files:
    raise FileNotFoundError(f"No CSV files found in {DATA_DIR.resolve()}")

missing = TEST_FILES - {f.name for f in files}
if missing:
    raise FileNotFoundError(f"Missing test files: {sorted(missing)}")

def load_file(file):
    df = pd.read_csv(file, low_memory=False, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype("string").str.strip()
    df = df[df["Label"].notna() & df["Label"].ne("")].copy()

    y = (df["Label"] != "BENIGN").astype("int8")
    X = df.drop(
        columns=["Label", "Fwd Header Length.1"],
        errors="ignore"
    ).apply(pd.to_numeric, errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)
    return X, y

train_parts = []
test_parts = []

for file in files:
    print("Loading:", file.name)
    X_part, y_part = load_file(file)
    part = X_part
    part["target"] = y_part

    if file.name in TEST_FILES:
        test_parts.append(part)
    else:
        train_parts.append(part)

    del X_part, y_part, part
    gc.collect()

train_df = pd.concat(train_parts, ignore_index=True)
test_df = pd.concat(test_parts, ignore_index=True)
del train_parts, test_parts
gc.collect()

# Ensure identical feature columns and order.
feature_cols = [
    c for c in train_df.columns
    if c != "target" and c in test_df.columns
]
if not feature_cols:
    raise ValueError("No common feature columns between train and test.")

X_train = train_df[feature_cols]
y_train = train_df["target"]
X_test = test_df[feature_cols]
y_test = test_df["target"]

print("\nTrain rows:", len(y_train))
print("Test rows:", len(y_test))
print("Features:", len(feature_cols))
print("Train labels:\n", y_train.value_counts().to_dict())
print("Test labels:\n", y_test.value_counts().to_dict())

if y_train.nunique() < 2 or y_test.nunique() < 2:
    raise ValueError("Train and test must each contain both binary classes.")

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )),
])

print("\nTraining Random Forest on six files...")
model.fit(X_train, y_train)

print("\nPredicting held-out Friday files...")
pred = model.predict(X_test)

macro_f1 = f1_score(y_test, pred, average="macro", zero_division=0)
mcc = matthews_corrcoef(y_test, pred)

print("\n=== FILE-BASED EVALUATION ===")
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

report = pd.DataFrame([{
    "experiment": "CIC_IDS2017_train_non_friday_test_friday_ddos_portscan",
    "train_rows": len(y_train),
    "test_rows": len(y_test),
    "features": len(feature_cols),
    "macro_f1": macro_f1,
    "mcc": mcc,
}])

output = OUT_DIR / "rf_file_based_metrics.csv"
report.to_csv(output, index=False)
print("\nMetrics saved to:", output.resolve())

