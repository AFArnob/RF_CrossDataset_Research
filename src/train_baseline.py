
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score,
    matthews_corrcoef,
    classification_report,
    confusion_matrix,
)

DATA_DIR = Path("data/CIC-IDS2017")
OUT_DIR = Path("results/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load the eight CSV files
frames = []

for file in sorted(DATA_DIR.glob("*.csv")):
    print("Loading:", file.name)

    df = pd.read_csv(
        file,
        low_memory=False,
        encoding="utf-8-sig",
    )
    df.columns = df.columns.str.strip()

    if "Label" not in df.columns:
        raise ValueError(f"Missing Label column: {file.name}")

    df["Label"] = df["Label"].astype("string").str.strip()

    # Remove rows with missing labels
    df = df[df["Label"].notna()].copy()

    # Binary target: BENIGN vs ATTACK
    df["target"] = (df["Label"] != "BENIGN").astype("int8")

    # Remove original label and verified duplicate feature
    df = df.drop(
        columns=["Label", "Fwd Header Length.1"],
        errors="ignore",
    )

    frames.append(df)

data = pd.concat(frames, ignore_index=True)
del frames

print("\nCombined shape:", data.shape)
print("Binary label counts:")
print(data["target"].value_counts().rename(index={0: "BENIGN", 1: "ATTACK"}))

y = data.pop("target")

# Convert features to numeric; invalid values become missing
X = data.apply(pd.to_numeric, errors="coerce")
del data

# Replace infinities with missing values
X = X.replace([np.inf, -np.inf], np.nan)

# Remove columns that are entirely missing
all_missing = X.columns[X.isna().all()].tolist()
if all_missing:
    print("Dropping all-missing columns:", all_missing)
    X = X.drop(columns=all_missing)

# Random stratified split for the first baseline only
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

del X, y

# Fit imputation only on training data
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

pred = model.predict(X_test)

macro_f1 = f1_score(
    y_test, pred, average="macro", zero_division=0
)
mcc = matthews_corrcoef(y_test, pred)

print("\n=== RANDOM FOREST BASELINE ===")
print("Macro-F1:", round(macro_f1, 4))
print("MCC:", round(mcc, 4))
print("\nClassification report:")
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
    "experiment": "CIC-IDS2017_random_stratified_baseline",
    "rows_total": len(y_train) + len(y_test),
    "features": X_train.shape[1],
    "train_rows": len(y_train),
    "test_rows": len(y_test),
    "macro_f1": macro_f1,
    "mcc": mcc,
}])

report.to_csv(OUT_DIR / "rf_baseline_metrics.csv", index=False)
print("\nMetrics saved to:", (OUT_DIR / "rf_baseline_metrics.csv").resolve())
 