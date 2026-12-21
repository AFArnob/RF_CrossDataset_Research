"""Finalize already-completed CIC-IDS2017 -> CSE-CIC-IDS2018 results.

Use this only if cross_dataset_evaluation.py processed all 10 CIC-IDS2018 files,
then crashed while creating experiment_config.json because `dropped_features`
was undefined. This script reads the CSV reports already written by that run and
creates the missing config without reprocessing the large datasets.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\RF_CrossDataset_Research")
OUT = ROOT / "results" / "cross_dataset"
TABLES = ROOT / "results" / "tables"

required = [
    OUT / "overall_metrics.csv",
    OUT / "per_file_metrics.csv",
    OUT / "overall_confusion_matrix.csv",
    OUT / "test_label_counts_by_file.csv",
    OUT / "feature_mapping_used.csv",
    OUT / "training_sample_summary.csv",
    OUT / "model_feature_selection.csv",
]
missing = [str(p) for p in required if not p.is_file()]
if missing:
    print("Cannot finalize yet. These expected output files are missing:")
    print("\n".join("  - " + p for p in missing))
    print("The main evaluation may need to be run again with the corrected script.")
    raise SystemExit(1)

overall_df = pd.read_csv(OUT / "overall_metrics.csv", encoding="utf-8-sig")
per_file_df = pd.read_csv(OUT / "per_file_metrics.csv", encoding="utf-8-sig")
cm_df = pd.read_csv(OUT / "overall_confusion_matrix.csv", index_col=0, encoding="utf-8-sig")
map_df = pd.read_csv(OUT / "feature_mapping_used.csv", encoding="utf-8-sig")
summary_df = pd.read_csv(OUT / "training_sample_summary.csv", encoding="utf-8-sig")
selection_df = pd.read_csv(OUT / "model_feature_selection.csv", encoding="utf-8-sig")

if len(overall_df) != 1:
    raise SystemExit(f"Expected exactly one overall metrics row; found {len(overall_df)}.")
if len(per_file_df) != 10:
    raise SystemExit(
        f"Expected results for 10 CIC-IDS2018 files, but found {len(per_file_df)}. "
        "Not writing a final config because results may be incomplete."
    )
if "rows_evaluated" not in per_file_df.columns or "rows_evaluated" not in overall_df.columns:
    raise SystemExit("Metrics CSV is missing rows_evaluated; cannot verify run completeness.")

sum_rows = int(pd.to_numeric(per_file_df["rows_evaluated"], errors="coerce").fillna(0).sum())
overall_rows = int(pd.to_numeric(overall_df.loc[0, "rows_evaluated"], errors="coerce"))
cm_total = int(pd.to_numeric(cm_df.stack(), errors="coerce").fillna(0).sum())
if sum_rows != overall_rows or overall_rows != cm_total:
    raise SystemExit(
        "Saved outputs do not agree on evaluated row totals: "
        f"per-file sum={sum_rows:,}, overall={overall_rows:,}, confusion-matrix sum={cm_total:,}. "
        "Not writing config until checked."
    )

if "used_in_model" not in selection_df.columns or "feature" not in selection_df.columns:
    raise SystemExit("model_feature_selection.csv is missing required columns.")
used = selection_df["used_in_model"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
dropped_features = selection_df.loc[~used, "feature"].astype(str).tolist()
kept_count = int(used.sum())
train_rows = int(pd.to_numeric(summary_df["sampled_rows_used"], errors="coerce").fillna(0).sum())

# Derive file lists from the reports and the user's project folders.
cic17_dir = ROOT / "data" / "CIC-IDS2017"
if not cic17_dir.is_dir():
    cic17_dir = ROOT / "data for research" / "CIC-IDS2017"
train_files = sorted(p.name for p in cic17_dir.glob("*.csv")) if cic17_dir.is_dir() else []
test_files = per_file_df["file"].astype(str).tolist() if "file" in per_file_df.columns else []

config = {
    "task": "binary classification: BENIGN vs ATTACK",
    "training_dataset": "CIC-IDS2017 only",
    "external_test_dataset": "CSE-CIC-IDS2018 only; no tuning on test data",
    "training_files": train_files,
    "test_files": test_files,
    "feature_count_before_all_missing_drop": int(len(map_df)),
    "feature_count_used": kept_count,
    "dropped_all_missing_features": dropped_features,
    "chunk_rows": 100000,
    "max_train_rows_per_class": 200000,
    "random_seed": 42,
    "random_forest": {
        "n_estimators": 120,
        "max_features": "sqrt",
        "min_samples_leaf": 2,
        "class_weight": "balanced_subsample",
        "n_jobs": -1,
    },
    "training_sample_size": train_rows,
    "evaluated_test_rows": overall_rows,
    "caveat": (
        "Cross-dataset benchmark transfer; dataset/source differences may affect results. "
        "Feature-name matching alone does not prove perfect semantic equivalence."
    ),
    "note": "Finalized from existing evaluation CSVs after the main script completed all test files."
}
(OUT / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

print("Saved experiment_config.json without rerunning the evaluation.")
print(f"Test files evaluated: {len(per_file_df)}")
print(f"Total labelled rows evaluated: {overall_rows:,}")
print(f"Training rows recorded: {train_rows:,}")
print(f"Features used: {kept_count}/{len(map_df)}")
print("\nOVERALL METRICS")
for key, value in overall_df.iloc[0].to_dict().items():
    if isinstance(value, float):
        print(f"{key}: {value:.6f}")
    else:
        print(f"{key}: {value}")
print("\nPER-FILE RESULTS")
cols = [c for c in ["file", "rows_evaluated", "macro_f1", "mcc", "balanced_accuracy", "attack_precision", "attack_recall"] if c in per_file_df.columns]
print(per_file_df[cols].to_string(index=False))
print(f"\nAll results are in: {OUT}")
