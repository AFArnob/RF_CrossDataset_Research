"""Validate CIC-IDS2017 -> CSE-CIC-IDS2018 feature-name mapping.

This performs schema/name checks only. It does not train or evaluate a model.
It also inspects whether CIC-IDS2017's possible duplicate Fwd Header Length.1
column agrees with Fwd Header Length in a limited sample.
"""
from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(r"D:\RF_CrossDataset_Research")
CIC17_DIR = ROOT / "data" / "CIC-IDS2017"
CIC18_DIR = ROOT / "data for research" / "CSE-CIC-IDS2018"
MAPPING_PATH = ROOT / "results" / "cross_dataset" / "feature_mapping_used.csv"
OUT_DIR = ROOT / "results" / "cross_dataset" / "diagnostics"
DUPLICATE_SAMPLE_ROWS = 5000

# The exact CSE-CIC-IDS2018 feature names supplied by the user.
EXPECTED_CIC18_FEATURES = [
    "Dst Port", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts",
    "TotLen Fwd Pkts", "TotLen Bwd Pkts", "Fwd Pkt Len Max",
    "Fwd Pkt Len Min", "Fwd Pkt Len Mean", "Fwd Pkt Len Std",
    "Bwd Pkt Len Max", "Bwd Pkt Len Min", "Bwd Pkt Len Mean",
    "Bwd Pkt Len Std", "Flow Byts/s", "Flow Pkts/s", "Flow IAT Mean",
    "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Tot",
    "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Tot", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max",
    "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags",
    "Bwd URG Flags", "Fwd Header Len", "Bwd Header Len", "Fwd Pkts/s",
    "Bwd Pkts/s", "Pkt Len Min", "Pkt Len Max", "Pkt Len Mean",
    "Pkt Len Std", "Pkt Len Var", "FIN Flag Cnt", "SYN Flag Cnt",
    "RST Flag Cnt", "PSH Flag Cnt", "ACK Flag Cnt", "URG Flag Cnt",
    "CWE Flag Count", "ECE Flag Cnt", "Down/Up Ratio", "Pkt Size Avg",
    "Fwd Seg Size Avg", "Bwd Seg Size Avg", "Fwd Byts/b Avg",
    "Fwd Pkts/b Avg", "Fwd Blk Rate Avg", "Bwd Byts/b Avg",
    "Bwd Pkts/b Avg", "Bwd Blk Rate Avg", "Subflow Fwd Pkts",
    "Subflow Fwd Byts", "Subflow Bwd Pkts", "Subflow Bwd Byts",
    "Init Fwd Win Byts", "Init Bwd Win Byts", "Fwd Act Data Pkts",
    "Fwd Seg Size Min", "Active Mean", "Active Std", "Active Max",
    "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]


def clean_name(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).replace("\ufeff", "")).strip()


def list_csvs(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")
    files = sorted(p for p in folder.glob("*.csv") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No CSV files found: {folder}")
    return files


def header(path: Path) -> list[str]:
    return [clean_name(c) for c in pd.read_csv(path, nrows=0, encoding_errors="replace").columns]


def main() -> None:
    print("FEATURE MAPPING VALIDATION (no model training or evaluation)")
    print(f"Project root: {ROOT}")
    if not MAPPING_PATH.is_file():
        raise FileNotFoundError(f"Expected resolved mapping file not found: {MAPPING_PATH}")

    mapping = pd.read_csv(MAPPING_PATH, dtype=str)
    required = {"cic17_feature", "cic18_feature"}
    if not required.issubset(mapping.columns):
        raise ValueError(f"Mapping must contain {sorted(required)}; found {list(mapping.columns)}")
    mapping = mapping[["cic17_feature", "cic18_feature"]].dropna().copy()
    mapping["cic17_feature"] = mapping["cic17_feature"].map(clean_name)
    mapping["cic18_feature"] = mapping["cic18_feature"].map(clean_name)

    print(f"Mapping rows: {len(mapping)}")
    print(f"Unique CIC-IDS2017 names: {mapping['cic17_feature'].nunique()}")
    print(f"Unique CIC-IDS2018 names: {mapping['cic18_feature'].nunique()}")
    print(f"Names unchanged between datasets: {(mapping.cic17_feature == mapping.cic18_feature).sum()}")
    print(f"Names changed/aliased: {(mapping.cic17_feature != mapping.cic18_feature).sum()}")

    errors = []
    if mapping["cic17_feature"].duplicated().any():
        errors.append("Duplicate CIC-IDS2017 source names in mapping")
    if mapping["cic18_feature"].duplicated().any():
        errors.append("Duplicate CIC-IDS2018 target names in mapping")
    expected = set(map(clean_name, EXPECTED_CIC18_FEATURES))
    mapped_targets = set(mapping["cic18_feature"])
    if len(EXPECTED_CIC18_FEATURES) != 77 or len(expected) != 77:
        errors.append(f"Internal expected feature list is not 77 unique names ({len(expected)})")
    missing_in_mapping = sorted(expected - mapped_targets)
    unexpected_in_mapping = sorted(mapped_targets - expected)
    if missing_in_mapping:
        errors.append(f"Expected target names absent from mapping: {missing_in_mapping}")
    if unexpected_in_mapping:
        errors.append(f"Unexpected target names in mapping: {unexpected_in_mapping}")

    train_files = list_csvs(CIC17_DIR)
    test_files = list_csvs(CIC18_DIR)
    print(f"CIC-IDS2017 files found: {len(train_files)}")
    print(f"CSE-CIC-IDS2018 files found: {len(test_files)}")

    rows = []
    source_features = mapping["cic17_feature"].tolist()
    target_features = mapping["cic18_feature"].tolist()

    for dataset, files, wanted in [
        ("CIC-IDS2017", train_files, source_features),
        ("CSE-CIC-IDS2018", test_files, target_features),
    ]:
        for path in files:
            try:
                columns = header(path)
                colset = set(columns)
                missing = sorted(set(wanted) - colset)
                duplicates = sorted({c for c in columns if columns.count(c) > 1 and c in set(wanted)})
                label_present = "Label" in colset or "label" in colset or "Class" in colset
                rows.append({
                    "dataset": dataset,
                    "file": path.name,
                    "mapped_features_expected": len(wanted),
                    "mapped_features_found": len(set(wanted) & colset),
                    "missing_feature_count": len(missing),
                    "missing_features": "; ".join(missing),
                    "mapped_header_duplicates": "; ".join(duplicates),
                    "label_column_found": label_present,
                    "status": "PASS" if not missing and label_present else "CHECK",
                })
            except Exception as exc:
                rows.append({
                    "dataset": dataset, "file": path.name,
                    "mapped_features_expected": len(wanted), "mapped_features_found": 0,
                    "missing_feature_count": len(wanted), "missing_features": "HEADER_READ_ERROR",
                    "mapped_header_duplicates": "", "label_column_found": False,
                    "status": f"ERROR: {exc}",
                })

    header_report = pd.DataFrame(rows)
    print("\nHEADER VALIDATION")
    print(header_report[["dataset", "file", "mapped_features_found", "mapped_features_expected", "label_column_found", "status"]].to_string(index=False))
    bad = header_report[header_report["status"] != "PASS"]
    if not bad.empty:
        errors.append(f"Header validation requires attention for {len(bad)} file(s)")

    # CIC-IDS2017 exports sometimes contain a second column named Fwd Header Length,
    # which pandas displays as Fwd Header Length.1. Check rather than assume it's a duplicate.
    duplicate_rows = []
    print("\nCHECKING POSSIBLE CIC-IDS2017 'Fwd Header Length.1' DUPLICATE")
    for path in train_files:
        cols = header(path)
        has_a = "Fwd Header Length" in cols
        has_b = "Fwd Header Length.1" in cols
        rec = {"file": path.name, "fwd_header_length_present": has_a,
               "fwd_header_length_dot1_present": has_b, "sample_rows_compared": 0,
               "exact_equal_pct": np.nan, "median_original": np.nan,
               "median_dot1": np.nan, "status": "not_both_present"}
        if has_a and has_b:
            try:
                sample = pd.read_csv(
                    path,
                    usecols=lambda c: clean_name(c) in {"Fwd Header Length", "Fwd Header Length.1"},
                    nrows=DUPLICATE_SAMPLE_ROWS,
                    low_memory=False,
                    encoding_errors="replace",
                )
                sample.columns = [clean_name(c) for c in sample.columns]
                a = pd.to_numeric(sample["Fwd Header Length"], errors="coerce")
                b = pd.to_numeric(sample["Fwd Header Length.1"], errors="coerce")
                valid = a.notna() & b.notna() & np.isfinite(a) & np.isfinite(b)
                n = int(valid.sum())
                rec["sample_rows_compared"] = n
                if n:
                    rec["exact_equal_pct"] = float((a[valid].to_numpy() == b[valid].to_numpy()).mean() * 100)
                    rec["median_original"] = float(a[valid].median())
                    rec["median_dot1"] = float(b[valid].median())
                    rec["status"] = "identical_on_sample" if rec["exact_equal_pct"] == 100 else "VALUES_DIFFER_ON_SAMPLE"
                else:
                    rec["status"] = "no_numeric_pairs"
            except Exception as exc:
                rec["status"] = f"ERROR: {exc}"
        duplicate_rows.append(rec)
        print(f"  {path.name}: {rec['status']}; compared={rec['sample_rows_compared']}; equal={rec['exact_equal_pct']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    header_path = OUT_DIR / "feature_mapping_validation_report.csv"
    dup_path = OUT_DIR / "fwd_header_duplicate_check.csv"
    header_report.to_csv(header_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(duplicate_rows).to_csv(dup_path, index=False, encoding="utf-8-sig")

    print(f"\nSaved: {header_path}")
    print(f"Saved: {dup_path}")
    print("\nMAPPING ALIASES (CIC-IDS2017 -> CSE-CIC-IDS2018)")
    changed = mapping[mapping["cic17_feature"] != mapping["cic18_feature"]]
    print(changed.to_string(index=False))

    if errors:
        print("\nVALIDATION STATUS: CHECK REQUIRED")
        for err in errors:
            print(f"- {err}")
    else:
        print("\nVALIDATION STATUS: STRUCTURAL MAPPING CHECK PASSED")
        print("This checks names/headers only; it does not prove identical feature semantics or units.")


if __name__ == "__main__":
    main()
