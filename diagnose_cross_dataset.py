"""Diagnostic audit for CIC-IDS2017 -> CSE-CIC-IDS2018 feature distribution shift.

This script does NOT train, tune, or modify the model. It reads every CSV in chunks,
collects a reproducible sample across all chunks, maps the 77 shared candidate features,
and writes feature-distribution / invalid-value reports.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import ks_2samp
except Exception:
    ks_2samp = None

ROOT = Path(r"D:\RF_CrossDataset_Research")
CIC17_DIR = ROOT / "data" / "CIC-IDS2017"
CIC18_DIR = ROOT / "data for research" / "CSE-CIC-IDS2018"
MAPPING_CSV = ROOT / "results" / "cross_dataset" / "feature_mapping_used.csv"
MAPPING_FALLBACK_CSV = ROOT / "results" / "tables" / "feature_mapping_candidates.csv"
OUT_DIR = ROOT / "results" / "cross_dataset" / "diagnostics"
CHUNK_ROWS = 100_000
SAMPLE_PER_CHUNK = 500
RANDOM_SEED = 42
LABEL_CANDIDATES = {"label", "class", " Label"}


def clean_name(x: object) -> str:
    return str(x).replace("\ufeff", "").strip()


def find_label_col(columns) -> str:
    for col in columns:
        if clean_name(col).casefold() == "label":
            return col
    raise ValueError(f"Could not find a Label column. Header columns: {list(columns)[:12]}")


def valid_class(label: object) -> str | None:
    if pd.isna(label):
        return None
    text = str(label).strip()
    if not text or text.casefold() == "label":
        return None
    return "BENIGN" if text.casefold() == "benign" else "ATTACK"


def discover_csvs(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")
    files = sorted(p for p in folder.glob("*.csv") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No CSV files found in: {folder}")
    return files


def read_headers(path: Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0, encoding_errors="replace").columns)


def collect_sample(files: list[Path], mapping: pd.DataFrame, dataset: str,
                   feature_col: str, sample_per_chunk: int) -> tuple[pd.DataFrame, list[dict]]:
    """Sample from each chunk, keeping class labels and canonical CIC17 feature names."""
    canonical = mapping["cic17_feature"].tolist()
    source_names = mapping[feature_col].tolist()
    wanted_by_clean = {clean_name(name) for name in source_names}
    all_samples: list[pd.DataFrame] = []
    file_reports: list[dict] = []
    rng_seed = RANDOM_SEED

    for file_index, path in enumerate(files, start=1):
        print(f"[{dataset}] {file_index}/{len(files)} sampling: {path.name}")
        headers = read_headers(path)
        clean_to_original = {clean_name(h): h for h in headers}
        label_original = find_label_col(headers)
        missing = sorted(wanted_by_clean - set(clean_to_original.keys()))
        if missing:
            raise ValueError(
                f"{path.name} is missing {len(missing)} mapped features. Examples: {missing[:8]}"
            )
        raw_use = {clean_to_original[n] for n in wanted_by_clean}
        raw_use.add(label_original)
        file_sampled = 0
        file_valid = 0
        file_skipped = 0
        chunks = 0
        for chunk in pd.read_csv(
            path,
            usecols=lambda c: clean_name(c) in {clean_name(x) for x in raw_use},
            chunksize=CHUNK_ROWS,
            low_memory=False,
            encoding_errors="replace",
        ):
            chunks += 1
            # Normalize column labels, then rename dataset-specific columns to canonical CIC17 names.
            chunk.columns = [clean_name(c) for c in chunk.columns]
            label_name = clean_name(label_original)
            chunk["__raw_class"] = chunk[label_name].map(valid_class)
            valid = chunk.loc[chunk["__raw_class"].notna()].copy()
            file_valid += len(valid)
            file_skipped += len(chunk) - len(valid)
            if valid.empty:
                continue
            n = min(sample_per_chunk, len(valid))
            sampled = valid.sample(n=n, random_state=rng_seed + chunks + file_index)
            rename = {clean_name(src): clean_name(dst) for src, dst in zip(source_names, canonical)}
            # Selecting in mapping order maintains consistent feature identity.
            selected = sampled[[clean_name(x) for x in source_names] + ["__raw_class"]].copy()
            selected.rename(columns=rename, inplace=True)
            selected.rename(columns={"__raw_class": "class"}, inplace=True)
            selected["dataset"] = dataset
            selected["source_file"] = path.name
            all_samples.append(selected)
            file_sampled += len(selected)
        file_reports.append({
            "dataset": dataset,
            "file": path.name,
            "chunks_read": chunks,
            "valid_labelled_rows_scanned": file_valid,
            "header_or_blank_label_rows_skipped": file_skipped,
            "sample_rows_retained": file_sampled,
        })
    if not all_samples:
        raise RuntimeError(f"No valid samples collected for {dataset}")
    result = pd.concat(all_samples, ignore_index=True)
    # Explicitly coerce each mapped feature to numeric; nonnumeric entries become NaN and are reported.
    for feature in canonical:
        result[feature] = pd.to_numeric(result[feature], errors="coerce")
    return result, file_reports


def summarize(data: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for dataset in sorted(data["dataset"].unique()):
        for cls in ["BENIGN", "ATTACK"]:
            sub = data[(data["dataset"] == dataset) & (data["class"] == cls)]
            for feat in features:
                s = pd.to_numeric(sub[feat], errors="coerce").replace([np.inf, -np.inf], np.nan)
                nonmissing = s.dropna()
                if len(nonmissing):
                    q01, q50, q99 = nonmissing.quantile([0.01, 0.50, 0.99]).tolist()
                    mean = float(nonmissing.mean())
                    std = float(nonmissing.std()) if len(nonmissing) > 1 else 0.0
                    minv, maxv = float(nonmissing.min()), float(nonmissing.max())
                    zero_pct = float((nonmissing == 0).mean() * 100)
                else:
                    q01 = q50 = q99 = mean = std = minv = maxv = np.nan
                    zero_pct = np.nan
                rows.append({
                    "dataset": dataset,
                    "class": cls,
                    "feature_cic17_name": feat,
                    "sample_rows_in_class": len(sub),
                    "missing_or_non_numeric_pct": float(s.isna().mean() * 100) if len(s) else np.nan,
                    "zero_pct_of_finite_values": zero_pct,
                    "mean": mean,
                    "std": std,
                    "min": minv,
                    "p01": q01,
                    "median_p50": q50,
                    "p99": q99,
                    "max": maxv,
                })
    return pd.DataFrame(rows)


def compare_shift(data: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for cls in ["BENIGN", "ATTACK"]:
        tr = data[(data["dataset"] == "CIC-IDS2017_train_sample") & (data["class"] == cls)]
        te = data[(data["dataset"] == "CSE-CIC-IDS2018_test_sample") & (data["class"] == cls)]
        for feat in features:
            a = pd.to_numeric(tr[feat], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(te[feat], errors="coerce").to_numpy(dtype=float)
            a = a[np.isfinite(a)]
            b = b[np.isfinite(b)]
            stat, pval = (np.nan, np.nan)
            if ks_2samp is not None and len(a) >= 20 and len(b) >= 20:
                res = ks_2samp(a, b, alternative="two-sided", method="auto")
                stat, pval = float(res.statistic), float(res.pvalue)
            def quant(x, q):
                return float(np.quantile(x, q)) if len(x) else np.nan
            med_a, med_b = quant(a, .5), quant(b, .5)
            p01_a, p01_b = quant(a, .01), quant(b, .01)
            p99_a, p99_b = quant(a, .99), quant(b, .99)
            rows.append({
                "class": cls,
                "feature_cic17_name": feat,
                "train_finite_n": len(a),
                "test_finite_n": len(b),
                "train_median": med_a,
                "test_median": med_b,
                "median_abs_difference": abs(med_a - med_b) if np.isfinite(med_a) and np.isfinite(med_b) else np.nan,
                "train_p01": p01_a,
                "test_p01": p01_b,
                "train_p99": p99_a,
                "test_p99": p99_b,
                "ks_statistic": stat,
                "ks_pvalue": pval,
                "interpretation_note": "KS near 1 suggests strong sampled distribution difference; inspect units/semantics before concluding cause",
            })
    out = pd.DataFrame(rows)
    if not out.empty and "ks_statistic" in out:
        out.sort_values(["class", "ks_statistic"], ascending=[True, False], inplace=True, na_position="last")
    return out


def main() -> None:
    print("CROSS-DATASET DIAGNOSTIC AUDIT (no model training or tuning)")
    print(f"Project root: {ROOT}")
    # Prefer the final mapping actually used by the completed evaluation.
    # The candidates audit CSV has a different schema and should only be a fallback.
    if MAPPING_CSV.is_file():
        mapping_path = MAPPING_CSV
    elif MAPPING_FALLBACK_CSV.is_file():
        mapping_path = MAPPING_FALLBACK_CSV
    else:
        raise FileNotFoundError(
            "Feature mapping CSV not found. Expected either:\n"
            f"  {MAPPING_CSV}\n  {MAPPING_FALLBACK_CSV}"
        )

    mapping_raw = pd.read_csv(mapping_path)
    print(f"Using feature mapping CSV: {mapping_path}")
    columns = set(mapping_raw.columns)
    if {"cic17_feature", "cic18_feature"}.issubset(columns):
        mapping = mapping_raw[["cic17_feature", "cic18_feature"]].copy()
    elif {"cic17_feature", "matched_cic18_names"}.issubset(columns):
        # In the candidates file, matched_cic18_names records the resolved
        # target column names; candidate_cic18_names may contain alternatives.
        mapping = mapping_raw[["cic17_feature", "matched_cic18_names"]].rename(
            columns={"matched_cic18_names": "cic18_feature"}
        )
    else:
        raise ValueError(
            "Mapping CSV needs either ['cic17_feature', 'cic18_feature'] or "
            "['cic17_feature', 'matched_cic18_names']; found "
            f"{list(mapping_raw.columns)}"
        )

    mapping = mapping.dropna(subset=["cic17_feature", "cic18_feature"]).copy()
    mapping["cic17_feature"] = mapping["cic17_feature"].map(clean_name)
    mapping["cic18_feature"] = mapping["cic18_feature"].map(clean_name)
    mapping = mapping[(mapping["cic17_feature"] != "") & (mapping["cic18_feature"] != "")]
    mapping = mapping.drop_duplicates()
    if mapping.empty:
        raise ValueError("Mapping file has no valid feature rows")
    print(f"Mapped candidate features: {len(mapping)}")

    train_files = discover_csvs(CIC17_DIR)
    test_files = discover_csvs(CIC18_DIR)
    print(f"CIC-IDS2017 CSV files: {len(train_files)}")
    print(f"CSE-CIC-IDS2018 CSV files: {len(test_files)}")
    train, train_file_reports = collect_sample(train_files, mapping, "CIC-IDS2017_train_sample", "cic17_feature", SAMPLE_PER_CHUNK)
    test, test_file_reports = collect_sample(test_files, mapping, "CSE-CIC-IDS2018_test_sample", "cic18_feature", SAMPLE_PER_CHUNK)
    sample = pd.concat([train, test], ignore_index=True)
    features = mapping["cic17_feature"].tolist()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    label_counts = sample.groupby(["dataset", "class"], dropna=False).size().rename("sample_rows").reset_index()
    label_counts.to_csv(OUT_DIR / "sample_class_counts.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(train_file_reports + test_file_reports).to_csv(OUT_DIR / "sample_collection_by_file.csv", index=False, encoding="utf-8-sig")
    summaries = summarize(sample, features)
    summaries.to_csv(OUT_DIR / "feature_distribution_summary.csv", index=False, encoding="utf-8-sig")
    shifts = compare_shift(sample, features)
    shifts.to_csv(OUT_DIR / "feature_shift_by_class.csv", index=False, encoding="utf-8-sig")
    mapping.to_csv(OUT_DIR / "mapping_used_by_diagnostic.csv", index=False, encoding="utf-8-sig")

    print("\nSAMPLED CLASS COUNTS (not full dataset counts)")
    print(label_counts.to_string(index=False))
    print("\nTOP 15 SHIFTED FEATURES BY CLASS")
    if not shifts.empty:
        for cls in ["BENIGN", "ATTACK"]:
            print(f"\n{cls}:")
            cols = ["feature_cic17_name", "train_finite_n", "test_finite_n", "train_median", "test_median", "ks_statistic"]
            print(shifts[shifts["class"] == cls][cols].head(15).to_string(index=False))
    if ks_2samp is None:
        print("\nWARNING: scipy unavailable; KS statistics were not calculated. Install scipy in this venv if needed.")
    print(f"\nReports saved to: {OUT_DIR}")
    print("Use the results to investigate feature/data shift; do not treat correlation or KS statistics as proof of causation.")


if __name__ == "__main__":
    main()
