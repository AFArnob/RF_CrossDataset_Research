"""Cross-dataset Random Forest experiment: CIC-IDS2017 -> CSE-CIC-IDS2018.

The model is trained only on CIC-IDS2017. CSE-CIC-IDS2018 is used only as an
external test set. This script streams CSV files in chunks to avoid loading the
entire 2018 dataset into RAM.

Expected project layout:
D:\\RF_CrossDataset_Research\\
  data\\CIC-IDS2017\\*.csv
  data for research\\CSE-CIC-IDS2018\\*.csv
  results\\tables\\feature_mapping_candidates.csv

Run this script from the project's existing virtual environment.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
import joblib


# ----------------------------- Configuration -----------------------------
ROOT = Path(r"D:\RF_CrossDataset_Research")
# Your screenshots show both `data` and `data for research`. We detect the
# dataset folders from several likely locations so the script works with either layout.
CIC17_DIR_CANDIDATES = [
    ROOT / "data" / "CIC-IDS2017",
    ROOT / "data" / "CICIDS2017",
    ROOT / "data for research" / "CIC-IDS2017",
    ROOT / "data for research" / "CICIDS2017",
]
CIC18_DIR_CANDIDATES = [
    ROOT / "data for research" / "CSE-CIC-IDS2018",
    ROOT / "data" / "CSE-CIC-IDS2018",
    ROOT / "CSE-CIC-IDS2018",
]
MAPPING_CSV_CANDIDATES = [
    ROOT / "results" / "tables" / "feature_mapping_candidates.csv",
    ROOT / "results" / "feature_mapping_candidates.csv",
]
OUTPUT_DIR = ROOT / "results" / "cross_dataset"

CHUNK_ROWS = 100_000
MAX_TRAIN_ROWS_PER_CLASS = 200_000
RANDOM_SEED = 42
N_ESTIMATORS = 120
MIN_SAMPLES_LEAF = 2
N_JOBS = -1

# Never use these identifiers as model features. Destination port is retained
# if present as a CIC-IDS2017 feature; source IPs/ports, flow IDs and timestamps
# are excluded because they are identifiers or dataset-specific metadata.
EXCLUDED_FEATURE_NAMES = {
    "label", "flow id", "src ip", "dst ip", "source ip", "destination ip",
    "src port", "source port", "timestamp", "unnamed: 0",
}


def resolve_dataset_dir(candidates: List[Path], expected_name: str, root: Path) -> Path:
    """Resolve a dataset folder from explicit candidates, then search project subfolders."""
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.csv")):
            return candidate
    wanted = {norm_name(expected_name), norm_name(expected_name.replace("-", ""))}
    # Search only likely data areas, avoiding virtual environments and result folders.
    search_roots = [root / "data", root / "data for research"]
    for search_root in search_roots:
        if not search_root.is_dir():
            continue
        for folder in search_root.rglob("*"):
            if not folder.is_dir():
                continue
            if norm_name(folder.name) in wanted and any(folder.glob("*.csv")):
                return folder
    candidates_text = "\n".join(f"  - {p}" for p in candidates)
    raise FileNotFoundError(
        f"Could not find CSV folder for {expected_name}. Checked:\n{candidates_text}\n"
        "Confirm the folder name and that it contains CSV files."
    )


def resolve_mapping_csv() -> Path:
    for candidate in MAPPING_CSV_CANDIDATES:
        if candidate.is_file():
            return candidate
    results_root = ROOT / "results"
    if results_root.is_dir():
        matches = list(results_root.rglob("feature_mapping_candidates.csv"))
        if matches:
            return matches[0]
    expected = "\n".join(f"  - {p}" for p in MAPPING_CSV_CANDIDATES)
    raise FileNotFoundError(
        "Feature mapping CSV not found. Run audit_feature_mapping.py first. Expected one of:\n"
        + expected
    )


def clean_name(value: object) -> str:
    return str(value).replace("\ufeff", "").strip()


def norm_name(value: object) -> str:
    return re.sub(r"\s+", " ", clean_name(value)).casefold()


def read_header(path: Path) -> List[str]:
    try:
        return list(pd.read_csv(path, nrows=0, encoding="utf-8-sig", encoding_errors="replace").columns)
    except Exception as exc:
        raise RuntimeError(f"Could not read CSV header: {path}\n{exc}") from exc


def index_header(path: Path) -> Tuple[List[str], Dict[str, str]]:
    raw_cols = read_header(path)
    cleaned_to_raw: Dict[str, str] = {}
    for raw in raw_cols:
        key = norm_name(raw)
        if key in cleaned_to_raw:
            raise RuntimeError(
                f"Ambiguous duplicate headers after trimming in {path.name}: "
                f"{cleaned_to_raw[key]!r} and {raw!r}"
            )
        cleaned_to_raw[key] = raw
    return raw_cols, cleaned_to_raw


def locate_label_column(header_map: Dict[str, str], path: Path) -> str:
    matches = [raw for key, raw in header_map.items() if key == "label"]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one Label column in {path.name}; found {matches}")
    return matches[0]


def discover_cic17_features(train_files: List[Path]) -> List[str]:
    """Get canonical feature names from the first 2017 CSV and drop duplicate .1 columns."""
    _, header_map = index_header(train_files[0])
    label_raw = locate_label_column(header_map, train_files[0])
    names = [clean_name(raw) for raw in read_header(train_files[0]) if norm_name(raw) != norm_name(label_raw)]
    present = {norm_name(x) for x in names}
    features: List[str] = []
    for name in names:
        key = norm_name(name)
        if key in EXCLUDED_FEATURE_NAMES:
            continue
        # CIC-IDS2017 sometimes has a duplicated "Fwd Header Length.1" column.
        # If its base column is also present, do not treat the duplicate as a feature.
        if name.endswith(".1") and norm_name(name[:-2]) in present:
            continue
        if name not in features:
            features.append(name)
    if not features:
        raise RuntimeError("No candidate features found in the CIC-IDS2017 headers.")
    return features


def load_feature_mapping(features: List[str]) -> Dict[str, str]:
    """Load source->target aliases from the report; add identity mappings when names match."""
    mapping_path = resolve_mapping_csv()
    print(f"Using feature mapping CSV: {mapping_path}")
    mapping_df = pd.read_csv(mapping_path, encoding="utf-8-sig")
    column_lookup = {norm_name(c): c for c in mapping_df.columns}
    src_col = column_lookup.get("cic17_feature")
    dst_col = column_lookup.get("matched_cic18_names")
    if src_col is None or dst_col is None:
        raise RuntimeError(
            "The mapping CSV must contain columns named 'cic17_feature' and "
            "'matched_cic18_names'. Found: " + ", ".join(map(str, mapping_df.columns))
        )

    aliases: Dict[str, str] = {}
    for _, row in mapping_df.iterrows():
        src_value = row.get(src_col)
        dst_value = row.get(dst_col)
        if pd.isna(src_value) or pd.isna(dst_value):
            continue
        src = clean_name(src_value)
        dst = clean_name(dst_value)
        if not src or not dst or norm_name(src) in {"nan", "none"} or norm_name(dst) in {"nan", "none"}:
            continue
        src_key = norm_name(src)
        if src_key in aliases and norm_name(aliases[src_key]) != norm_name(dst):
            raise RuntimeError(f"Conflicting mappings for {src!r}: {aliases[src_key]!r} and {dst!r}")
        aliases[src_key] = dst

    resolved: Dict[str, str] = {}
    for feature in features:
        dest = aliases.get(norm_name(feature), feature)  # exact-name identity fallback
        if norm_name(dest) in EXCLUDED_FEATURE_NAMES:
            raise RuntimeError(f"Refusing to use identifier/label as feature: {feature!r} -> {dest!r}")
        resolved[feature] = dest
    return resolved


def validate_schemas(
    train_files: List[Path], test_files: List[Path], features: List[str], mapping: Dict[str, str]
) -> Tuple[Dict[Path, Tuple[Dict[str, str], str]], Dict[Path, Tuple[Dict[str, str], str]]]:
    train_info: Dict[Path, Tuple[Dict[str, str], str]] = {}
    test_info: Dict[Path, Tuple[Dict[str, str], str]] = {}
    errors: List[str] = []

    print("\n[1/4] Validating CIC-IDS2017 training headers...")
    for path in train_files:
        _, hmap = index_header(path)
        label_raw = locate_label_column(hmap, path)
        missing = [f for f in features if norm_name(f) not in hmap]
        if missing:
            errors.append(f"CIC-IDS2017 {path.name}: missing feature(s): {missing[:12]}")
        train_info[path] = (hmap, label_raw)
        print(f"  {path.name}: {len(features) - len(missing)}/{len(features)} features found")

    print("\n[2/4] Validating CSE-CIC-IDS2018 test headers...")
    for path in test_files:
        _, hmap = index_header(path)
        label_raw = locate_label_column(hmap, path)
        missing = [f"{f} -> {mapping[f]}" for f in features if norm_name(mapping[f]) not in hmap]
        if missing:
            errors.append(f"CSE-CIC-IDS2018 {path.name}: missing mapped feature(s): {missing[:12]}")
        test_info[path] = (hmap, label_raw)
        print(f"  {path.name}: {len(features) - len(missing)}/{len(features)} mapped features found")

    if errors:
        details = "\n".join("  - " + e for e in errors[:25])
        raise RuntimeError(
            "Feature/header validation failed. Do not run the experiment until mappings are fixed.\n" + details
        )
    print(f"\nSchema validation passed for {len(train_files)} CIC-IDS2017 and {len(test_files)} CIC-IDS2018 files.")
    return train_info, test_info


def labels_to_binary(label_series: pd.Series) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = label_series.astype("string").str.strip()
    lower = labels.str.lower()
    valid = labels.notna() & lower.ne("") & lower.ne("label") & lower.ne("nan")
    # BENIGN/Benign are class 0; all other valid dataset labels are class 1 (ATTACK).
    y = (lower.loc[valid] != "benign").to_numpy(dtype=np.uint8)
    return valid.to_numpy(dtype=bool), y, labels.loc[valid].astype(str).to_numpy()


def numeric_matrix(frame: pd.DataFrame, ordered_raw_columns: List[str], canonical_features: List[str]) -> np.ndarray:
    X_df = frame.loc[:, ordered_raw_columns].copy()
    X_df.columns = canonical_features
    for col in canonical_features:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce")
    X_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    with np.errstate(over="ignore", invalid="ignore"):
        X = X_df.to_numpy(dtype=np.float32, na_value=np.nan)
    X[~np.isfinite(X)] = np.nan
    return X


class ClassReservoir:
    """Uniform fixed-size reservoir sampling in batches, maintained separately per class."""
    def __init__(self, cap: int, seed: int, n_features: int):
        self.cap = cap
        self.rng = np.random.default_rng(seed)
        self.seen = {0: 0, 1: 0}
        self.data: Dict[int, np.ndarray] = {
            0: np.empty((0, n_features), dtype=np.float32),
            1: np.empty((0, n_features), dtype=np.float32),
        }

    def update(self, cls: int, batch: np.ndarray) -> None:
        m = int(batch.shape[0])
        if m == 0:
            return
        old_seen = self.seen[cls]
        old_reservoir = self.data[cls]
        new_seen = old_seen + m
        target_size = min(self.cap, new_seen)
        n_from_old = int(self.rng.hypergeometric(old_seen, m, target_size))
        n_from_new = target_size - n_from_old

        if n_from_old:
            keep_old_idx = self.rng.choice(old_reservoir.shape[0], size=n_from_old, replace=False)
            selected_old = old_reservoir[keep_old_idx]
        else:
            selected_old = np.empty((0, batch.shape[1]), dtype=np.float32)

        if n_from_new:
            keep_new_idx = self.rng.choice(m, size=n_from_new, replace=False)
            selected_new = batch[keep_new_idx]
        else:
            selected_new = np.empty((0, batch.shape[1]), dtype=np.float32)

        self.data[cls] = np.concatenate((selected_old, selected_new), axis=0)
        self.seen[cls] = new_seen


def load_train_reservoir(
    train_files: List[Path],
    train_info: Dict[Path, Tuple[Dict[str, str], str]],
    features: List[str],
) -> ClassReservoir:
    sampler = ClassReservoir(MAX_TRAIN_ROWS_PER_CLASS, RANDOM_SEED, len(features))
    print("\n[3/4] Reading CIC-IDS2017 in chunks and selecting a balanced training sample...")

    for file_idx, path in enumerate(train_files, start=1):
        hmap, label_raw = train_info[path]
        raw_features = [hmap[norm_name(f)] for f in features]
        usecols = list(dict.fromkeys(raw_features + [label_raw]))
        file_valid = 0
        file_skipped = 0
        chunk_num = 0
        print(f"  Training source {file_idx}/{len(train_files)}: {path.name}")
        reader = pd.read_csv(
            path, usecols=usecols, chunksize=CHUNK_ROWS, low_memory=False,
            encoding="utf-8-sig", encoding_errors="replace"
        )
        for chunk in reader:
            chunk_num += 1
            valid, y, _ = labels_to_binary(chunk[label_raw])
            file_valid += int(valid.sum())
            file_skipped += int((~valid).sum())
            if not valid.any():
                continue
            X = numeric_matrix(chunk.loc[valid], raw_features, features)
            for cls in (0, 1):
                mask = y == cls
                if mask.any():
                    sampler.update(cls, X[mask])
        print(f"    valid rows: {file_valid:,}; skipped header/blank labels: {file_skipped:,}; chunks: {chunk_num}")

    for cls, name in ((0, "BENIGN"), (1, "ATTACK")):
        print(f"  {name}: sampled {len(sampler.data[cls]):,} rows from {sampler.seen[cls]:,} valid rows")
        if len(sampler.data[cls]) == 0:
            raise RuntimeError(f"No training rows found for class {name} in CIC-IDS2017.")
    if len(sampler.data[0]) < 1000 or len(sampler.data[1]) < 1000:
        raise RuntimeError("Too few training rows for one class; check source CSV labels and file paths.")
    return sampler


def metrics_from_cm(cm: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    def div(a: float, b: float) -> float:
        return float(a / b) if b else 0.0

    precision_benign = div(tn, tn + fn)
    recall_benign = div(tn, tn + fp)
    f1_benign = div(2 * precision_benign * recall_benign, precision_benign + recall_benign)
    precision_attack = div(tp, tp + fp)
    recall_attack = div(tp, tp + fn)
    f1_attack = div(2 * precision_attack * recall_attack, precision_attack + recall_attack)
    mcc_den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = ((tp * tn - fp * fn) / math.sqrt(mcc_den)) if mcc_den else 0.0
    total = tn + fp + fn + tp
    return {
        "rows_evaluated": int(total),
        "accuracy": div(tn + tp, total),
        "macro_f1": (f1_benign + f1_attack) / 2,
        "balanced_accuracy": (recall_benign + recall_attack) / 2,
        "mcc": float(mcc),
        "benign_precision": precision_benign,
        "benign_recall": recall_benign,
        "benign_f1": f1_benign,
        "attack_precision": precision_attack,
        "attack_recall": recall_attack,
        "attack_f1": f1_attack,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def evaluate_test_file(
    path: Path,
    hmap: Dict[str, str],
    label_raw: str,
    feature_names: List[str],
    mapping: Dict[str, str],
    keep_mask: np.ndarray,
    imputer: SimpleImputer,
    model: RandomForestClassifier,
) -> Tuple[np.ndarray, int, int, Counter, int]:
    raw_features = [hmap[norm_name(mapping[f])] for f in feature_names]
    usecols = list(dict.fromkeys(raw_features + [label_raw]))
    cm = np.zeros((2, 2), dtype=np.int64)
    valid_total = 0
    skipped_total = 0
    label_counts: Counter = Counter()
    chunk_num = 0

    print(f"  Testing: {path.name}")
    reader = pd.read_csv(
        path, usecols=usecols, chunksize=CHUNK_ROWS, low_memory=False,
        encoding="utf-8-sig", encoding_errors="replace"
    )
    for chunk in reader:
        chunk_num += 1
        valid, y, original_labels = labels_to_binary(chunk[label_raw])
        skipped_total += int((~valid).sum())
        if not valid.any():
            continue
        label_counts.update(original_labels.tolist())
        X = numeric_matrix(chunk.loc[valid], raw_features, feature_names)
        X = X[:, keep_mask]
        X_imp = imputer.transform(X)
        predictions = model.predict(X_imp).astype(np.uint8)
        cm += confusion_matrix(y, predictions, labels=[0, 1])
        valid_total += int(len(y))
        if chunk_num % 10 == 0:
            print(f"    processed {valid_total:,} labelled rows so far...")

    print(f"    finished: {valid_total:,} valid rows; skipped {skipped_total:,} header/blank-label rows")
    return cm, valid_total, skipped_total, label_counts, chunk_num


def main() -> int:
    start = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not ROOT.is_dir():
        raise FileNotFoundError(f"Project root not found: {ROOT}")
    CIC17_DIR = resolve_dataset_dir(CIC17_DIR_CANDIDATES, "CIC-IDS2017", ROOT)
    CIC18_DIR = resolve_dataset_dir(CIC18_DIR_CANDIDATES, "CSE-CIC-IDS2018", ROOT)
    print(f"Detected CIC-IDS2017 folder: {CIC17_DIR}")
    print(f"Detected CSE-CIC-IDS2018 folder: {CIC18_DIR}")

    train_files = sorted(CIC17_DIR.glob("*.csv"))
    test_files = sorted(CIC18_DIR.glob("*.csv"))
    if not train_files:
        raise FileNotFoundError(f"No CSV files found in {CIC17_DIR}")
    if not test_files:
        raise FileNotFoundError(f"No CSV files found in {CIC18_DIR}")

    print("CROSS-DATASET EXPERIMENT: TRAIN CIC-IDS2017 -> TEST CSE-CIC-IDS2018")
    print(f"CIC-IDS2017 files: {len(train_files)}")
    print(f"CSE-CIC-IDS2018 files: {len(test_files)}")
    print(f"Output folder: {OUTPUT_DIR}")

    features = discover_cic17_features(train_files)
    mapping = load_feature_mapping(features)
    train_info, test_info = validate_schemas(train_files, test_files, features, mapping)
    print(f"\nResolved numeric candidate features: {len(features)}")

    # Write the exact source-to-target mapping used by the experiment for auditability.
    mapping_used = pd.DataFrame({
        "cic17_feature": features,
        "cic18_feature": [mapping[f] for f in features],
    })
    mapping_used.to_csv(OUTPUT_DIR / "feature_mapping_used.csv", index=False, encoding="utf-8-sig")

    checkpoint_path = OUTPUT_DIR / "rf_cic17_cross_dataset_model.joblib"
    train_summary_path = OUTPUT_DIR / "training_sample_summary.csv"
    feature_selection_path = OUTPUT_DIR / "model_feature_selection.csv"
    model = None
    imputer = None
    keep_mask = None
    kept_features = None
    training_sample_size = None

    # If the previous run already trained and saved the model before failing in
    # metric calculation, reuse it instead of repeating the expensive training.
    if checkpoint_path.is_file() and train_summary_path.is_file() and feature_selection_path.is_file():
        try:
            selection_df = pd.read_csv(feature_selection_path, encoding="utf-8-sig")
            if list(selection_df["feature"].astype(str)) != features:
                raise ValueError("Saved feature-selection file does not match current feature order")
            cached_keep_mask = selection_df["used_in_model"].astype(bool).to_numpy()
            cached_kept_features = [f for f, keep in zip(features, cached_keep_mask) if keep]
            cached_bundle = joblib.load(checkpoint_path)
            expected_mapping = {f: mapping[f] for f in cached_kept_features}
            if list(cached_bundle.get("source_features", [])) != cached_kept_features:
                raise ValueError("Saved model feature order does not match feature-selection report")
            if cached_bundle.get("source_to_cic18_features") != expected_mapping:
                raise ValueError("Saved model feature mapping does not match current mapping CSV")
            cached_summary = pd.read_csv(train_summary_path, encoding="utf-8-sig")
            cached_training_size = int(cached_summary["sampled_rows_used"].sum())
            if cached_training_size < 1 or not cached_kept_features:
                raise ValueError("Saved training summary or feature list is empty")
            model = cached_bundle["model"]
            imputer = cached_bundle["imputer"]
            keep_mask = cached_keep_mask
            kept_features = cached_kept_features
            training_sample_size = cached_training_size
            print("\n[3/4] Found a compatible saved CIC-IDS2017 model; skipping retraining.")
            print(f"  loaded model: {checkpoint_path}")
            print(f"  training rows recorded: {training_sample_size:,}")
            print(f"  features used: {len(kept_features)}")
        except Exception as cache_error:
            print(f"\nSaved model could not be reused ({cache_error}); retraining from CIC-IDS2017.")
            model = None

    if model is None:
        sampler = load_train_reservoir(train_files, train_info, features)
        X_train = np.concatenate((sampler.data[0], sampler.data[1]), axis=0)
        y_train = np.concatenate((np.zeros(len(sampler.data[0]), dtype=np.uint8),
                                  np.ones(len(sampler.data[1]), dtype=np.uint8)))
        # Shuffle once with the fixed seed, preserving labels and reproducibility.
        shuffle_rng = np.random.default_rng(RANDOM_SEED)
        order = shuffle_rng.permutation(len(y_train))
        X_train, y_train = X_train[order], y_train[order]

        # Any feature entirely missing in the sampled training data cannot be learned.
        keep_mask = ~np.isnan(X_train).all(axis=0)
        dropped_features = [f for f, keep in zip(features, keep_mask) if not keep]
        kept_features = [f for f, keep in zip(features, keep_mask) if keep]
        if not kept_features:
            raise RuntimeError("All candidate features were missing/non-numeric in the training sample.")
        X_train = X_train[:, keep_mask]

        # Fit imputation only on CIC-IDS2017. The 2018 test set never contributes to preprocessing.
        imputer = SimpleImputer(strategy="median")
        X_train_imp = imputer.fit_transform(X_train)

        print("\nFitting the Random Forest on CIC-IDS2017 only...")
        print(f"  training rows: {len(y_train):,} ({int((y_train == 0).sum()):,} BENIGN; {int((y_train == 1).sum()):,} ATTACK)")
        print(f"  features used: {len(kept_features)}; all-missing features dropped: {len(dropped_features)}")
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_features="sqrt",
            min_samples_leaf=MIN_SAMPLES_LEAF,
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED,
            n_jobs=N_JOBS,
        )
        model.fit(X_train_imp, y_train)
        training_sample_size = len(y_train)

        # Save reproducible artifacts before evaluation, enabling retry without retraining.
        joblib.dump({
            "model": model,
            "imputer": imputer,
            "source_features": kept_features,
            "source_to_cic18_features": {f: mapping[f] for f in kept_features},
            "random_seed": RANDOM_SEED,
            "max_train_rows_per_class": MAX_TRAIN_ROWS_PER_CLASS,
        }, checkpoint_path)

        train_summary = pd.DataFrame([
            {"class": "BENIGN", "valid_rows_seen_in_cic17": sampler.seen[0], "sampled_rows_used": len(sampler.data[0])},
            {"class": "ATTACK", "valid_rows_seen_in_cic17": sampler.seen[1], "sampled_rows_used": len(sampler.data[1])},
        ])
        train_summary.to_csv(train_summary_path, index=False, encoding="utf-8-sig")
        pd.DataFrame({"feature": features, "used_in_model": keep_mask}).to_csv(
            feature_selection_path, index=False, encoding="utf-8-sig"
        )

    print("\n[4/4] Evaluating on every valid labelled row in CSE-CIC-IDS2018 (streamed by chunk)...")
    overall_cm = np.zeros((2, 2), dtype=np.int64)
    per_file_rows = []
    all_label_counts: List[dict] = []
    for i, path in enumerate(test_files, start=1):
        hmap, label_raw = test_info[path]
        print(f"\nTest file {i}/{len(test_files)}")
        cm, valid_total, skipped, label_counts, chunks = evaluate_test_file(
            path, hmap, label_raw, features, mapping, keep_mask, imputer, model
        )
        overall_cm += cm
        row = {"file": path.name, **metrics_from_cm(cm), "skipped_header_or_blank_label_rows": skipped, "chunks_read": chunks}
        per_file_rows.append(row)
        for label, count in label_counts.items():
            all_label_counts.append({"file": path.name, "original_label": label, "rows": int(count)})

    overall_metrics = {"scope": "ALL_CSE_CIC_IDS2018_FILES", **metrics_from_cm(overall_cm)}
    overall_metrics["skipped_header_or_blank_label_rows"] = int(sum(r["skipped_header_or_blank_label_rows"] for r in per_file_rows))
    overall_metrics["features_available"] = len(features)
    overall_metrics["features_used"] = len(kept_features)
    overall_metrics["training_sample_size"] = training_sample_size

    pd.DataFrame([overall_metrics]).to_csv(OUTPUT_DIR / "overall_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_file_rows).to_csv(OUTPUT_DIR / "per_file_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_label_counts).sort_values(["file", "original_label"]).to_csv(
        OUTPUT_DIR / "test_label_counts_by_file.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        overall_cm,
        index=["true_BENIGN", "true_ATTACK"],
        columns=["pred_BENIGN", "pred_ATTACK"],
    ).to_csv(OUTPUT_DIR / "overall_confusion_matrix.csv", encoding="utf-8-sig")

    config = {
        "task": "binary classification: BENIGN vs ATTACK",
        "training_dataset": "CIC-IDS2017 only",
        "external_test_dataset": "CSE-CIC-IDS2018 only; no tuning on test data",
        "training_files": [p.name for p in train_files],
        "test_files": [p.name for p in test_files],
        "feature_count_before_all_missing_drop": len(features),
        "feature_count_used": len(kept_features),
        "dropped_all_missing_features": dropped_features,
        "chunk_rows": CHUNK_ROWS,
        "max_train_rows_per_class": MAX_TRAIN_ROWS_PER_CLASS,
        "random_seed": RANDOM_SEED,
        "random_forest": {
            "n_estimators": N_ESTIMATORS,
            "max_features": "sqrt",
            "min_samples_leaf": MIN_SAMPLES_LEAF,
            "class_weight": "balanced_subsample",
            "n_jobs": N_JOBS,
        },
        "caveat": "Cross-dataset benchmark transfer; dataset/source differences may affect results. Feature-name matching alone does not prove perfect semantic equivalence.",
    }
    (OUTPUT_DIR / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("\n================ OVERALL EXTERNAL-TEST RESULTS ================")
    for key, value in overall_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")
    print("\nOverall confusion matrix (rows=true, columns=predicted):")
    print(pd.DataFrame(overall_cm, index=["true BENIGN", "true ATTACK"], columns=["pred BENIGN", "pred ATTACK"]))
    print("\nResults saved to:")
    print(f"  {OUTPUT_DIR}")
    print("Files: overall_metrics.csv, per_file_metrics.csv, overall_confusion_matrix.csv,")
    print("       test_label_counts_by_file.csv, feature_mapping_used.csv, training_sample_summary.csv,")
    print("       model_feature_selection.csv, experiment_config.json, rf_cic17_cross_dataset_model.joblib")
    print(f"Elapsed time: {(time.time() - start) / 60:.1f} minutes")
    print("\nInterpretation note: do not tune model parameters against these CIC-IDS2018 test results;")
    print("treat them as external-test results for the stated configuration.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user. Partial results may exist, but overall files may be incomplete.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
