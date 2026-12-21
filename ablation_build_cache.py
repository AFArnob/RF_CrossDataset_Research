"""Stage A of the ablation_v1 plan: build and VERIFY a cache of the CSE-CIC-IDS2018 test data.

WHY
    The frozen experiment parsed ~16.2 million CSV rows once. The planned ablations
    (EXPERIMENT_PLAN_v1.md) need many model evaluations. Parsing the CSVs again for each
    one would be slow and error-prone. This script parses CIC18 ONCE, using the SAME
    functions as cross_dataset_evaluation.py (header handling, label rule, numeric
    conversion), and stores:
        cic18_X_float32.npy   (rows x 77, raw values, NaN where invalid; NOT imputed)
        cic18_y.npy           (0 = BENIGN, 1 = ATTACK)
        cic18_file_id.npy     (index into the sorted list of test files)
        cic18_label_id.npy    (index into the original-label list)
        cache_meta.json, cache_verification.csv

SAFETY
    * CIC18 labels are used only to build the cache and to verify it. No model is trained.
    * The cache is verified against the FROZEN results (row counts, per-file benign/attack
      counts, per-original-label counts, and exact confusion matrices for two files using
      the frozen model). It prints PASS or FAIL.
    * Writes only into results\\ablation_v1\\cache\\. Refuses to overwrite.
    * Needs about 5 GB of free disk space.

USAGE (PowerShell, from the project root)
    & ".\\.venv\\Scripts\\python.exe" ".\\ablation_build_cache.py"
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"D:\RF_CrossDataset_Research")
CIC18_DIR = ROOT / "data for research" / "CSE-CIC-IDS2018"
FROZEN = ROOT / "results" / "cross_dataset"
OUT = ROOT / "results" / "ablation_v1" / "cache"
FILES = {
    "X": OUT / "cic18_X_float32.npy",
    "y": OUT / "cic18_y.npy",
    "fid": OUT / "cic18_file_id.npy",
    "lid": OUT / "cic18_label_id.npy",
    "meta": OUT / "cache_meta.json",
    "verif": OUT / "cache_verification.csv",
}
VERIFY_CM_FILES = ["Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",
                   "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv"]
ENC = "utf-8-sig"


def load_original_module():
    candidates = [ROOT / "src" / "src" / "cross_dataset_evaluation.py"]
    candidates += sorted((ROOT / "src").rglob("cross_dataset_evaluation.py")) if (ROOT / "src").is_dir() else []
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("ced_original", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # defines functions/constants only; main() is not run
            print(f"Using original parsing code: {path}")
            return mod
    raise FileNotFoundError("cross_dataset_evaluation.py not found under " + str(ROOT / "src"))


def numeric_matrix(frame: pd.DataFrame, ordered_raw_columns: list, canonical_features: list) -> np.ndarray:
    """Same arithmetic as ced.numeric_matrix (to_numeric, +/-inf -> NaN, float32, non-finite -> NaN).

    The only difference is an explicit writable copy at the end: some pandas versions return a
    read-only array from to_numpy(), which makes the in-place NaN assignment fail.
    """
    X_df = frame.loc[:, ordered_raw_columns].copy()
    X_df.columns = canonical_features
    for col in canonical_features:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce")
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        X = np.array(X_df.to_numpy(dtype=np.float32, na_value=np.nan), dtype=np.float32, copy=True)
    X[~np.isfinite(X)] = np.nan
    return X


def sha256_array_file(path: Path, block: int = 1 << 26) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    t0 = time.time()
    print("ABLATION STAGE A: build + verify CIC18 cache (no model training)")
    if any(p.exists() for p in FILES.values()):
        raise SystemExit(f"Refusing to overwrite existing cache files in {OUT}")
    ced = load_original_module()

    # ---- frozen reference material -------------------------------------------------
    mapping_df = pd.read_csv(FROZEN / "feature_mapping_used.csv", encoding=ENC)
    features = mapping_df["cic17_feature"].astype(str).tolist()
    mapping = dict(zip(mapping_df["cic17_feature"].astype(str), mapping_df["cic18_feature"].astype(str)))
    sel = pd.read_csv(FROZEN / "model_feature_selection.csv", encoding=ENC)
    if sel["feature"].astype(str).tolist() != features:
        raise SystemExit("Feature order in model_feature_selection.csv differs from feature_mapping_used.csv")
    keep_mask = sel["used_in_model"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
    overall = pd.read_csv(FROZEN / "overall_metrics.csv", encoding=ENC).iloc[0]
    per_file = pd.read_csv(FROZEN / "per_file_metrics.csv", encoding=ENC).set_index("file")
    frozen_labels = pd.read_csv(FROZEN / "test_label_counts_by_file.csv", encoding=ENC)
    total_rows = int(overall["rows_evaluated"])
    bundle = joblib.load(FROZEN / "rf_cic17_cross_dataset_model.joblib")
    kept = [f for f, k in zip(features, keep_mask) if k]
    if list(bundle["source_features"]) != kept:
        raise SystemExit("Frozen model feature list does not match the feature selection file")
    print(f"Frozen reference: {len(features)} features, {total_rows:,} expected rows")

    files = sorted(CIC18_DIR.glob("*.csv"))
    if {p.name for p in files} != set(per_file.index):
        raise SystemExit("CIC18 CSV files on disk do not match the frozen per_file_metrics.csv file list")
    info = {}
    for path in files:
        _, hmap = ced.index_header(path)
        label_raw = ced.locate_label_column(hmap, path)
        missing = [f for f in features if ced.norm_name(mapping[f]) not in hmap]
        if missing:
            raise SystemExit(f"{path.name}: mapped features missing: {missing[:5]}")
        info[path] = (hmap, label_raw)

    # ---- build the cache -----------------------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    X_mm = np.lib.format.open_memmap(FILES["X"], mode="w+", dtype=np.float32, shape=(total_rows, len(features)))
    y_all = np.zeros(total_rows, dtype=np.uint8)
    fid_all = np.zeros(total_rows, dtype=np.uint8)
    lid_all = np.zeros(total_rows, dtype=np.uint8)
    label_names: list[str] = []
    label_index: dict[str, int] = {}
    offsets = {}
    off = 0
    for fi, path in enumerate(files):
        hmap, label_raw = info[path]
        raw_features = [hmap[ced.norm_name(mapping[f])] for f in features]
        usecols = list(dict.fromkeys(raw_features + [label_raw]))
        start = off
        skipped = 0
        print(f"[{fi + 1}/{len(files)}] {path.name}")
        for chunk in pd.read_csv(path, usecols=usecols, chunksize=ced.CHUNK_ROWS, low_memory=False,
                                 encoding=ENC, encoding_errors="replace"):
            valid, y, original = ced.labels_to_binary(chunk[label_raw])
            skipped += int((~valid).sum())
            m = int(valid.sum())
            if m == 0:
                continue
            if off + m > total_rows:
                raise SystemExit("More valid rows than the frozen total: the data on disk differs from the frozen run")
            X = numeric_matrix(chunk.loc[valid], raw_features, features)
            X_mm[off:off + m] = X
            y_all[off:off + m] = y
            fid_all[off:off + m] = fi
            ids = []
            for name in original.tolist():
                if name not in label_index:
                    label_index[name] = len(label_names)
                    label_names.append(name)
                ids.append(label_index[name])
            lid_all[off:off + m] = np.asarray(ids, dtype=np.uint8)
            off += m
        offsets[path.name] = (start, off, skipped)
        print(f"    rows kept: {off - start:,}; skipped header/blank labels: {skipped}; elapsed {(time.time() - t0) / 60:.1f} min")
    X_mm.flush()
    del X_mm
    if off != total_rows:
        raise SystemExit(f"Row count mismatch: cache has {off:,} rows, frozen run had {total_rows:,}. Cache NOT trusted.")
    np.save(FILES["y"], y_all)
    np.save(FILES["fid"], fid_all)
    np.save(FILES["lid"], lid_all)
    print("Computing SHA256 of the feature cache ...")
    x_hash = sha256_array_file(FILES["X"])

    # ---- verification against the frozen results -----------------------------------
    print("\nVERIFYING cache against frozen results")
    rows = []
    ok_all = True
    for fi, path in enumerate(files):
        s, e, skipped = offsets[path.name]
        yy = y_all[s:e]
        fr = per_file.loc[path.name]
        checks = {
            "rows": (e - s, int(fr["rows_evaluated"])),
            "benign_rows": (int((yy == 0).sum()), int(fr["tn"] + fr["fp"])),
            "attack_rows": (int((yy == 1).sum()), int(fr["fn"] + fr["tp"])),
            "skipped_rows": (skipped, int(fr["skipped_header_or_blank_label_rows"])),
        }
        for name, (got, exp) in checks.items():
            ok = got == exp
            ok_all &= ok
            rows.append({"file": path.name, "check": name, "cache": got, "frozen": exp, "pass": ok})
        lab = frozen_labels[frozen_labels["file"] == path.name].set_index("original_label")["rows"]
        got_counts = pd.Series(lid_all[s:e]).map(dict(enumerate(label_names))).value_counts()
        for name in sorted(set(lab.index) | set(got_counts.index)):
            got, exp = int(got_counts.get(name, 0)), int(lab.get(name, 0))
            ok = got == exp
            ok_all &= ok
            rows.append({"file": path.name, "check": f"label_count[{name}]", "cache": got, "frozen": exp, "pass": ok})

    model, imputer = bundle["model"], bundle["imputer"]
    X_ro = np.load(FILES["X"], mmap_mode="r")
    for name in VERIFY_CM_FILES:
        s, e, _ = offsets[name]
        pred = np.zeros(e - s, dtype=np.uint8)
        for a in range(s, e, 200_000):
            b = min(a + 200_000, e)
            Xi = imputer.transform(np.asarray(X_ro[a:b])[:, keep_mask])
            pred[a - s:b - s] = model.predict(Xi)
        yy = y_all[s:e]
        got = (int(((yy == 0) & (pred == 0)).sum()), int(((yy == 0) & (pred == 1)).sum()),
               int(((yy == 1) & (pred == 0)).sum()), int(((yy == 1) & (pred == 1)).sum()))
        fr = per_file.loc[name]
        exp = (int(fr["tn"]), int(fr["fp"]), int(fr["fn"]), int(fr["tp"]))
        ok = got == exp
        ok_all &= ok
        rows.append({"file": name, "check": "confusion_matrix_tn_fp_fn_tp_with_frozen_model",
                     "cache": str(got), "frozen": str(exp), "pass": ok})
    pd.DataFrame(rows).to_csv(FILES["verif"], index=False, encoding=ENC)

    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": total_rows, "features": features, "feature_order_source": "feature_mapping_used.csv",
        "test_files": [p.name for p in files], "label_names": label_names,
        "x_sha256": x_hash, "values": "raw float32, NaN where non-numeric or non-finite; NOT imputed",
        "verification_passed": bool(ok_all),
    }
    FILES["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    n_fail = sum(1 for r in rows if not r["pass"])
    print(f"Checks run: {len(rows)}; failed: {n_fail}")
    print("CACHE VERIFICATION:", "PASS" if ok_all else "FAIL (do not use this cache; send me cache_verification.csv)")
    print(f"Elapsed: {(time.time() - t0) / 60:.1f} min. Cache folder: {OUT}")
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
