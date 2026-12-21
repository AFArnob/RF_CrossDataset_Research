"""Confirmatory external check on CIC-DDoS2019 (day 03-11), as frozen in EXPERIMENT_PLAN_CIC19_v1.md.

WHAT IT DOES
    Applies the FROZEN primary model (results\\cross_dataset\\rf_cic17_cross_dataset_model.joblib,
    E0, seed 42, trained on CIC-IDS2017 only) to every valid labelled row of the 7 CIC-DDoS2019
    03-11 CSV files, once. No training, no tuning, no threshold selection, no feature removal.
    Preprocessing reuses the original cross_dataset_evaluation.py functions (same label rule,
    header/blank-label rows skipped, non-numeric and infinite values -> missing -> CIC17 medians).

GUARDS
    * Refuses to run unless EXPERIMENT_PLAN_CIC19_v1.md has the frozen SHA256.
    * Refuses to run unless the frozen model's feature list matches the frozen feature selection.
    * Never overwrites: writes to results\\cic_ddos2019_eval_v1\\ (via a temporary _incomplete folder).

USAGE (PowerShell, from the project root)
    & ".\\.venv\\Scripts\\python.exe" ".\\cic19_confirmatory_eval.py"
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score

FROZEN_PLAN_SHA256 = "FD0A308F0DE04DD94923A6159C0863816BD20FC626D415CDA2B27403DE53668F"
PLAN_NAME = "EXPERIMENT_PLAN_CIC19_v1.md"
EXPECTED_FILES = ["LDAP.csv", "MSSQL.csv", "NetBIOS.csv", "Portmap.csv", "Syn.csv", "UDP.csv", "UDPLag.csv"]
ENC = "utf-8-sig"
QS = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
PRED_CHUNK = 250_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest().upper()


def load_original_module(root: Path):
    candidates = [root / "src" / "src" / "cross_dataset_evaluation.py"]
    if (root / "src").is_dir():
        candidates += sorted((root / "src").rglob("cross_dataset_evaluation.py"))
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("ced_original", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            print(f"Using original preprocessing code: {path}")
            return mod
    raise SystemExit("cross_dataset_evaluation.py not found under src")


def numeric_matrix(frame, ordered_raw_columns, canonical_features):
    """Same arithmetic as the original numeric_matrix, plus an explicit writable copy."""
    X_df = frame.loc[:, ordered_raw_columns].copy()
    X_df.columns = canonical_features
    for col in canonical_features:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce")
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        X = np.array(X_df.to_numpy(dtype=np.float32, na_value=np.nan), dtype=np.float32, copy=True)
    X[~np.isfinite(X)] = np.nan
    return X


def quantiles(x: np.ndarray) -> dict:
    if len(x) == 0:
        return {}
    return {f"p{int(q * 100):02d}": float(v) for q, v in zip(QS, np.quantile(x, QS))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\RF_CrossDataset_Research")
    ap.add_argument("--dir", default=None, help="folder with the 7 CIC-DDoS2019 03-11 CSV files")
    a = ap.parse_args(argv)
    root = Path(a.root)
    data_dir = Path(a.dir) if a.dir else root / "data for research" / "CIC-DDoS2019" / "03-11"
    t0 = time.time()
    print("CIC-DDoS2019 CONFIRMATORY CHECK (frozen CIC17 model, no tuning)")

    # ---- guard 1: frozen plan ------------------------------------------------------
    plan = root / PLAN_NAME
    if not plan.is_file():
        raise SystemExit(f"{PLAN_NAME} not found in {root}")
    plan_hash = sha256_file(plan)
    if plan_hash != FROZEN_PLAN_SHA256:
        raise SystemExit(f"Plan hash {plan_hash} differs from the frozen hash. Refusing to run.")
    print("Plan hash matches the frozen pre-registration.")

    # ---- output folder -------------------------------------------------------------
    out = root / "results" / "cic_ddos2019_eval_v1"
    tmp = root / "results" / "_incomplete_cic_ddos2019_eval_v1"
    if out.exists():
        raise SystemExit(f"Refusing to overwrite existing results: {out}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    # ---- guard 2: frozen model -----------------------------------------------------
    frozen = root / "results" / "cross_dataset"
    model_path = frozen / "rf_cic17_cross_dataset_model.joblib"
    mapping = pd.read_csv(frozen / "feature_mapping_used.csv", encoding=ENC)
    features = mapping["cic17_feature"].astype(str).str.strip().tolist()
    sel = pd.read_csv(frozen / "model_feature_selection.csv", encoding=ENC)
    if sel["feature"].astype(str).str.strip().tolist() != features:
        raise SystemExit("Feature order in model_feature_selection.csv differs from feature_mapping_used.csv")
    keep = sel["used_in_model"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bundle = joblib.load(model_path)
    kept = [f for f, k in zip(features, keep) if k]
    if list(bundle["source_features"]) != kept:
        raise SystemExit("Frozen model feature list does not match the frozen feature selection")
    model, imputer = bundle["model"], bundle["imputer"]
    if list(model.classes_) != [0, 1]:
        raise SystemExit(f"Unexpected model classes: {model.classes_}")
    model_hash = sha256_file(model_path)
    print(f"Frozen model loaded: {len(kept)} features; SHA256 {model_hash[:16]}...")

    # ---- files and headers ---------------------------------------------------------
    ced = load_original_module(root)
    files = sorted(p for p in data_dir.glob("*.csv") if p.is_file())
    names = sorted(p.name for p in files)
    if names != sorted(EXPECTED_FILES):
        raise SystemExit(f"Expected exactly {EXPECTED_FILES} in {data_dir}; found {names}")
    info = {}
    for p in files:
        _, hmap = ced.index_header(p)
        label_raw = ced.locate_label_column(hmap, p)
        missing = [f for f in features if ced.norm_name(f) not in hmap]
        if missing:
            raise SystemExit(f"{p.name}: model features missing under CIC17 names: {missing[:8]}")
        info[p] = (hmap, label_raw)

    # ---- stream, predict -----------------------------------------------------------
    i_aps, i_lf, i_lb = features.index("Average Packet Size"), features.index("Total Length of Fwd Packets"), features.index("Total Length of Bwd Packets")
    i_pf, i_pb = features.index("Total Fwd Packets"), features.index("Total Backward Packets")
    ys, ps, fids, lids, ratios = [], [], [], [], []
    label_names: list[str] = []
    label_index: dict[str, int] = {}
    file_rows = []
    for fi, p in enumerate(files):
        hmap, label_raw = info[p]
        raw = [hmap[ced.norm_name(f)] for f in features]
        usecols = list(dict.fromkeys(raw + [label_raw]))
        n_valid = skipped = 0
        print(f"[{fi + 1}/{len(files)}] {p.name}")
        for chunk in pd.read_csv(p, usecols=usecols, chunksize=ced.CHUNK_ROWS, low_memory=False,
                                 encoding=ENC, encoding_errors="replace"):
            valid, y, original = ced.labels_to_binary(chunk[label_raw])
            skipped += int((~valid).sum())
            if not valid.any():
                continue
            X = numeric_matrix(chunk.loc[valid], raw, features)
            # label-free definition descriptor (raw values, before imputation)
            pk = X[:, i_pf] + X[:, i_pb]
            by = X[:, i_lf] + X[:, i_lb]
            ok = np.isfinite(X[:, i_aps]) & np.isfinite(pk) & np.isfinite(by) & (pk > 0) & (by > 0)
            ratios.append((X[ok, i_aps] / (by[ok] / pk[ok])).astype(np.float32))
            Xi = imputer.transform(X[:, keep])
            p1 = np.empty(len(y), dtype=np.float32)
            for s in range(0, len(y), PRED_CHUNK):
                p1[s:s + PRED_CHUNK] = model.predict_proba(Xi[s:s + PRED_CHUNK])[:, 1]
            ids = []
            for name in original.tolist():
                if name not in label_index:
                    label_index[name] = len(label_names)
                    label_names.append(name)
                ids.append(label_index[name])
            ys.append(y.astype(np.uint8))
            ps.append(p1)
            fids.append(np.full(len(y), fi, dtype=np.uint8))
            lids.append(np.asarray(ids, dtype=np.uint8))
            n_valid += len(y)
        file_rows.append({"file": p.name, "valid_rows": n_valid, "skipped_header_or_blank_label_rows": skipped})
        print(f"    valid rows {n_valid:,}; skipped {skipped}; elapsed {(time.time() - t0) / 60:.1f} min")

    y = np.concatenate(ys); p1 = np.concatenate(ps); fid = np.concatenate(fids); lid = np.concatenate(lids)
    del ys, ps, fids, lids
    ratio = np.concatenate(ratios)
    # Same tie rule as model.predict: class 1 only if p1 > p0, i.e. p1 > 0.5 (to float precision).
    pred = (p1 > 1 - p1).astype(np.uint8)
    benign_scores = p1[y == 0]
    print(f"Total valid rows {len(y):,}; BENIGN {int((y == 0).sum()):,}; ATTACK {int((y == 1).sum()):,}")

    def cm_of(mask=None):
        yy, pp = (y, pred) if mask is None else (y[mask], pred[mask])
        return np.array([[np.sum((yy == 0) & (pp == 0)), np.sum((yy == 0) & (pp == 1))],
                         [np.sum((yy == 1) & (pp == 0)), np.sum((yy == 1) & (pp == 1))]], dtype=np.int64)

    cm = cm_of()
    overall = ced.metrics_from_cm(cm)
    overall["roc_auc"] = float(roc_auc_score(y, p1))
    overall["benign_rows"] = int((y == 0).sum())
    overall["attack_rows"] = int((y == 1).sum())
    overall["attack_prevalence"] = float((y == 1).mean())

    per_file = []
    for fi, p in enumerate(files):
        m = fid == fi
        r = {"file": p.name, **ced.metrics_from_cm(cm_of(m))}
        r["roc_auc"] = float(roc_auc_score(y[m], p1[m])) if len(np.unique(y[m])) == 2 else np.nan
        per_file.append(r)

    per_label = []
    for li, name in enumerate(label_names):
        m = lid == li
        s = p1[m]
        is_attack = bool(y[m][0] == 1)
        r = {"original_label": name, "is_attack": is_attack, "rows": int(m.sum()),
             "share_predicted_attack": float(pred[m].mean()), **quantiles(s)}
        if is_attack:
            yy = np.concatenate((np.zeros(len(benign_scores), np.uint8), np.ones(len(s), np.uint8)))
            r["roc_auc_vs_all_benign"] = float(roc_auc_score(yy, np.concatenate((benign_scores, s))))
            r["attack_recall_at_0.5"] = r["share_predicted_attack"]
        else:
            r["benign_recall_at_0.5"] = 1.0 - r["share_predicted_attack"]
        per_label.append(r)
    pl = pd.DataFrame(per_label)

    # ---- pre-registered hypotheses -------------------------------------------------
    att = pl[pl.is_attack]
    h2_count = int(((att["roc_auc_vs_all_benign"] >= 0.90) & (att["attack_recall_at_0.5"] <= 0.10)).sum())
    hyp = {
        "H1_benign_recall_ge_0.99": {"value": overall["benign_recall"], "supported": bool(overall["benign_recall"] >= 0.99)},
        "H2_labels_auc_ge_0.90_and_recall_le_0.10": {"count": h2_count, "of": int(len(att)),
                                                      "supported": bool(h2_count >= 4)},
        "H3_pooled_attack_recall_lt_0.50": {"value": overall["attack_recall"], "supported": bool(overall["attack_recall"] < 0.50)},
    }
    descriptor = {"median_AveragePacketSize_over_bytes_per_packet": float(np.median(ratio)) if len(ratio) else None,
                  "rows_used": int(len(ratio)), "reference_cic17": 1.125, "reference_cic18": 1.000,
                  "note": "label-free, no model; references from early-row samples in the semantic audit"}

    # ---- cross-check with the label-only audit, if present -------------------------
    audit_check = None
    inv_path = root / "results" / "cic_ddos2019_audit_v1" / "files_inventory.csv"
    if inv_path.is_file():
        inv = pd.read_csv(inv_path, encoding=ENC).set_index("file")
        rows = []
        for r in per_file:
            if r["file"] in inv.index:
                b, at = int(r["tn"] + r["fp"]), int(r["fn"] + r["tp"])
                rows.append({"file": r["file"], "benign_eval": b, "benign_audit": int(inv.loc[r["file"], "benign_rows"]),
                             "attack_eval": at, "attack_audit": int(inv.loc[r["file"], "attack_rows"])})
        ac = pd.DataFrame(rows)
        ac["match"] = (ac.benign_eval == ac.benign_audit) & (ac.attack_eval == ac.attack_audit)
        ac.to_csv(tmp / "row_count_check_vs_audit.csv", index=False, encoding=ENC)
        audit_check = bool(ac["match"].all())

    # ---- write ---------------------------------------------------------------------
    pd.DataFrame([overall]).to_csv(tmp / "overall_metrics.csv", index=False, encoding=ENC)
    pd.DataFrame(cm, index=["true_BENIGN", "true_ATTACK"], columns=["pred_BENIGN", "pred_ATTACK"]).to_csv(
        tmp / "overall_confusion_matrix.csv", encoding=ENC)
    pd.DataFrame(per_file).merge(pd.DataFrame(file_rows), on="file").to_csv(tmp / "per_file_metrics.csv", index=False, encoding=ENC)
    pl.to_csv(tmp / "per_label_metrics.csv", index=False, encoding=ENC)
    np.save(tmp / "proba_attack_float32.npy", p1)
    np.save(tmp / "y_uint8.npy", y)
    np.save(tmp / "file_id_uint8.npy", fid)
    np.save(tmp / "label_id_uint8.npy", lid)
    config = {
        "plan_file": PLAN_NAME, "plan_sha256": plan_hash, "model_file": str(model_path), "model_sha256": model_hash,
        "status_class": "confirmatory external check (pre-registered); secondary to the CIC17->CIC18 study",
        "data_dir": str(data_dir), "files": [p.name for p in files], "label_names": label_names,
        "n_features": len(kept), "decision_rule": "argmax of predicted probabilities (threshold 0.5)",
        "hypotheses": hyp, "definition_descriptor": descriptor, "row_counts_match_audit": audit_check,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__},
        "elapsed_minutes": round((time.time() - t0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (tmp / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    tmp.rename(out)

    # ---- print ---------------------------------------------------------------------
    pd.set_option("display.width", 220)
    print("\nOVERALL (threshold 0.5)")
    for k in ["rows_evaluated", "benign_rows", "attack_rows", "benign_recall", "attack_recall",
              "balanced_accuracy", "roc_auc", "macro_f1", "mcc"]:
        v = overall[k]
        print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v:.6f}")
    print(f"  confusion matrix [[TN, FP], [FN, TP]]: {cm.tolist()}")
    print("  (Macro-F1 and MCC depend strongly on the 99.7% attack prevalence; not comparable with CIC18.)")
    print("\nPER LABEL")
    cols = ["original_label", "rows", "share_predicted_attack", "roc_auc_vs_all_benign", "p50", "p95"]
    print(pl[cols].round(4).to_string(index=False))
    print("\nPRE-REGISTERED HYPOTHESES")
    for k, v in hyp.items():
        print(f"  {k}: {'SUPPORTED' if v['supported'] else 'NOT SUPPORTED'}  {json.dumps({x: y for x, y in v.items() if x != 'supported'})}")
    print(f"\nLabel-free descriptor: median Average Packet Size / (bytes per packet) = {descriptor['median_AveragePacketSize_over_bytes_per_packet']}"
          f"  (CIC17 1.125, CIC18 1.000)")
    if audit_check is not None:
        print(f"Row counts match the label-only audit: {audit_check}")
    print(f"\nSaved: {out}\nTotal time: {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
