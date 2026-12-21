"""Stage B of the ablation_v1 plan: train ONE variant/seed on CIC-IDS2017 and evaluate on the CIC18 cache.

USAGE (PowerShell, from the project root)
    & ".\\.venv\\Scripts\\python.exe" ".\\ablation_run.py" --variant E0 --seed 42

VARIANTS (defined in EXPERIMENT_PLAN_v1.md)
    E0 all 77 mapped features
    E1 E0 minus features constant, or exactly duplicated by an earlier feature, in the CIC17 TRAINING sample
    E2 E1 minus Destination Port
    E3 E1 minus Average Packet Size, Packet Length Mean, Packet Length Std, Packet Length Variance
    E4 E1 minus Destination Port minus the four packet-length statistics

GUARDS
    * Refuses to run unless EXPERIMENT_PLAN_v1.md still has the SHA256 recorded when it was frozen.
    * Refuses to run unless the Stage A cache exists and reported PASS.
    * Training data: CIC-IDS2017 only (same balanced reservoir sampler as the frozen run).
      Feature selection for E1 uses the CIC17 training sample only. CIC18 is read only by evaluation.
    * No hyperparameter tuning; decision rule is argmax of predicted probabilities (threshold 0.5).
    * Never overwrites: results go to results\\ablation_v1\\runs\\<variant>_seed<seed>\\ (written to a
      temporary _incomplete_ folder first, then renamed when finished).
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score

FROZEN_PLAN_SHA256 = "ACACF79CA9A1AB98180AEB970C1D854FDD845E0CBB117E52B3A7A1C9DAA89F69"
PLAN_NAME = "EXPERIMENT_PLAN_v1.md"
VARIANTS = ("E0", "E1", "E2", "E3", "E4")
PACKET_LENGTH_GROUP = ["Average Packet Size", "Packet Length Mean", "Packet Length Std", "Packet Length Variance"]
ENC = "utf-8-sig"
NAN_SENTINEL = np.float32(-3.0e38)


def load_original_module(root: Path):
    candidates = [root / "src" / "src" / "cross_dataset_evaluation.py"]
    if (root / "src").is_dir():
        candidates += sorted((root / "src").rglob("cross_dataset_evaluation.py"))
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("ced_original", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("cross_dataset_evaluation.py not found")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest().upper()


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


def get_training_sample(ced, root: Path, features: list[str], seed: int, force_dir: Path):
    """Balanced CIC17 reservoir sample for this seed, cached so all variants of a seed share it."""
    path = force_dir / f"train_seed{seed}.npz"
    if path.exists():
        z = np.load(path)
        print(f"Reusing cached CIC17 training sample: {path}")
        return z["X"], z["y"], {"seen_benign": int(z["seen"][0]), "seen_attack": int(z["seen"][1]), "reused": True}
    train_dir = root / "data" / "CIC-IDS2017"
    train_files = sorted(train_dir.glob("*.csv"))
    if not train_files:
        raise SystemExit(f"No CIC-IDS2017 CSV files in {train_dir}")
    train_info = {}
    for p in train_files:
        _, hmap = ced.index_header(p)
        train_info[p] = (hmap, ced.locate_label_column(hmap, p))
    ced.numeric_matrix = numeric_matrix  # identical arithmetic; writable-array safe
    ced.RANDOM_SEED = seed               # the original sampler reads this module-level seed
    sampler = ced.load_train_reservoir(train_files, train_info, features)
    X = np.concatenate((sampler.data[0], sampler.data[1]), axis=0)
    y = np.concatenate((np.zeros(len(sampler.data[0]), dtype=np.uint8), np.ones(len(sampler.data[1]), dtype=np.uint8)))
    order = np.random.default_rng(seed).permutation(len(y))
    X, y = X[order], y[order]
    force_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, X=X, y=y, seen=np.array([sampler.seen[0], sampler.seen[1]]))
    tmp.replace(path)
    return X, y, {"seen_benign": int(sampler.seen[0]), "seen_attack": int(sampler.seen[1]), "reused": False}


def select_features(variant: str, X: np.ndarray, features: list[str]):
    """Return (used_mask, reason per feature). Uses ONLY the CIC17 training matrix X."""
    reason = {f: "kept" for f in features}
    used = np.ones(len(features), dtype=bool)
    all_nan = np.isnan(X).all(axis=0)
    for i in np.where(all_nan)[0]:
        used[i] = False
        reason[features[i]] = "dropped: all-missing in CIC17 training sample (same rule as the frozen run)"
    if variant == "E0":
        return used, reason
    filled = np.where(np.isnan(X), NAN_SENTINEL, X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        constant = (np.nanmax(X, axis=0) == np.nanmin(X, axis=0))
    seen: dict[str, int] = {}
    for i, f in enumerate(features):
        if not used[i]:
            continue
        if constant[i]:
            used[i] = False
            reason[f] = "dropped (E1): constant in CIC17 training sample"
            continue
        key = hashlib.md5(filled[:, i].tobytes()).hexdigest()
        j = seen.get(key)
        if j is not None and np.array_equal(filled[:, i], filled[:, j]):
            used[i] = False
            reason[f] = f"dropped (E1): exact duplicate of earlier feature '{features[j]}' in CIC17 training sample"
        else:
            seen.setdefault(key, i)
    drop_extra = []
    if variant in ("E2", "E4"):
        drop_extra.append("Destination Port")
    if variant in ("E3", "E4"):
        drop_extra += PACKET_LENGTH_GROUP
    for name in drop_extra:
        if name not in features:
            raise SystemExit(f"Planned feature '{name}' is not in the mapped feature list")
        i = features.index(name)
        if used[i]:
            used[i] = False
            reason[name] = f"dropped ({variant}): planned ablation group"
        else:
            reason[name] += f"; also in {variant} drop group"
    return used, reason


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--root", default=r"D:\RF_CrossDataset_Research")
    ap.add_argument("--chunk", type=int, default=250_000)
    a = ap.parse_args(argv)
    root = Path(a.root)
    t_start = time.time()
    print(f"ABLATION RUN: variant={a.variant} seed={a.seed}")

    # ---- guard 1: frozen plan ------------------------------------------------------
    plan = root / PLAN_NAME
    if not plan.is_file():
        raise SystemExit(f"{PLAN_NAME} not found in {root}")
    plan_hash = sha256_file(plan)
    if plan_hash != FROZEN_PLAN_SHA256:
        raise SystemExit(f"Plan file hash {plan_hash} differs from the frozen hash. Plan was changed; refusing to run.")
    print("Plan hash matches the frozen pre-registration.")

    # ---- guard 2: cache ------------------------------------------------------------
    abl = root / "results" / "ablation_v1"
    cache = abl / "cache"
    meta_path = cache / "cache_meta.json"
    if not meta_path.is_file():
        raise SystemExit("Cache metadata missing. Run ablation_build_cache.py first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta.get("verification_passed"):
        raise SystemExit("Cache did not pass verification. Refusing to run.")
    X_ro = np.load(cache / "cic18_X_float32.npy", mmap_mode="r")
    y = np.load(cache / "cic18_y.npy")
    fid = np.load(cache / "cic18_file_id.npy")
    lid = np.load(cache / "cic18_label_id.npy")
    if X_ro.shape != (meta["rows"], len(meta["features"])) or len(y) != meta["rows"]:
        raise SystemExit("Cache shape does not match its metadata")
    features = list(meta["features"])
    test_files, label_names = meta["test_files"], meta["label_names"]

    run_name = f"{a.variant}_seed{a.seed}"
    final_dir = abl / "runs" / run_name
    tmp_dir = abl / "runs" / f"_incomplete_{run_name}"
    if final_dir.exists():
        raise SystemExit(f"Refusing to overwrite existing results: {final_dir}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)  # leftover from an interrupted run of this same variant/seed
    tmp_dir.mkdir(parents=True)

    # ---- training (CIC17 only) -----------------------------------------------------
    ced = load_original_module(root)
    X_train, y_train, train_info = get_training_sample(ced, root, features, a.seed, abl / "train_samples")
    used, reason = select_features(a.variant, X_train, features)
    cols = np.where(used)[0]
    kept = [features[i] for i in cols]
    print(f"Features used: {len(kept)} of {len(features)}")
    for f in features:
        if reason[f] != "kept":
            print(f"  {f}: {reason[f]}")
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_train[:, cols])
    model = RandomForestClassifier(
        n_estimators=ced.N_ESTIMATORS, max_features="sqrt", min_samples_leaf=ced.MIN_SAMPLES_LEAF,
        class_weight="balanced_subsample", random_state=a.seed, n_jobs=ced.N_JOBS)
    t = time.time()
    model.fit(X_imp, y_train)
    train_seconds = time.time() - t
    print(f"Trained {ced.N_ESTIMATORS} trees on {len(y_train):,} rows in {train_seconds / 60:.1f} min")
    del X_imp
    if list(model.classes_) != [0, 1]:
        raise SystemExit(f"Unexpected classes_: {model.classes_}")

    # ---- evaluation on the CIC18 cache --------------------------------------------
    n = len(y)
    p1 = np.empty(n, dtype=np.float32)
    pred = np.empty(n, dtype=np.uint8)
    t = time.time()
    for s in range(0, n, a.chunk):
        e = min(s + a.chunk, n)
        proba = model.predict_proba(imputer.transform(np.asarray(X_ro[s:e])[:, cols]))
        p1[s:e] = proba[:, 1]
        pred[s:e] = (proba[:, 1] > proba[:, 0]).astype(np.uint8)  # same tie rule as model.predict
        done = e / n
        el = time.time() - t
        print(f"  evaluated {e:,}/{n:,} rows ({done * 100:.0f}%); elapsed {el / 60:.1f} min; est. remaining {el / done * (1 - done) / 60:.1f} min")
    eval_seconds = time.time() - t

    def cm_from(mask=None):
        yy, pp = (y, pred) if mask is None else (y[mask], pred[mask])
        return np.array([[np.sum((yy == 0) & (pp == 0)), np.sum((yy == 0) & (pp == 1))],
                         [np.sum((yy == 1) & (pp == 0)), np.sum((yy == 1) & (pp == 1))]], dtype=np.int64)

    cm = cm_from()
    overall = ced.metrics_from_cm(cm)
    overall["roc_auc"] = float(roc_auc_score(y, p1))
    overall["pr_auc_attack"] = float(average_precision_score(y, p1))
    per_file_rows = []
    for fi, name in enumerate(test_files):
        mask = fid == fi
        row = {"file": name, **ced.metrics_from_cm(cm_from(mask))}
        row["roc_auc"] = float(roc_auc_score(y[mask], p1[mask])) if len(np.unique(y[mask])) == 2 else np.nan
        per_file_rows.append(row)
    key = fid.astype(np.int64) * 256 + lid.astype(np.int64)
    uk, inv = np.unique(key, return_inverse=True)
    rows_per = np.bincount(inv)
    attack_pred = np.bincount(inv, weights=pred.astype(np.float64))
    label_rows = [{"file": test_files[int(k // 256)], "original_label": label_names[int(k % 256)],
                   "rows": int(r), "predicted_attack": int(ap_), "share_predicted_attack": float(ap_ / r)}
                  for k, r, ap_ in zip(uk, rows_per, attack_pred)]

    # ---- reproduction check against the frozen run (E0 seed 42 only) ----------------
    repro = None
    if a.variant == "E0" and a.seed == 42:
        fz = pd.read_csv(root / "results" / "cross_dataset" / "overall_metrics.csv", encoding=ENC).iloc[0]
        frozen_cm = (int(fz["tn"]), int(fz["fp"]), int(fz["fn"]), int(fz["tp"]))
        now_cm = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
        repro = {"frozen_cm_tn_fp_fn_tp": frozen_cm, "this_run_cm_tn_fp_fn_tp": now_cm, "identical": frozen_cm == now_cm}

    # ---- write outputs --------------------------------------------------------------
    pd.DataFrame([overall]).to_csv(tmp_dir / "overall_metrics.csv", index=False, encoding=ENC)
    pd.DataFrame(cm, index=["true_BENIGN", "true_ATTACK"], columns=["pred_BENIGN", "pred_ATTACK"]).to_csv(
        tmp_dir / "overall_confusion_matrix.csv", encoding=ENC)
    pd.DataFrame(per_file_rows).to_csv(tmp_dir / "per_file_metrics.csv", index=False, encoding=ENC)
    pd.DataFrame(label_rows).to_csv(tmp_dir / "per_label_recall.csv", index=False, encoding=ENC)
    pd.DataFrame({"feature": features, "used": used, "reason": [reason[f] for f in features]}).to_csv(
        tmp_dir / "features_used.csv", index=False, encoding=ENC)
    np.save(tmp_dir / "proba_attack_float32.npy", p1)
    config = {
        "variant": a.variant, "seed": a.seed, "plan_file": PLAN_NAME, "plan_sha256": plan_hash,
        "status_class": "primary-protocol rerun (E0)" if a.variant == "E0" else "exploratory (see plan section 2)",
        "training_data": "CIC-IDS2017 only", "training_rows": int(len(y_train)),
        "training_seen": train_info, "features_used": kept, "n_features_used": len(kept),
        "random_forest": {"n_estimators": ced.N_ESTIMATORS, "max_features": "sqrt",
                          "min_samples_leaf": ced.MIN_SAMPLES_LEAF, "class_weight": "balanced_subsample",
                          "random_state": a.seed},
        "decision_rule": "argmax of predicted probabilities (threshold 0.5)",
        "evaluation_rows": int(n), "cache_x_sha256": meta["x_sha256"],
        "train_seconds": round(train_seconds, 1), "eval_seconds": round(eval_seconds, 1),
        "reproduction_check_vs_frozen_E0": repro,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__},
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (tmp_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    tmp_dir.rename(final_dir)

    print("\nRESULT (CIC18 external test, threshold 0.5)")
    for k in ["rows_evaluated", "accuracy", "macro_f1", "mcc", "balanced_accuracy", "attack_precision",
              "attack_recall", "roc_auc", "pr_auc_attack"]:
        v = overall[k]
        print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v:.6f}")
    print(f"  confusion matrix [[TN, FP], [FN, TP]]: {cm.tolist()}")
    if repro is not None:
        print("\nREPRODUCTION CHECK vs frozen E0 (seed 42):", "IDENTICAL" if repro["identical"] else "DIFFERENT")
        print("  frozen:", repro["frozen_cm_tn_fp_fn_tp"], "\n  this run:", repro["this_run_cm_tn_fp_fn_tp"])
    print(f"\nSaved: {final_dir}\nTotal time: {(time.time() - t_start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
