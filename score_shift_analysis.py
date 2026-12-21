"""Score-shift analysis of saved ablation probabilities (DESCRIPTIVE, POST-HOC).

QUESTION
    In CIC18 files where ROC-AUC is high but ATTACK recall at threshold 0.5 is near zero
    (for example Thuesday-20-02, Wednesday-14-02), where do the attack and benign scores sit?
    Is the model's signal present but shifted below 0.5, or absent?

STATUS OF THE OUTPUT (must be stated in any report)
    This script reads CIC18 labels together with saved model scores. Every number it writes is a
    descriptive, post-hoc diagnostic. None of it is an untouched external test result, and none
    of it may be used to choose a threshold, a feature set, or a model for the primary claim.

INPUTS (read only)
    results\\ablation_v1\\cache\\*            (labels, file ids, label ids)
    results\\ablation_v1\\runs\\<run>\\proba_attack_float32.npy

OUTPUT (new folder, refuses to overwrite)
    results\\ablation_v1\\analysis_v1\\
        score_quantiles_by_file_class_posthoc.csv
        score_quantiles_by_label_posthoc.csv
        operating_points_descriptive_posthoc.csv
        score_shift_summary_posthoc.csv

USAGE (PowerShell, from the project root)
    & ".\\.venv\\Scripts\\python.exe" ".\\score_shift_analysis.py"
    Optional: --runs E0_seed42,E0_seed43,E0_seed44   (default)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ENC = "utf-8-sig"
QS = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
FPRS = [0.001, 0.01, 0.05]
GLOBAL_FPRS = [0.01, 0.05]


def qrow(x: np.ndarray) -> dict:
    out = {"n": int(len(x))}
    if len(x) == 0:
        return out
    qs = np.quantile(x, QS)
    out.update({f"p{int(q * 100):02d}": float(v) for q, v in zip(QS, qs)})
    out["mean"] = float(np.mean(x))
    out["share_ge_0.5"] = float(np.mean(x >= 0.5))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\RF_CrossDataset_Research")
    ap.add_argument("--runs", default="E0_seed42,E0_seed43,E0_seed44")
    a = ap.parse_args(argv)
    root = Path(a.root)
    abl = root / "results" / "ablation_v1"
    out_dir = abl / "analysis_v1"
    outs = {
        "fc": out_dir / "score_quantiles_by_file_class_posthoc.csv",
        "lab": out_dir / "score_quantiles_by_label_posthoc.csv",
        "op": out_dir / "operating_points_descriptive_posthoc.csv",
        "sum": out_dir / "score_shift_summary_posthoc.csv",
    }
    if any(p.exists() for p in outs.values()):
        raise SystemExit(f"Refusing to overwrite existing analysis output in {out_dir}")
    meta = json.loads((abl / "cache" / "cache_meta.json").read_text(encoding="utf-8"))
    if not meta.get("verification_passed"):
        raise SystemExit("Cache did not pass verification")
    y = np.load(abl / "cache" / "cic18_y.npy")
    fid = np.load(abl / "cache" / "cic18_file_id.npy")
    lid = np.load(abl / "cache" / "cic18_label_id.npy")
    files, labels = meta["test_files"], meta["label_names"]
    short = {i: f.replace("_TrafficForML_CICFlowMeter.csv", "") for i, f in enumerate(files)}

    fc_rows, lab_rows, op_rows, sum_rows = [], [], [], []
    for run in [r.strip() for r in a.runs.split(",") if r.strip()]:
        path = abl / "runs" / run / "proba_attack_float32.npy"
        if not path.is_file():
            raise SystemExit(f"Missing probabilities: {path}")
        p1 = np.load(path)
        if len(p1) != len(y):
            raise SystemExit(f"{run}: probability length does not match the cache")
        print(f"[{run}] analysing {len(p1):,} scores")
        benign_all = p1[y == 0]
        thr_global = {g: float(np.quantile(benign_all, 1 - g)) for g in GLOBAL_FPRS}
        for fi in range(len(files)):
            m = fid == fi
            b, at = p1[m & (y == 0)], p1[m & (y == 1)]
            for cls, arr in (("BENIGN", b), ("ATTACK", at)):
                fc_rows.append({"run": run, "file": short[fi], "class": cls, **qrow(arr)})
            auc = float(roc_auc_score(y[m], p1[m])) if len(b) and len(at) else np.nan
            row = {"run": run, "file": short[fi], "attack_rows": int(len(at)), "benign_rows": int(len(b)),
                   "roc_auc": auc,
                   "benign_median": float(np.median(b)) if len(b) else np.nan,
                   "attack_median": float(np.median(at)) if len(at) else np.nan,
                   "attack_recall_at_0.5": float(np.mean(at > 0.5)) if len(at) else np.nan,
                   "benign_fpr_at_0.5": float(np.mean(b > 0.5)) if len(b) else np.nan}
            for f in FPRS:
                if len(b) and len(at):
                    thr = float(np.quantile(b, 1 - f))
                    op_rows.append({"run": run, "file": short[fi], "scope": "file-benign threshold",
                                    "requested_fpr": f, "threshold": thr,
                                    "achieved_fpr": float(np.mean(b > thr)), "tpr": float(np.mean(at > thr))})
                    if f == 0.01:
                        row["tpr_at_1pct_file_fpr"] = float(np.mean(at > thr))
            for g in GLOBAL_FPRS:
                if len(b) and len(at):
                    op_rows.append({"run": run, "file": short[fi], "scope": "pooled-benign global threshold",
                                    "requested_fpr": g, "threshold": thr_global[g],
                                    "achieved_fpr": float(np.mean(b > thr_global[g])),
                                    "tpr": float(np.mean(at > thr_global[g]))})
                    if g == 0.01:
                        row["tpr_at_global_1pct_fpr"] = float(np.mean(at > thr_global[g]))
            sum_rows.append(row)
            # per original label within file
            for li in np.unique(lid[m]):
                sel = m & (lid == li)
                arr = p1[sel]
                rec = {"run": run, "file": short[fi], "original_label": labels[int(li)],
                       "is_attack": bool(y[sel][0] == 1), **qrow(arr)}
                if y[sel][0] == 1 and len(b):
                    yy = np.concatenate((np.zeros(len(b), np.uint8), np.ones(len(arr), np.uint8)))
                    rec["roc_auc_vs_file_benign"] = float(roc_auc_score(yy, np.concatenate((b, arr))))
                lab_rows.append(rec)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fc_rows).to_csv(outs["fc"], index=False, encoding=ENC)
    pd.DataFrame(lab_rows).to_csv(outs["lab"], index=False, encoding=ENC)
    pd.DataFrame(op_rows).to_csv(outs["op"], index=False, encoding=ENC)
    summ = pd.DataFrame(sum_rows)
    summ.to_csv(outs["sum"], index=False, encoding=ENC)

    cols = ["roc_auc", "benign_median", "attack_median", "attack_recall_at_0.5",
            "tpr_at_1pct_file_fpr", "tpr_at_global_1pct_fpr"]
    view = summ.groupby("file")[cols].mean().round(4)
    pd.set_option("display.width", 220)
    print("\nMEAN OVER RUNS (DESCRIPTIVE POST-HOC; uses CIC18 labels; not a protocol result)")
    print(view.to_string())
    print("\nColumn guide: benign_median/attack_median = median attack-probability score;")
    print("tpr_at_1pct_file_fpr = recall if the threshold allowed 1% of that file's benign rows as false alarms;")
    print("tpr_at_global_1pct_fpr = recall with ONE threshold set so 1% of ALL pooled benign rows are false alarms.")
    print(f"\nSaved to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
