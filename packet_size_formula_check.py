"""Label-free, exploratory check: how are Average Packet Size and Packet Length Mean computed?

QUESTION
    The median of Average Packet Size / (total bytes / total packets) was 1.125 (CIC17 sample),
    1.000 (CIC18 sample) and 1.5 (CIC-DDoS2019). 9/8 and 3/2 look like n/(n-1). This script tests,
    ROW BY ROW, which candidate formula each dataset follows:
        APS_n    : Average Packet Size == B / n
        APS_n-1  : Average Packet Size == B / (n - 1)
        PLM_n    : Packet Length Mean  == B / n
        PLM_n+1  : Packet Length Mean  == B / (n + 1)
    where B = Total Length of Fwd Packets + Total Length of Bwd Packets and
          n = Total Fwd Packets + Total Backward Packets.
    Results are also split by flow length n, because the median ratio depends on n.

STATUS
    Label-free (the Label column is never read), no model, exploratory. It describes feature
    definitions only and does not show why any model fails.

SAMPLING
    Every chunk of every file is read (only 6 columns), and up to 2,000 random rows per chunk are kept
    (seed 42). This avoids the early-row-only limitation of the earlier semantic audit.

OUTPUT (new folder, refuses to overwrite)
    results\\label_free_packet_size_check_v1\\formula_match_by_dataset.csv
    results\\label_free_packet_size_check_v1\\formula_match_by_flow_length.csv
    results\\label_free_packet_size_check_v1\\flow_length_summary.csv

USAGE (PowerShell, from the project root)
    & ".\\.venv\\Scripts\\python.exe" ".\\packet_size_formula_check.py"
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

ENC = "utf-8-sig"
CHUNK = 200_000
PER_CHUNK = 2_000
SEED = 42
CANON = ["Average Packet Size", "Packet Length Mean", "Total Length of Fwd Packets",
         "Total Length of Bwd Packets", "Total Fwd Packets", "Total Backward Packets"]
BINS = [(1, 1, "n=1"), (2, 2, "n=2"), (3, 3, "n=3"), (4, 10, "n=4-10"), (11, 100, "n=11-100"), (101, 10**12, "n>100")]


def key(x: object) -> str:
    return " ".join(str(x).replace("\ufeff", "").split()).casefold()


def sample_dataset(name: str, folder: Path, names: dict[str, str], rng: np.random.Generator) -> pd.DataFrame:
    files = sorted(p for p in folder.glob("*.csv") if p.is_file())
    if not files:
        raise SystemExit(f"No CSV files in {folder}")
    parts = []
    for i, p in enumerate(files, 1):
        header = list(pd.read_csv(p, nrows=0, encoding=ENC, encoding_errors="replace").columns)
        lookup = {key(c): c for c in header}
        raw = {}
        for canon, ds_name in names.items():
            k = key(ds_name)
            if k not in lookup:
                raise SystemExit(f"{name} {p.name}: column '{ds_name}' not found")
            raw[lookup[k]] = canon
        kept = 0
        for chunk in pd.read_csv(p, usecols=list(raw), chunksize=CHUNK, low_memory=False,
                                 encoding=ENC, encoding_errors="replace"):
            chunk = chunk.rename(columns=raw)
            for c in CANON:
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce")
            chunk = chunk.replace([np.inf, -np.inf], np.nan).dropna()  # also drops repeated header rows
            if len(chunk) > PER_CHUNK:
                chunk = chunk.iloc[rng.choice(len(chunk), PER_CHUNK, replace=False)]
            parts.append(chunk.assign(dataset=name, file=p.name))
            kept += len(chunk)
        print(f"  [{name}] {i}/{len(files)} {p.name}: kept {kept:,} sampled rows")
    return pd.concat(parts, ignore_index=True)


def close(a: pd.Series, b: pd.Series) -> np.ndarray:
    return np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-3, atol=1e-3)


def evaluate(df: pd.DataFrame) -> pd.DataFrame:
    B = df["Total Length of Fwd Packets"] + df["Total Length of Bwd Packets"]
    n = df["Total Fwd Packets"] + df["Total Backward Packets"]
    aps, plm = df["Average Packet Size"], df["Packet Length Mean"]
    out = pd.DataFrame({"dataset": df["dataset"], "n": n})
    valid = (n > 0) & (B > 0)
    out["valid"] = valid
    out["APS_n"] = valid & close(aps, B / n)
    out["APS_n-1"] = valid & (n > 1) & close(aps, B / (n - 1).where(n > 1))
    out["PLM_n"] = valid & close(plm, B / n)
    out["PLM_n+1"] = valid & close(plm, B / (n + 1))
    out["ratio_APS"] = (aps / (B / n)).where(valid)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\RF_CrossDataset_Research")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = root / "results" / "label_free_packet_size_check_v1"
    files = {k: out / f"{k}.csv" for k in ("formula_match_by_dataset", "formula_match_by_flow_length", "flow_length_summary")}
    if any(p.exists() for p in files.values()):
        raise SystemExit(f"Refusing to overwrite existing output in {out}")
    t0 = time.time()
    print("LABEL-FREE PACKET-SIZE FORMULA CHECK (exploratory; no labels, no model)")

    mapping = pd.read_csv(root / "results" / "cross_dataset" / "feature_mapping_used.csv", encoding=ENC)
    m = dict(zip(mapping["cic17_feature"].map(lambda x: " ".join(str(x).split())),
                 mapping["cic18_feature"].map(lambda x: " ".join(str(x).split()))))
    datasets = [
        ("CIC-IDS2017", root / "data" / "CIC-IDS2017", {c: c for c in CANON}),
        ("CSE-CIC-IDS2018", root / "data for research" / "CSE-CIC-IDS2018", {c: m[c] for c in CANON}),
        ("CIC-DDoS2019_03-11", root / "data for research" / "CIC-DDoS2019" / "03-11", {c: c for c in CANON}),
    ]
    rng = np.random.default_rng(SEED)
    res = []
    for name, folder, names in datasets:
        print(f"Sampling {name} from {folder}")
        res.append(evaluate(sample_dataset(name, folder, names, rng)))
    r = pd.concat(res, ignore_index=True)
    r = r[r["valid"]].copy()
    tests = ["APS_n", "APS_n-1", "PLM_n", "PLM_n+1"]

    by_ds = r.groupby("dataset")[tests].mean().mul(100).round(2)
    by_ds.insert(0, "rows", r.groupby("dataset").size())
    by_ds["median_ratio_APS"] = r.groupby("dataset")["ratio_APS"].median().round(4)

    r["n_bin"] = None
    for lo, hi, lab in BINS:
        r.loc[(r["n"] >= lo) & (r["n"] <= hi), "n_bin"] = lab
    order = [b[2] for b in BINS]
    by_n = r.groupby(["dataset", "n_bin"])[tests].mean().mul(100).round(2)
    by_n.insert(0, "rows", r.groupby(["dataset", "n_bin"]).size())
    by_n = by_n.reset_index()
    by_n["n_bin"] = pd.Categorical(by_n["n_bin"], order, ordered=True)
    by_n = by_n.sort_values(["dataset", "n_bin"])

    fl = r.groupby("dataset")["n"].describe(percentiles=[0.25, 0.5, 0.75]).round(1)
    fl["share_n_le_3_pct"] = r.groupby("dataset")["n"].apply(lambda s: round(float((s <= 3).mean() * 100), 2))

    out.mkdir(parents=True, exist_ok=True)
    by_ds.reset_index().to_csv(files["formula_match_by_dataset"], index=False, encoding=ENC)
    by_n.to_csv(files["formula_match_by_flow_length"], index=False, encoding=ENC)
    fl.reset_index().to_csv(files["flow_length_summary"], index=False, encoding=ENC)

    pd.set_option("display.width", 220)
    print("\nPERCENT OF VALID SAMPLED ROWS WHERE EACH FORMULA HOLDS (n = total packets, B = total bytes)")
    print(by_ds.to_string())
    print("\nBY FLOW LENGTH")
    print(by_n.to_string(index=False))
    print("\nFLOW LENGTH (n) SUMMARY")
    print(fl.to_string())
    print(f"\nSaved to: {out}\nElapsed: {(time.time() - t0) / 60:.1f} min")
    print("Exploratory and label-free: describes feature definitions only, not why a model fails.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
