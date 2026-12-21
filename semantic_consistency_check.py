"""Label-free feature-semantics check: CIC-IDS2017 vs CSE-CIC-IDS2018.

PURPOSE
    Feature-name matching does not prove that two datasets compute a feature the same
    way. This script tests *internal arithmetic relationships* between mapped features
    (e.g. Flow Packets/s vs packet count / duration) separately inside each dataset and
    compares how often each relationship holds. A relationship that holds in one dataset
    but not the other suggests a different formula, unit, or flow construction.

SAFETY
    * Read-only on the datasets. Does not read or use the Label column.
    * Does not train, tune, or load any model.
    * Writes ONLY to a new versioned folder (diagnostics_v2). Refuses to overwrite.
    * Reads at most the first 2 chunks (200,000 rows) of each CSV, then randomly keeps
      up to 2,000 rows per chunk (seed 42). Early-file rows only: use for formula checks,
      not for population statistics.

USAGE (PowerShell)
    & ".\\.venv\\Scripts\\python.exe" ".\\semantic_consistency_check.py"
    Optional: pass a different project root as the first argument.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"D:\RF_CrossDataset_Research")
CIC17_DIR = ROOT / "data" / "CIC-IDS2017"
CIC18_DIR = ROOT / "data for research" / "CSE-CIC-IDS2018"
MAPPING_CSV = ROOT / "results" / "cross_dataset" / "feature_mapping_used.csv"
OUT_DIR = ROOT / "results" / "cross_dataset" / "diagnostics_v2"
OUT_CHECKS = OUT_DIR / "semantic_consistency_checks_v1.csv"
OUT_DESC = OUT_DIR / "semantic_descriptors_v1.csv"
CHUNK_ROWS = 100_000
MAX_CHUNKS_PER_FILE = 2
SAMPLE_PER_CHUNK = 2_000
SEED = 42


def clean(x: object) -> str:
    return " ".join(str(x).replace("\ufeff", "").split())


def collect(folder: Path, mapping: pd.DataFrame, src_col: str) -> pd.DataFrame:
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {folder}")
    wanted = {clean(n): canon for n, canon in zip(mapping[src_col], mapping["cic17_feature"])}
    parts = []
    for fi, path in enumerate(files, start=1):
        print(f"  [{folder.name}] {fi}/{len(files)} {path.name}")
        reader = pd.read_csv(
            path, usecols=lambda c: clean(c) in wanted, chunksize=CHUNK_ROWS,
            low_memory=False, encoding="utf-8-sig", encoding_errors="replace",
        )
        for ci, chunk in enumerate(reader):
            if ci >= MAX_CHUNKS_PER_FILE:
                break
            chunk.columns = [wanted[clean(c)] for c in chunk.columns]
            for col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            chunk = chunk.replace([np.inf, -np.inf], np.nan)
            n = min(SAMPLE_PER_CHUNK, len(chunk))
            parts.append(chunk.sample(n=n, random_state=SEED + ci + fi))
    return pd.concat(parts, ignore_index=True)


def holds(df: pd.DataFrame, cols: list[str], fn, rtol: float = 1e-3, atol: float = 1e-6):
    """Return (n_applicable, pct_holding) for rows where all `cols` are finite."""
    sub = df[cols].dropna()
    if sub.empty:
        return 0, np.nan
    ok = fn(sub)
    return int(len(sub)), float(np.mean(ok) * 100)


def close(a, b, rtol=1e-3, atol=1e-6):
    return np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=rtol, atol=atol)


def build_checks():
    """Each check: (name, required columns, function(sub)->bool array)."""
    C = []
    C.append(("Flow Packets/s == (TotFwd+TotBwd)/(Duration/1e6)",
              ["Flow Packets/s", "Total Fwd Packets", "Total Backward Packets", "Flow Duration"],
              lambda s: (s["Flow Duration"] > 0) & close(
                  s["Flow Packets/s"], (s["Total Fwd Packets"] + s["Total Backward Packets"]) / (s["Flow Duration"] / 1e6), rtol=1e-2)))
    C.append(("Flow Bytes/s == (TotLenFwd+TotLenBwd)/(Duration/1e6)",
              ["Flow Bytes/s", "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Flow Duration"],
              lambda s: (s["Flow Duration"] > 0) & close(
                  s["Flow Bytes/s"], (s["Total Length of Fwd Packets"] + s["Total Length of Bwd Packets"]) / (s["Flow Duration"] / 1e6), rtol=1e-2)))
    C.append(("Fwd Packets/s == TotFwd/(Duration/1e6)",
              ["Fwd Packets/s", "Total Fwd Packets", "Flow Duration"],
              lambda s: (s["Flow Duration"] > 0) & close(s["Fwd Packets/s"], s["Total Fwd Packets"] / (s["Flow Duration"] / 1e6), rtol=1e-2)))
    C.append(("Bwd Packets/s == TotBwd/(Duration/1e6)",
              ["Bwd Packets/s", "Total Backward Packets", "Flow Duration"],
              lambda s: (s["Flow Duration"] > 0) & close(s["Bwd Packets/s"], s["Total Backward Packets"] / (s["Flow Duration"] / 1e6), rtol=1e-2)))
    C.append(("Flow IAT Mean == Duration/(TotFwd+TotBwd-1)",
              ["Flow IAT Mean", "Flow Duration", "Total Fwd Packets", "Total Backward Packets"],
              lambda s: ((s["Total Fwd Packets"] + s["Total Backward Packets"]) > 1) & close(
                  s["Flow IAT Mean"], s["Flow Duration"] / (s["Total Fwd Packets"] + s["Total Backward Packets"] - 1), rtol=1e-2)))
    C.append(("Subflow Fwd Packets == Total Fwd Packets", ["Subflow Fwd Packets", "Total Fwd Packets"],
              lambda s: close(s["Subflow Fwd Packets"], s["Total Fwd Packets"])))
    C.append(("Subflow Bwd Packets == Total Backward Packets", ["Subflow Bwd Packets", "Total Backward Packets"],
              lambda s: close(s["Subflow Bwd Packets"], s["Total Backward Packets"])))
    C.append(("Subflow Fwd Bytes == Total Length of Fwd Packets", ["Subflow Fwd Bytes", "Total Length of Fwd Packets"],
              lambda s: close(s["Subflow Fwd Bytes"], s["Total Length of Fwd Packets"])))
    C.append(("Subflow Bwd Bytes == Total Length of Bwd Packets", ["Subflow Bwd Bytes", "Total Length of Bwd Packets"],
              lambda s: close(s["Subflow Bwd Bytes"], s["Total Length of Bwd Packets"])))
    C.append(("Avg Fwd Segment Size == Fwd Packet Length Mean", ["Avg Fwd Segment Size", "Fwd Packet Length Mean"],
              lambda s: close(s["Avg Fwd Segment Size"], s["Fwd Packet Length Mean"])))
    C.append(("Avg Bwd Segment Size == Bwd Packet Length Mean", ["Avg Bwd Segment Size", "Bwd Packet Length Mean"],
              lambda s: close(s["Avg Bwd Segment Size"], s["Bwd Packet Length Mean"])))
    C.append(("Average Packet Size == (TotLenFwd+TotLenBwd)/(TotFwd+TotBwd)",
              ["Average Packet Size", "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Total Fwd Packets", "Total Backward Packets"],
              lambda s: ((s["Total Fwd Packets"] + s["Total Backward Packets"]) > 0) & close(
                  s["Average Packet Size"], (s["Total Length of Fwd Packets"] + s["Total Length of Bwd Packets"]) / (s["Total Fwd Packets"] + s["Total Backward Packets"]), rtol=1e-2)))
    C.append(("Packet Length Mean == (TotLenFwd+TotLenBwd)/(TotFwd+TotBwd)",
              ["Packet Length Mean", "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Total Fwd Packets", "Total Backward Packets"],
              lambda s: ((s["Total Fwd Packets"] + s["Total Backward Packets"]) > 0) & close(
                  s["Packet Length Mean"], (s["Total Length of Fwd Packets"] + s["Total Length of Bwd Packets"]) / (s["Total Fwd Packets"] + s["Total Backward Packets"]), rtol=1e-2)))
    C.append(("Down/Up Ratio == floor(TotBwd/TotFwd)", ["Down/Up Ratio", "Total Fwd Packets", "Total Backward Packets"],
              lambda s: (s["Total Fwd Packets"] > 0) & close(s["Down/Up Ratio"], np.floor(s["Total Backward Packets"] / s["Total Fwd Packets"].replace(0, np.nan)))))
    C.append(("Fwd IAT Total <= Flow Duration", ["Fwd IAT Total", "Flow Duration"],
              lambda s: s["Fwd IAT Total"] <= s["Flow Duration"] * 1.001 + 1))
    C.append(("Flow IAT Max <= Flow Duration", ["Flow IAT Max", "Flow Duration"],
              lambda s: s["Flow IAT Max"] <= s["Flow Duration"] * 1.001 + 1))
    C.append(("Flow IAT Min <= Mean <= Max", ["Flow IAT Min", "Flow IAT Mean", "Flow IAT Max"],
              lambda s: (s["Flow IAT Min"] <= s["Flow IAT Mean"] + 1e-6) & (s["Flow IAT Mean"] <= s["Flow IAT Max"] + 1e-6)))
    C.append(("Fwd Packet Length Min <= Mean <= Max", ["Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Max"],
              lambda s: (s["Fwd Packet Length Min"] <= s["Fwd Packet Length Mean"] + 1e-6) & (s["Fwd Packet Length Mean"] <= s["Fwd Packet Length Max"] + 1e-6)))
    C.append(("Min Packet Length <= Packet Length Mean <= Max Packet Length", ["Min Packet Length", "Packet Length Mean", "Max Packet Length"],
              lambda s: (s["Min Packet Length"] <= s["Packet Length Mean"] + 1e-6) & (s["Packet Length Mean"] <= s["Max Packet Length"] + 1e-6)))
    C.append(("RST Flag Count == ECE Flag Count", ["RST Flag Count", "ECE Flag Count"],
              lambda s: close(s["RST Flag Count"], s["ECE Flag Count"])))
    C.append(("Fwd PSH Flags == SYN Flag Count", ["Fwd PSH Flags", "SYN Flag Count"],
              lambda s: close(s["Fwd PSH Flags"], s["SYN Flag Count"])))
    C.append(("Fwd URG Flags == CWE Flag Count", ["Fwd URG Flags", "CWE Flag Count"],
              lambda s: close(s["Fwd URG Flags"], s["CWE Flag Count"])))
    C.append(("Active Mean == Active Max == Active Min", ["Active Mean", "Active Max", "Active Min"],
              lambda s: close(s["Active Mean"], s["Active Max"]) & close(s["Active Mean"], s["Active Min"])))
    C.append(("Idle Mean == Idle Max == Idle Min", ["Idle Mean", "Idle Max", "Idle Min"],
              lambda s: close(s["Idle Mean"], s["Idle Max"]) & close(s["Idle Mean"], s["Idle Min"])))
    return C


def descriptors(df: pd.DataFrame, name: str) -> list[dict]:
    rows = []

    def add(metric, value, n):
        rows.append({"dataset": name, "descriptor": metric, "value": value, "n_rows": n})

    s = df[["Fwd Header Length", "Total Fwd Packets"]].dropna()
    s = s[s["Total Fwd Packets"] > 0]
    add("median Fwd Header Length / Total Fwd Packets (bytes per fwd packet)",
        float((s["Fwd Header Length"] / s["Total Fwd Packets"]).median()), len(s))
    s = df[["Bwd Header Length", "Total Backward Packets"]].dropna()
    s = s[s["Total Backward Packets"] > 0]
    add("median Bwd Header Length / Total Backward Packets (bytes per bwd packet)",
        float((s["Bwd Header Length"] / s["Total Backward Packets"]).median()), len(s))
    for col in ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]:
        v = df[col].dropna()
        add(f"share of {col} == -1 (%)", float((v == -1).mean() * 100), len(v))
        add(f"share of {col} == 0 (%)", float((v == 0).mean() * 100), len(v))
    v = df["min_seg_size_forward"].dropna()
    add("share of min_seg_size_forward == 20 (%)", float((v == 20).mean() * 100), len(v))
    add("number of distinct min_seg_size_forward values", float(v.nunique()), len(v))
    v = df["Flow Duration"].dropna()
    add("median Flow Duration", float(v.median()), len(v))
    add("share of Flow Duration == 0 (%)", float((v == 0).mean() * 100), len(v))
    add("share of Flow Duration < 0 (%)", float((v < 0).mean() * 100), len(v))
    for col in ["Flow Bytes/s", "Flow Packets/s"]:
        add(f"share of {col} missing/inf (%)", float(df[col].isna().mean() * 100), len(df))
    return rows


def main() -> None:
    print("SEMANTIC CONSISTENCY CHECK (label-free, read-only, no model)")
    if OUT_CHECKS.exists() or OUT_DESC.exists():
        raise SystemExit(f"Refusing to overwrite existing output in {OUT_DIR}. Rename or remove it manually first.")
    mapping = pd.read_csv(MAPPING_CSV, encoding="utf-8-sig")
    if not {"cic17_feature", "cic18_feature"}.issubset(mapping.columns):
        raise SystemExit("feature_mapping_used.csv must contain cic17_feature and cic18_feature")
    mapping["cic17_feature"] = mapping["cic17_feature"].map(clean)
    mapping["cic18_feature"] = mapping["cic18_feature"].map(clean)

    print("Sampling CIC-IDS2017 ...")
    d17 = collect(CIC17_DIR, mapping, "cic17_feature")
    print("Sampling CSE-CIC-IDS2018 ...")
    d18 = collect(CIC18_DIR, mapping, "cic18_feature")
    print(f"Sample rows: CIC17={len(d17):,}  CIC18={len(d18):,}")

    rows = []
    for name, fn_cols, fn in build_checks():
        rec = {"check": name}
        for ds, df in (("CIC17", d17), ("CIC18", d18)):
            n, pct = holds(df, fn_cols, fn)
            rec[f"{ds}_n"] = n
            rec[f"{ds}_pct_holding"] = round(pct, 2) if pct == pct else np.nan
        diff = rec["CIC18_pct_holding"] - rec["CIC17_pct_holding"]
        rec["abs_diff_pct_points"] = round(abs(diff), 2) if diff == diff else np.nan
        rows.append(rec)
    checks = pd.DataFrame(rows).sort_values("abs_diff_pct_points", ascending=False, na_position="last")

    desc = pd.DataFrame(descriptors(d17, "CIC17") + descriptors(d18, "CIC18"))
    desc_wide = desc.pivot(index="descriptor", columns="dataset", values="value").reset_index()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks.to_csv(OUT_CHECKS, index=False, encoding="utf-8-sig")
    desc_wide.to_csv(OUT_DESC, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 70)
    print("\nRELATIONSHIP CHECKS (percent of applicable sampled rows where the relationship holds)")
    print(checks[["check", "CIC17_pct_holding", "CIC18_pct_holding", "abs_diff_pct_points"]].to_string(index=False))
    print("\nDESCRIPTORS")
    print(desc_wide.to_string(index=False))
    print(f"\nSaved:\n  {OUT_CHECKS}\n  {OUT_DESC}")
    print("A relationship failing in BOTH datasets points to a shared quirk; a large CIC17-vs-CIC18 gap points to a definition/unit/flow-construction difference.")
    print("This is label-free and does not prove why the model fails.")


if __name__ == "__main__":
    main()
