"""Targeted follow-up probe (v2): packet-length statistics and IAT unit pinning.

WHY
    v1 showed that "Average Packet Size == total bytes / total packets" holds for 46.8% of
    CIC-IDS2017 rows but 81.2% of CSE-CIC-IDS2018 rows (Packet Length Mean: 25.6% vs 42.5%).
    The relation fails in BOTH datasets, so my assumed formula is not exact for either.
    The gap between them still suggests the two datasets compute packet-length statistics
    differently. This probe asks WHERE the difference comes from, and whether Fwd IAT
    features use the same time unit as Flow Duration.

SAFETY (same as v1)
    Label-free, read-only, no model, no tuning. Writes only NEW files
    (semantic_consistency_checks_v2.csv, semantic_descriptors_v2.csv) in diagnostics_v2.
    Refuses to overwrite. Reuses helper functions from semantic_consistency_check.py,
    so keep that file in the same folder.

USAGE (PowerShell, from the project root)
    & ".\\.venv\\Scripts\\python.exe" ".\\semantic_consistency_check_v2.py"
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import semantic_consistency_check as v1

OUT_DIR = v1.OUT_DIR
OUT_CHECKS = OUT_DIR / "semantic_consistency_checks_v2.csv"
OUT_DESC = OUT_DIR / "semantic_descriptors_v2.csv"
close = v1.close

FWD, BWD = "Total Fwd Packets", "Total Backward Packets"
LF, LB = "Total Length of Fwd Packets", "Total Length of Bwd Packets"


def always(s):
    return pd.Series(True, index=s.index)


def build_checks():
    C = []
    C.append(("Max Packet Length == max(Fwd Max, Bwd Max)",
              ["Max Packet Length", "Fwd Packet Length Max", "Bwd Packet Length Max"], always,
              lambda s: close(s["Max Packet Length"], np.maximum(s["Fwd Packet Length Max"], s["Bwd Packet Length Max"]))))
    C.append(("Min Packet Length == min(Fwd Min, Bwd Min)  [both directions present]",
              ["Min Packet Length", "Fwd Packet Length Min", "Bwd Packet Length Min", FWD, BWD],
              lambda s: (s[FWD] > 0) & (s[BWD] > 0),
              lambda s: close(s["Min Packet Length"], np.minimum(s["Fwd Packet Length Min"], s["Bwd Packet Length Min"]))))
    C.append(("Min Packet Length == Fwd Packet Length Min  [no backward packets]",
              ["Min Packet Length", "Fwd Packet Length Min", FWD, BWD],
              lambda s: (s[BWD] == 0) & (s[FWD] > 0),
              lambda s: close(s["Min Packet Length"], s["Fwd Packet Length Min"])))
    C.append(("Packet Length Variance == Packet Length Std^2",
              ["Packet Length Variance", "Packet Length Std"], always,
              lambda s: close(s["Packet Length Variance"], s["Packet Length Std"] ** 2, rtol=1e-3)))
    C.append(("Fwd Packet Length Mean == TotLenFwd/TotFwd",
              ["Fwd Packet Length Mean", LF, FWD], lambda s: s[FWD] > 0,
              lambda s: close(s["Fwd Packet Length Mean"], s[LF] / s[FWD].replace(0, np.nan), rtol=1e-2)))
    C.append(("Bwd Packet Length Mean == TotLenBwd/TotBwd",
              ["Bwd Packet Length Mean", LB, BWD], lambda s: s[BWD] > 0,
              lambda s: close(s["Bwd Packet Length Mean"], s[LB] / s[BWD].replace(0, np.nan), rtol=1e-2)))
    C.append(("Packet Length Mean == Average Packet Size",
              ["Packet Length Mean", "Average Packet Size"], always,
              lambda s: close(s["Packet Length Mean"], s["Average Packet Size"], rtol=1e-2)))
    C.append(("Packet Length Mean == packet-count-weighted mean of directional means",
              ["Packet Length Mean", "Fwd Packet Length Mean", "Bwd Packet Length Mean", FWD, BWD],
              lambda s: (s[FWD] + s[BWD]) > 0,
              lambda s: close(s["Packet Length Mean"],
                              (s[FWD] * s["Fwd Packet Length Mean"] + s[BWD] * s["Bwd Packet Length Mean"]) / (s[FWD] + s[BWD]).replace(0, np.nan),
                              rtol=1e-2)))
    C.append(("Fwd IAT Total == Flow Duration  [no backward packets, >=2 fwd, duration>0]",
              ["Fwd IAT Total", "Flow Duration", FWD, BWD],
              lambda s: (s[BWD] == 0) & (s[FWD] > 1) & (s["Flow Duration"] > 0),
              lambda s: close(s["Fwd IAT Total"], s["Flow Duration"], rtol=1e-2)))
    C.append(("Fwd IAT Mean == Fwd IAT Total/(TotFwd-1)  [>=2 fwd]",
              ["Fwd IAT Mean", "Fwd IAT Total", FWD], lambda s: s[FWD] > 1,
              lambda s: close(s["Fwd IAT Mean"], s["Fwd IAT Total"] / (s[FWD] - 1).replace(0, np.nan), rtol=1e-2)))
    C.append(("Fwd IAT Min <= Mean <= Max  [>=2 fwd]",
              ["Fwd IAT Min", "Fwd IAT Mean", "Fwd IAT Max", FWD], lambda s: s[FWD] > 1,
              lambda s: (s["Fwd IAT Min"] <= s["Fwd IAT Mean"] + 1e-6) & (s["Fwd IAT Mean"] <= s["Fwd IAT Max"] + 1e-6)))
    C.append(("Bwd IAT Total <= Flow Duration", ["Bwd IAT Total", "Flow Duration"], always,
              lambda s: s["Bwd IAT Total"] <= s["Flow Duration"] * 1.001 + 1))
    return C


def run_check(df: pd.DataFrame, cols, cond, fn):
    sub = df[cols].dropna()
    if sub.empty:
        return 0, np.nan
    sub = sub[cond(sub)]
    if sub.empty:
        return 0, np.nan
    return int(len(sub)), float(np.mean(np.asarray(fn(sub))) * 100)


def descriptors(df: pd.DataFrame, name: str) -> list[dict]:
    rows = []

    def add(metric, value, n):
        rows.append({"dataset": name, "descriptor": metric, "value": value, "n_rows": n})

    s = df[["Average Packet Size", LF, LB, FWD, BWD]].dropna()
    s = s[(s[FWD] + s[BWD] > 0) & (s[LF] + s[LB] > 0)]
    ref = (s[LF] + s[LB]) / (s[FWD] + s[BWD])
    ratio = s["Average Packet Size"] / ref
    add("median ratio: Average Packet Size / (total bytes / total packets)", float(ratio.median()), len(s))
    add("share where Average Packet Size > bytes/packets by >1% (%)", float((ratio > 1.01).mean() * 100), len(s))
    add("share where Average Packet Size < bytes/packets by >1% (%)", float((ratio < 0.99).mean() * 100), len(s))
    s = df[["Packet Length Mean", LF, LB, FWD, BWD]].dropna()
    s = s[(s[FWD] + s[BWD] > 0) & (s[LF] + s[LB] > 0)]
    ref = (s[LF] + s[LB]) / (s[FWD] + s[BWD])
    ratio = s["Packet Length Mean"] / ref
    add("median ratio: Packet Length Mean / (total bytes / total packets)", float(ratio.median()), len(s))
    add("share where Packet Length Mean > bytes/packets by >1% (%)", float((ratio > 1.01).mean() * 100), len(s))
    add("share where Packet Length Mean < bytes/packets by >1% (%)", float((ratio < 0.99).mean() * 100), len(s))
    s = df[["Fwd IAT Total", "Flow Duration", FWD, BWD]].dropna()
    s = s[(s[BWD] == 0) & (s[FWD] > 1) & (s["Flow Duration"] > 0)]
    add("median Fwd IAT Total / Flow Duration  [no bwd packets]", float((s["Fwd IAT Total"] / s["Flow Duration"]).median()) if len(s) else np.nan, len(s))
    s = df[["Fwd IAT Total", "Flow Duration", FWD]].dropna()
    s = s[(s[FWD] > 1) & (s["Flow Duration"] > 0)]
    add("median Fwd IAT Total / Flow Duration  [all flows, >=2 fwd]", float((s["Fwd IAT Total"] / s["Flow Duration"]).median()) if len(s) else np.nan, len(s))
    return rows


def main() -> None:
    print("SEMANTIC CONSISTENCY CHECK v2 (label-free, read-only, no model)")
    if OUT_CHECKS.exists() or OUT_DESC.exists():
        raise SystemExit(f"Refusing to overwrite existing v2 output in {OUT_DIR}.")
    mapping = pd.read_csv(v1.MAPPING_CSV, encoding="utf-8-sig")
    mapping["cic17_feature"] = mapping["cic17_feature"].map(v1.clean)
    mapping["cic18_feature"] = mapping["cic18_feature"].map(v1.clean)
    print("Sampling CIC-IDS2017 ...")
    d17 = v1.collect(v1.CIC17_DIR, mapping, "cic17_feature")
    print("Sampling CSE-CIC-IDS2018 ...")
    d18 = v1.collect(v1.CIC18_DIR, mapping, "cic18_feature")
    print(f"Sample rows: CIC17={len(d17):,}  CIC18={len(d18):,}")

    rows = []
    for name, cols, cond, fn in build_checks():
        rec = {"check": name}
        for ds, df in (("CIC17", d17), ("CIC18", d18)):
            n, pct = run_check(df, cols, cond, fn)
            rec[f"{ds}_n"] = n
            rec[f"{ds}_pct_holding"] = round(pct, 2) if pct == pct else np.nan
        diff = rec["CIC18_pct_holding"] - rec["CIC17_pct_holding"]
        rec["abs_diff_pct_points"] = round(abs(diff), 2) if diff == diff else np.nan
        rows.append(rec)
    checks = pd.DataFrame(rows).sort_values("abs_diff_pct_points", ascending=False, na_position="last")
    desc = pd.DataFrame(descriptors(d17, "CIC17") + descriptors(d18, "CIC18"))
    desc_wide = desc.pivot(index="descriptor", columns="dataset", values="value").reset_index()
    counts = desc.pivot(index="descriptor", columns="dataset", values="n_rows").add_suffix("_n").reset_index()
    desc_wide = desc_wide.merge(counts, on="descriptor")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks.to_csv(OUT_CHECKS, index=False, encoding="utf-8-sig")
    desc_wide.to_csv(OUT_DESC, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 230)
    pd.set_option("display.max_colwidth", 80)
    print("\nRELATIONSHIP CHECKS (percent of APPLICABLE sampled rows where the relationship holds)")
    print(checks[["check", "CIC17_n", "CIC17_pct_holding", "CIC18_n", "CIC18_pct_holding", "abs_diff_pct_points"]].to_string(index=False))
    print("\nDESCRIPTORS")
    print(desc_wide.to_string(index=False))
    print(f"\nSaved:\n  {OUT_CHECKS}\n  {OUT_DESC}")
    print("Label-free; describes definition consistency only and does not show why the model fails.")


if __name__ == "__main__":
    main()
