"""Read-only audit of CIC-DDoS2019 before any evaluation.

PURPOSE
    Decide whether a valid BENIGN-vs-ATTACK external test of the frozen CIC17-trained model is possible.
    Answers: which files exist, which labels and how many rows, how many BENIGN rows, and how many of the
    77 model features exist under their CIC17 names or CIC18 names.

SAFETY
    Reads only. Trains nothing, loads no model. Reads the Label column for counting, which is allowed
    for an audit; no result here is a model score. Writes only new files in
    results\\cic_ddos2019_audit_v1\\ and refuses to overwrite.

USAGE (PowerShell, from the project root)
    & ".\\.venv\\Scripts\\python.exe" ".\\audit_cic_ddos2019.py"
    Optional: --dir "D:\\path\\to\\CIC-DDoS2019"   (default: data for research\\CIC-DDoS2019, searched recursively)
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

ENC = "utf-8-sig"
CHUNK = 500_000
ID_LIKE = {"flow id", "source ip", "destination ip", "src ip", "dst ip", "source port", "src port",
           "timestamp", "unnamed: 0", "simillarhttp", "similarhttp", "inbound"}


def clean(x: object) -> str:
    return " ".join(str(x).replace("\ufeff", "").split())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\RF_CrossDataset_Research")
    ap.add_argument("--dir", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    src = Path(a.dir) if a.dir else root / "data for research" / "CIC-DDoS2019"
    out = root / "results" / "cic_ddos2019_audit_v1"
    outs = {k: out / f"{k}.csv" for k in ("files_inventory", "label_counts", "schema_match")}
    if any(p.exists() for p in outs.values()):
        raise SystemExit(f"Refusing to overwrite existing audit output in {out}")
    if not src.is_dir():
        raise SystemExit(f"Folder not found: {src}")
    files = sorted(p for p in src.rglob("*.csv") if p.is_file())
    if not files:
        raise SystemExit(f"No CSV files under {src}")
    m = pd.read_csv(root / "results" / "cross_dataset" / "feature_mapping_used.csv", encoding=ENC)
    f17 = [clean(x) for x in m["cic17_feature"]]
    f18 = [clean(x) for x in m["cic18_feature"]]
    print(f"Found {len(files)} CSV files under {src}")

    inv, lab_rows, sch = [], [], []
    for i, p in enumerate(files, 1):
        cols = [clean(c) for c in pd.read_csv(p, nrows=0, encoding=ENC, encoding_errors="replace").columns]
        label_col = next((c for c in cols if c.casefold() in ("label", "class")), None)
        raw_label = None
        if label_col:
            raw_label = next(c for c in pd.read_csv(p, nrows=0, encoding=ENC, encoding_errors="replace").columns
                             if clean(c) == label_col)
        counts: Counter = Counter()
        n = blank = hdr = 0
        if raw_label:
            for ch in pd.read_csv(p, usecols=[raw_label], chunksize=CHUNK, low_memory=False,
                                  encoding=ENC, encoding_errors="replace"):
                s = ch[raw_label]
                n += len(s)
                txt = s.astype("string").str.strip()
                blank += int(txt.isna().sum() + (txt == "").sum())
                hdr += int((txt.str.casefold() == "label").sum())
                counts.update(txt.dropna()[lambda x: (x != "") & (x.str.casefold() != "label")].value_counts().to_dict())
        benign = sum(v for k, v in counts.items() if k.casefold() == "benign")
        attack = sum(counts.values()) - benign
        inv.append({"file": str(p.relative_to(src)), "size_mb": round(p.stat().st_size / 1e6, 1),
                    "n_columns": len(cols), "label_column": label_col, "data_rows": n,
                    "blank_label_rows": blank, "repeated_header_rows": hdr,
                    "benign_rows": benign, "attack_rows": attack,
                    "id_like_columns": "; ".join(c for c in cols if c.casefold() in ID_LIKE)})
        for k, v in counts.items():
            lab_rows.append({"file": str(p.relative_to(src)), "label": k, "rows": int(v)})
        cset = set(cols)
        sch.append({"file": str(p.relative_to(src)), "model_features": len(f17),
                    "found_with_cic17_names": sum(c in cset for c in f17),
                    "found_with_cic18_names": sum(c in cset for c in f18),
                    "missing_with_cic17_names": "; ".join(c for c in f17 if c not in cset)})
        print(f"[{i}/{len(files)}] {p.name}: rows {n:,}; benign {benign:,}; attack {attack:,}; "
              f"features (CIC17 names) {sch[-1]['found_with_cic17_names']}/{len(f17)}")

    out.mkdir(parents=True, exist_ok=True)
    inv_df, lab_df, sch_df = pd.DataFrame(inv), pd.DataFrame(lab_rows), pd.DataFrame(sch)
    inv_df.to_csv(outs["files_inventory"], index=False, encoding=ENC)
    lab_df.to_csv(outs["label_counts"], index=False, encoding=ENC)
    sch_df.to_csv(outs["schema_match"], index=False, encoding=ENC)

    tb, ta = int(inv_df.benign_rows.sum()), int(inv_df.attack_rows.sum())
    pd.set_option("display.width", 200)
    print("\nLABEL TOTALS (original names)")
    print(lab_df.groupby("label").rows.sum().sort_values(ascending=False).to_string())
    print(f"\nTOTAL valid rows {tb + ta:,}; BENIGN {tb:,} ({tb / max(tb + ta, 1) * 100:.3f}%); ATTACK {ta:,}")
    print(f"Files with zero BENIGN rows: {int((inv_df.benign_rows == 0).sum())} of {len(inv_df)}")
    print(f"Files with all 77 features under CIC17 names: {int((sch_df.found_with_cic17_names == len(f17)).sum())} of {len(sch_df)}")
    print(f"Columns present that look like identifiers: {sorted(set('; '.join(inv_df.id_like_columns).split('; ')) - {''})}")
    print(f"\nSaved to: {out}")
    print("Audit only. Names matching does not prove equal feature definitions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
