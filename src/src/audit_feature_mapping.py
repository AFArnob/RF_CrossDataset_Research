
from pathlib import Path
import pandas as pd

BASE = Path(r"D:\RF_CrossDataset_Research")
CIC17_DIR = BASE / "data" / "CIC-IDS2017"
CIC18_DIR = BASE / "data for research" / "CSE-CIC-IDS2018"
OUT_DIR = BASE / "results" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def clean_columns(path):
    df = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
    return [
        str(c).replace("\ufeff", "").strip()
        for c in df.columns
    ]

cic17_files = sorted(CIC17_DIR.glob("*.csv"))
cic18_files = sorted(CIC18_DIR.glob("*.csv"))

if len(cic17_files) != 8:
    raise RuntimeError(f"Expected 8 CIC-IDS2017 files, found {len(cic17_files)}")
if len(cic18_files) != 10:
    raise RuntimeError(f"Expected 10 CSE-CIC-IDS2018 files, found {len(cic18_files)}")

cic17_cols = clean_columns(cic17_files[0])
cic18_cols_by_file = {
    f.name: clean_columns(f)
    for f in cic18_files
}

# Exclude labels and the redundant CIC-IDS2017 header column.
cic17_features = [
    c for c in cic17_cols
    if c.lower() != "label" and c != "Fwd Header Length.1"
]

def key(name):
    return " ".join(str(name).strip().lower().split())

cic18_sets = {
    name: {key(c): c for c in cols if key(c) != "label"}
    for name, cols in cic18_cols_by_file.items()
}

common_keys = set.intersection(
    *(set(cols.keys()) for cols in cic18_sets.values())
)
all_keys = set.union(
    *(set(cols.keys()) for cols in cic18_sets.values())
)

# Common CICFlowMeter abbreviations used in the 2018 CSV format.
aliases = {
    "Destination Port": ["Dst Port"],
    "Total Fwd Packets": ["Tot Fwd Pkts"],
    "Total Backward Packets": ["Tot Bwd Pkts", "Total Bwd Packets"],
    "Total Length of Fwd Packets": ["TotLen Fwd Pkts"],
    "Total Length of Bwd Packets": ["TotLen Bwd Pkts"],
    "Fwd Packet Length Max": ["Fwd Pkt Len Max"],
    "Fwd Packet Length Min": ["Fwd Pkt Len Min"],
    "Fwd Packet Length Mean": ["Fwd Pkt Len Mean"],
    "Fwd Packet Length Std": ["Fwd Pkt Len Std"],
    "Bwd Packet Length Max": ["Bwd Pkt Len Max"],
    "Bwd Packet Length Min": ["Bwd Pkt Len Min"],
    "Bwd Packet Length Mean": ["Bwd Pkt Len Mean"],
    "Bwd Packet Length Std": ["Bwd Pkt Len Std"],
    "Flow Bytes/s": ["Flow Byts/s"],
    "Flow Packets/s": ["Flow Pkts/s"],
    "Fwd IAT Total": ["Fwd IAT Tot"],
    "Bwd IAT Total": ["Bwd IAT Tot"],
    "Fwd Header Length": ["Fwd Header Len"],
    "Bwd Header Length": ["Bwd Header Len"],
    "Fwd Packets/s": ["Fwd Pkts/s"],
    "Bwd Packets/s": ["Bwd Pkts/s"],
    "Min Packet Length": ["Pkt Len Min"],
    "Max Packet Length": ["Pkt Len Max"],
    "Packet Length Mean": ["Pkt Len Mean"],
    "Packet Length Std": ["Pkt Len Std"],
    "Packet Length Variance": ["Pkt Len Var"],
    "FIN Flag Count": ["FIN Flag Cnt"],
    "SYN Flag Count": ["SYN Flag Cnt"],
    "RST Flag Count": ["RST Flag Cnt"],
    "PSH Flag Count": ["PSH Flag Cnt"],
    "ACK Flag Count": ["ACK Flag Cnt"],
    "URG Flag Count": ["URG Flag Cnt"],
    "CWE Flag Count": ["CWE Flag Cnt"],
    "ECE Flag Count": ["ECE Flag Cnt"],
    "Average Packet Size": ["Pkt Size Avg"],
    "Avg Fwd Segment Size": ["Fwd Seg Size Avg"],
    "Avg Bwd Segment Size": ["Bwd Seg Size Avg"],
    "Fwd Avg Bytes/Bulk": ["Fwd Byts/b Avg"],
    "Fwd Avg Packets/Bulk": ["Fwd Pkts/b Avg"],
    "Fwd Avg Bulk Rate": ["Fwd Blk Rate Avg"],
    "Bwd Avg Bytes/Bulk": ["Bwd Byts/b Avg"],
    "Bwd Avg Packets/Bulk": ["Bwd Pkts/b Avg"],
    "Bwd Avg Bulk Rate": ["Bwd Blk Rate Avg"],
    "Subflow Fwd Packets": ["Subflow Fwd Pkts"],
    "Subflow Fwd Bytes": ["Subflow Fwd Byts"],
    "Subflow Bwd Packets": ["Subflow Bwd Pkts"],
    "Subflow Bwd Bytes": ["Subflow Bwd Byts"],
    "Init_Win_bytes_forward": ["Init Fwd Win Byts"],
    "Init_Win_bytes_backward": ["Init Bwd Win Byts"],
    "act_data_pkt_fwd": ["Fwd Act Data Pkts"],
    "min_seg_size_forward": ["Fwd Seg Size Min"],
}

# Match candidate names against the columns actually present.
mapping_rows = []

for feature in cic17_features:
    candidates = [feature] + aliases.get(feature, [])
    candidate_keys = {key(c) for c in candidates}

    found_in_any = sorted(
        {
            actual
            for col_map in cic18_sets.values()
            for norm, actual in col_map.items()
            if norm in candidate_keys
        }
    )

    found_in_all = sorted(
        {
            actual
            for norm, actual in cic18_sets[cic18_files[0].name].items()
            if norm in candidate_keys and norm in common_keys
        }
    )

    mapping_rows.append({
        "cic17_feature": feature,
        "candidate_cic18_names": " | ".join(candidates),
        "found_in_any_cic18_file": bool(found_in_any),
        "found_in_all_10_cic18_files": bool(found_in_all),
        "matched_cic18_names": " | ".join(found_in_any),
    })

mapping = pd.DataFrame(mapping_rows)
mapping.to_csv(OUT_DIR / "feature_mapping_candidates.csv", index=False)

# Report schema differences across the 10 CSE-CIC-IDS2018 files.
schema_rows = []
for name, col_map in cic18_sets.items():
    keys = set(col_map.keys())
    schema_rows.append({
        "file": name,
        "feature_count_excluding_label": len(keys),
        "columns_not_in_all_files": " | ".join(
            col_map[k] for k in sorted(keys - common_keys)
        ),
        "columns_missing_from_this_file": " | ".join(
            sorted(all_keys - keys)
        ),
    })

pd.DataFrame(schema_rows).to_csv(
    OUT_DIR / "cic2018_schema_differences.csv",
    index=False,
)

print("\n=== FEATURE MAPPING SUMMARY ===")
print("CIC-IDS2017 candidate features:", len(cic17_features))
print(
    "Candidates found in all 10 CSE-CIC-IDS2018 files:",
    int(mapping["found_in_all_10_cic18_files"].sum()),
)
print(
    "Candidates found in at least one CSE-CIC-IDS2018 file:",
    int(mapping["found_in_any_cic18_file"].sum()),
)

print("\n=== CANDIDATES NOT FOUND IN EVERY CSE-CIC-IDS2018 FILE ===")
print(
    mapping.loc[
        ~mapping["found_in_all_10_cic18_files"],
        ["cic17_feature", "candidate_cic18_names", "matched_cic18_names"]
    ].to_string(index=False)
)

print("\n=== CSE-CIC-IDS2018 SCHEMA DIFFERENCES ===")
print(pd.DataFrame(schema_rows).to_string(index=False))

print("\nReports saved to:", OUT_DIR.resolve())
