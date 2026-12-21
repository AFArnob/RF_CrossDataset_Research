
from pathlib import Path
import gc

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

DATA_DIR = Path("data/CIC-IDS2017")
OUT_DIR = Path("results/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DDOS_FILE = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
PORTSCAN_FILE = "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"

CHUNK_SIZE = 50_000
SAMPLE_SIZE = 10_000
SEED = 42

files = sorted(DATA_DIR.glob("*.csv"))
if not files:
    raise FileNotFoundError(f"No CSV files found: {DATA_DIR.resolve()}")

header = pd.read_csv(files[0], nrows=0, encoding="utf-8-sig")
header.columns = header.columns.str.strip()

feature_cols = [
    c for c in header.columns
    if c not in {"Label", "Fwd Header Length.1"}
]

groups = [
    "TRAIN_BENIGN",
    "TRAIN_ATTACK",
    "DDOS_TEST_BENIGN",
    "DDOS_TEST_ATTACK",
    "PORTSCAN_TEST_BENIGN",
    "PORTSCAN_TEST_ATTACK",
]

rngs = {
    group: np.random.default_rng(SEED + i)
    for i, group in enumerate(groups)
}

reservoirs = {
    group: np.empty((0, len(feature_cols)), dtype=np.float32)
    for group in groups
}
seen = {group: 0 for group in groups}


def update_reservoir(reservoir, n_seen, batch, capacity, rng):
    """Maintain a reproducible, approximately uniform row sample."""
    m = len(batch)
    if m == 0:
        return reservoir, n_seen

    new_total = n_seen + m
    sample_size = min(capacity, new_total)

    if n_seen == 0:
        if m <= capacity:
            return batch.copy(), new_total
        chosen = rng.choice(m, size=capacity, replace=False)
        return batch[chosen].copy(), new_total

    # Number of selected observations coming from previous rows.
    take_old = int(rng.hypergeometric(
        ngood=n_seen,
        nbad=m,
        nsample=sample_size,
    ))
    take_old = min(take_old, len(reservoir))
    take_new = sample_size - take_old

    old_part = (
        reservoir[rng.choice(len(reservoir), take_old, replace=False)]
        if take_old else np.empty((0, batch.shape[1]), dtype=np.float32)
    )
    new_part = (
        batch[rng.choice(m, take_new, replace=False)]
        if take_new else np.empty((0, batch.shape[1]), dtype=np.float32)
    )

    combined = np.concatenate([old_part, new_part], axis=0)
    return combined, new_total


for file in files:
    if file.name == DDOS_FILE:
        prefix = "DDOS_TEST"
    elif file.name == PORTSCAN_FILE:
        prefix = "PORTSCAN_TEST"
    else:
        prefix = "TRAIN"

    print("Sampling:", file.name)

    for chunk in pd.read_csv(
        file,
        chunksize=CHUNK_SIZE,
        low_memory=False,
        encoding="utf-8-sig",
    ):
        chunk.columns = chunk.columns.str.strip()

        labels = chunk["Label"].astype("string").str.strip()
        valid = labels.notna() & labels.ne("")
        chunk = chunk.loc[valid]
        labels = labels.loc[valid]

        X = chunk[feature_cols].apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)
        values = X.to_numpy(dtype=np.float32, copy=True)

        benign_mask = labels.eq("BENIGN").to_numpy()
        masks = {
            f"{prefix}_BENIGN": benign_mask,
            f"{prefix}_ATTACK": ~benign_mask,
        }

        for group, mask in masks.items():
            batch = values[mask]
            reservoirs[group], seen[group] = update_reservoir(
                reservoirs[group],
                seen[group],
                batch,
                SAMPLE_SIZE,
                rngs[group],
            )

        del chunk, labels, X, values
    gc.collect()

comparisons = [
    ("TRAIN_BENIGN", "DDOS_TEST_BENIGN", "DDoS file: BENIGN"),
    ("TRAIN_ATTACK", "DDOS_TEST_ATTACK", "DDoS attack vs training attacks"),
    ("TRAIN_BENIGN", "PORTSCAN_TEST_BENIGN", "PortScan file: BENIGN"),
    ("TRAIN_ATTACK", "PORTSCAN_TEST_ATTACK", "PortScan attack vs training attacks"),
]

results = []

for group_a, group_b, description in comparisons:
    A = reservoirs[group_a]
    B = reservoirs[group_b]

    print(f"\n{description}")
    print(f"Sample sizes: {len(A):,} and {len(B):,}")

    if len(A) == 0 or len(B) == 0:
        print("WARNING: One comparison group is empty.")
        continue

    for i, feature in enumerate(feature_cols):
        a = A[:, i]
        b = B[:, i]

        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]

        if len(a) < 10 or len(b) < 10:
            continue

        ks = ks_2samp(a, b, method="auto")
        wd = wasserstein_distance(a, b)

        results.append({
            "comparison": description,
            "feature": feature,
            "n_train_sample": len(a),
            "n_test_sample": len(b),
            "ks_statistic": float(ks.statistic),
            "ks_p_value": float(ks.pvalue),
            "wasserstein_distance": float(wd),
        })

result_df = pd.DataFrame(results)
if result_df.empty:
    raise ValueError("No valid feature comparisons were produced.")

output = OUT_DIR / "feature_shift_ks.csv"
result_df.sort_values(
    ["comparison", "ks_statistic"],
    ascending=[True, False],
).to_csv(output, index=False)

print("\n=== TOP 10 FEATURES BY KS STATISTIC ===")
for comparison in result_df["comparison"].unique():
    subset = result_df[result_df["comparison"] == comparison]
    subset = subset.sort_values("ks_statistic", ascending=False)

    print(f"\n{comparison}")
    print(subset[
        ["feature", "ks_statistic", "ks_p_value", "wasserstein_distance"]
    ].head(10).to_string(index=False))

print("\nFull results saved to:", output.resolve())
