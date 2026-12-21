"""
reconstruct_training_composition.py  (2026-10-26)

Purpose
  Recover which original CIC-IDS2017 labels (attack families) are in the balanced training samples
  of seeds 42, 43 and 44 (200,000 BENIGN + 200,000 ATTACK each). The original sampler kept only the
  feature matrix, so this composition was never saved (limitation in Section 6.2).

How
  The class-wise reservoir sampler draws random numbers that depend only on row counts, never on
  feature values. This script reads CIC-IDS2017 in the same file order and chunk size, replays the
  same random draws for each seed, and carries each row's original label and file along with it.
  It then checks the reconstruction against the cached training samples used by the ablation
  (results\\ablation_v1\\train_samples\\train_seed<seed>.npz): the feature matrix, the binary labels
  and the per-class row counts must match exactly, otherwise the script stops without writing results.

What it reads    CIC-IDS2017 CSV files only, plus the cached CIC-IDS2017 training samples and
                 results\\ablation_v1\\cache\\cache_meta.json (for the feature list).
What it never reads  CSE-CIC-IDS2018 or CIC-DDoS2019 data, labels or scores. No model is trained.
Output (new folder, refuses to overwrite)  results\\training_composition_v1\\
  composition_by_label.csv         seed x class x original label: sampled rows, available rows,
                                   expected rows under uniform sampling, ratio sampled/expected
  composition_by_file_label.csv    seed x file x original label: sampled rows
  reconstruction_check.json        exact-match checks, input SHA256, versions, run time

Run (Windows PowerShell; takes a few minutes, reads about 0.8 GiB):
  cd D:\\RF_CrossDataset_Research
  .\\.venv\\Scripts\\python.exe reconstruct_training_composition.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ENC = "utf-8-sig"
SEEDS = (42, 43, 44)


def load_original_module(root: Path):
    """Load the original sampler code (same lookup as ablation_run.py)."""
    candidates = [root / "src" / "src" / "cross_dataset_evaluation.py"]
    if (root / "src").is_dir():
        candidates += sorted((root / "src").rglob("cross_dataset_evaluation.py"))
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("ced_original", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, path
    raise SystemExit("cross_dataset_evaluation.py not found under <root>\\src")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest().upper()


def numeric_matrix(frame, ordered_raw_columns, canonical_features):
    """Same arithmetic as the original numeric_matrix (identical to the copy used in ablation_run.py)."""
    X_df = frame.loc[:, ordered_raw_columns].copy()
    X_df.columns = canonical_features
    for col in canonical_features:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce")
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        X = np.array(X_df.to_numpy(dtype=np.float32, na_value=np.nan), dtype=np.float32, copy=True)
    X[~np.isfinite(X)] = np.nan
    return X


class TrackedReservoir:
    """Exact replica of ClassReservoir in cross_dataset_evaluation.py, carrying label and file ids.

    The random calls (hypergeometric, then choice on the old reservoir, then choice on the batch) and
    their arguments are identical to the original, so the same seed selects the same rows.
    """

    def __init__(self, cap: int, seed: int, n_features: int):
        self.cap = cap
        self.rng = np.random.default_rng(seed)
        self.seen = {0: 0, 1: 0}
        self.X = {c: np.empty((0, n_features), dtype=np.float32) for c in (0, 1)}
        self.lab = {c: np.empty(0, dtype=np.int32) for c in (0, 1)}
        self.fil = {c: np.empty(0, dtype=np.int16) for c in (0, 1)}

    def update(self, cls: int, Xb: np.ndarray, lb: np.ndarray, fb: np.ndarray) -> None:
        m = int(Xb.shape[0])
        if m == 0:
            return
        old_seen = self.seen[cls]
        new_seen = old_seen + m
        target_size = min(self.cap, new_seen)
        n_from_old = int(self.rng.hypergeometric(old_seen, m, target_size))
        n_from_new = target_size - n_from_old
        parts_X, parts_l, parts_f = [], [], []
        if n_from_old:
            k = self.rng.choice(self.X[cls].shape[0], size=n_from_old, replace=False)
            parts_X.append(self.X[cls][k]); parts_l.append(self.lab[cls][k]); parts_f.append(self.fil[cls][k])
        if n_from_new:
            k = self.rng.choice(m, size=n_from_new, replace=False)
            parts_X.append(Xb[k]); parts_l.append(lb[k]); parts_f.append(fb[k])
        self.X[cls] = np.concatenate(parts_X, axis=0) if parts_X else self.X[cls][:0]
        self.lab[cls] = np.concatenate(parts_l) if parts_l else self.lab[cls][:0]
        self.fil[cls] = np.concatenate(parts_f) if parts_f else self.fil[cls][:0]
        self.seen[cls] = new_seen


def reconstruct(ced, train_files: list[Path], features: list[str], seeds=SEEDS, log=print):
    """Replay the sampler for all seeds in one pass over the files. Returns samplers, label names,
    and the available (population) counts per file and label."""
    cap = int(ced.MAX_TRAIN_ROWS_PER_CLASS)
    chunk_rows = int(ced.CHUNK_ROWS)
    samplers = {s: TrackedReservoir(cap, s, len(features)) for s in seeds}
    label_ids: dict[str, int] = {}
    population: dict[tuple[int, str], int] = {}
    for fi, path in enumerate(train_files):
        _, hmap = ced.index_header(path)
        label_raw = ced.locate_label_column(hmap, path)
        raw_features = [hmap[ced.norm_name(f)] for f in features]
        usecols = list(dict.fromkeys(raw_features + [label_raw]))
        reader = pd.read_csv(path, usecols=usecols, chunksize=chunk_rows, low_memory=False,
                             encoding="utf-8-sig", encoding_errors="replace")
        n_file = 0
        for chunk in reader:
            valid, y, labels = ced.labels_to_binary(chunk[label_raw])
            if not valid.any():
                continue
            X = numeric_matrix(chunk.loc[valid], raw_features, features)
            lid = np.array([label_ids.setdefault(lbl, len(label_ids)) for lbl in labels], dtype=np.int32)
            fid = np.full(len(lid), fi, dtype=np.int16)
            for lbl, cnt in zip(*np.unique(labels, return_counts=True)):
                population[(fi, str(lbl))] = population.get((fi, str(lbl)), 0) + int(cnt)
            n_file += int(valid.sum())
            for s in seeds:
                for cls in (0, 1):
                    mask = y == cls
                    if mask.any():
                        samplers[s].update(cls, X[mask], lid[mask], fid[mask])
        log(f"  {fi + 1}/{len(train_files)} {path.name}: {n_file:,} valid rows")
    names = {v: k for k, v in label_ids.items()}
    return samplers, names, population


def assemble(sampler: TrackedReservoir, seed: int):
    """Concatenate and shuffle exactly as ablation_run.get_training_sample does."""
    X = np.concatenate((sampler.X[0], sampler.X[1]), axis=0)
    y = np.concatenate((np.zeros(len(sampler.X[0]), np.uint8), np.ones(len(sampler.X[1]), np.uint8)))
    lab = np.concatenate((sampler.lab[0], sampler.lab[1]))
    fil = np.concatenate((sampler.fil[0], sampler.fil[1]))
    order = np.random.default_rng(seed).permutation(len(y))
    return X[order], y[order], lab[order], fil[order]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\RF_CrossDataset_Research")
    a = ap.parse_args(argv)
    root = Path(a.root)
    t0 = time.time()
    out = root / "results" / "training_composition_v1"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to overwrite existing output folder: {out}")
    abl = root / "results" / "ablation_v1"
    meta = json.loads((abl / "cache" / "cache_meta.json").read_text(encoding="utf-8"))
    features = list(meta["features"])
    cached = {s: abl / "train_samples" / f"train_seed{s}.npz" for s in SEEDS}
    for s, p in cached.items():
        if not p.is_file():
            raise SystemExit(f"Cached training sample missing: {p}")
    train_files = sorted((root / "data" / "CIC-IDS2017").glob("*.csv"))
    if len(train_files) != 8:
        raise SystemExit(f"Expected 8 CIC-IDS2017 CSV files, found {len(train_files)}")
    ced, ced_path = load_original_module(root)
    print(f"Original sampler code: {ced_path}")
    print(f"Replaying the reservoir sampler for seeds {SEEDS} over {len(train_files)} CIC-IDS2017 files...")
    samplers, names, population = reconstruct(ced, train_files, features)

    checks, rows_lab, rows_file = [], [], []
    avail_lab: dict[str, int] = {}
    for (fi, lbl), n in population.items():
        avail_lab[lbl] = avail_lab.get(lbl, 0) + n
    for s in SEEDS:
        X, y, lab, fil = assemble(samplers[s], s)
        z = np.load(cached[s])
        ok_shape = X.shape == z["X"].shape
        ok_X = ok_shape and bool(np.array_equal(X, z["X"], equal_nan=True))
        ok_y = ok_shape and bool(np.array_equal(y, z["y"]))
        ok_seen = [samplers[s].seen[0], samplers[s].seen[1]] == [int(v) for v in z["seen"]]
        for name, ok in (("feature matrix identical", ok_X), ("binary labels identical", ok_y),
                         ("rows seen per class identical", ok_seen)):
            checks.append({"seed": s, "check": name, "passed": bool(ok)})
            print(f"  [{'PASS' if ok else 'FAIL'}] seed {s}: {name}")
        if not (ok_X and ok_y and ok_seen):
            raise SystemExit("Reconstruction does not match the cached training sample. No results written.")
        seen = samplers[s].seen
        df = pd.DataFrame({"label": [names[i] for i in lab], "y": y, "file": [train_files[i].name for i in fil]})
        for (lbl, cls), n in df.groupby(["label", "y"]).size().items():
            expected = avail_lab[lbl] * len(samplers[s].X[cls]) / seen[cls]
            rows_lab.append({"seed": s, "class": "ATTACK" if cls else "BENIGN", "original_label": lbl,
                             "sampled_rows": int(n), "available_rows": int(avail_lab[lbl]),
                             "share_of_class_sample": n / len(samplers[s].X[cls]),
                             "expected_rows_uniform": expected, "ratio_sampled_to_expected": n / expected})
        for (f, lbl), n in df.groupby(["file", "label"]).size().items():
            rows_file.append({"seed": s, "file": f, "original_label": lbl, "sampled_rows": int(n)})
        missing = sorted(set(avail_lab) - set(df["label"]))
        if missing:
            print(f"  seed {s}: labels present in CIC-IDS2017 but absent from the sample: {missing}")

    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_lab).sort_values(["seed", "class", "sampled_rows"], ascending=[True, True, False]).to_csv(
        out / "composition_by_label.csv", index=False, encoding=ENC)
    pd.DataFrame(rows_file).to_csv(out / "composition_by_file_label.csv", index=False, encoding=ENC)
    report = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_min": round((time.time() - t0) / 60, 2),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "original_sampler_code": str(ced_path), "original_sampler_sha256": sha256_file(ced_path),
        "cic17_files": [p.name for p in train_files],
        "cached_samples_sha256": {str(s): sha256_file(p) for s, p in cached.items()},
        "checks": checks,
        "reads_cic18_or_cic19": False,
    }
    (out / "reconstruction_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lab_df = pd.DataFrame(rows_lab)
    view = lab_df[(lab_df["seed"] == 42) & (lab_df["class"] == "ATTACK")].sort_values("sampled_rows", ascending=False)
    print("\nSeed 42 ATTACK sample by original label (sampled / available, ratio to uniform expectation):")
    for _, r in view.iterrows():
        print(f"  {r['original_label'][:40]:40s} {r['sampled_rows']:>8,} / {r['available_rows']:>8,}"
              f"   ratio {r['ratio_sampled_to_expected']:.3f}")
    print(f"\nWrote results to {out}  ({report['elapsed_min']} min)")
    print("Reads CIC-IDS2017 only; no CSE-CIC-IDS2018 or CIC-DDoS2019 data were used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
