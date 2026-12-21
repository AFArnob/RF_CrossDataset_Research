"""
make_results_figures.py  --  Results figures R2 to R5 (draft v1, 2026-10-26)

Draws, from saved result CSV files only (no dataset is read, no model is run):
  Fig. R2  Detected and missed ATTACK flows per CSE-CIC-IDS2018 file, with per-file ROC-AUC
  Fig. R3  Ranking (ROC-AUC) versus decision (ATTACK recall at 0.5) per attack label
           (a) CSE-CIC-IDS2018, post-hoc, 3 seeds   (b) CIC-DDoS2019 day 03-11, pre-specified, seed 42
  Fig. R4  Score distributions per attack label next to BENIGN flows of the same file (seed 42)
  Fig. R5  Pre-specified feature-group ablation E0 to E4 (per-seed values and means)

Inputs (found by file name anywhere under <root>\\results, or given explicitly):
  ablation_summary_v1.csv                  one row per variant x seed (overall metrics)
  ablation_per_file_long_v1.csv            one row per run x CSE-CIC-IDS2018 file
  score_shift_summary_posthoc.csv          results\\ablation_v1\\analysis_v1 (per-file AUC, 3 seeds)
  score_quantiles_by_label_posthoc.csv     results\\ablation_v1\\analysis_v1 (per file x label quantiles)
  per_label_metrics.csv                    results\\cic_ddos2019_eval_v1 (CIC-DDoS2019 per label)

Output (new folder; the script refuses to overwrite):
  <root>\\results\\figures_results_v2\\
     Fig_R2_per_file_missed.pdf/.png, Fig_R3_ranking_vs_decision.pdf/.png,
     Fig_R4_score_distributions.pdf/.png, Fig_R5_ablation.pdf/.png
     data_Fig_R2.csv ... data_Fig_R5.csv   (the exact numbers plotted)
     figure_manifest.json                  (SHA256 of every input and output, versions, checks)

Status of the plotted values: R2, R5 and R3b are verified results; R3a and R4 combine CSE-CIC-IDS2018
labels with model scores after the primary result was known (post-hoc, descriptive).

Run (Windows PowerShell):
  cd D:\\RF_CrossDataset_Research
  .\\.venv\\Scripts\\python.exe make_results_figures.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ENC = "utf-8-sig"
CM = 1 / 2.54  # inches per cm

# Okabe-Ito colours (validated pairs: blue/vermilion ΔE 21.9 under protanopia)
BLUE, VERM, GREEN, ORANGE = "#0072B2", "#D55E00", "#009E73", "#E69F00"
GREY_DARK, GREY_MID, GREY_LIGHT, INK = "#5f5f5f", "#8c8c8c", "#e9e9e9", "#222222"

TOTAL_ROWS_CIC18 = 16_232_943
TOTAL_MISSED_CIC18 = 2_707_290
TOTAL_ATTACK_CIC18 = 2_748_235
CIC19_ROWS = 20_364_525

LABEL_SHORT = {
    "DDOS attack-HOIC": "DDoS HOIC",
    "DDoS attacks-LOIC-HTTP": "DDoS LOIC-HTTP",
    "DDOS attack-LOIC-UDP": "DDoS LOIC-UDP",
    "DoS attacks-Hulk": "DoS Hulk",
    "DoS attacks-SlowHTTPTest": "DoS SlowHTTPTest",
    "DoS attacks-GoldenEye": "DoS GoldenEye",
    "DoS attacks-Slowloris": "DoS Slowloris",
    "FTP-BruteForce": "FTP brute force",
    "SSH-Bruteforce": "SSH brute force",
    "Infilteration": "Infiltration",
    "Bot": "Bot",
    "Brute Force -Web": "Brute Force Web",
    "Brute Force -XSS": "Brute Force XSS",
    "SQL Injection": "SQL Injection",
}


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GREY_DARK, "axes.linewidth": 0.6,
        "xtick.color": GREY_DARK, "ytick.color": GREY_DARK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.labelcolor": INK, "text.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
        "legend.frameon": False,
    })


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


def find(root: Path, name: str, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"Not found: {p}")
        return p
    hits = [p for p in (root / "results").rglob(name) if "_incomplete" not in str(p)]
    if not hits:
        raise SystemExit(f"Could not find {name} under {root / 'results'}; pass it with the matching --option")
    if len(hits) > 1:
        raise SystemExit(f"Found {len(hits)} copies of {name}; pass one explicitly:\n  " + "\n  ".join(map(str, hits)))
    return hits[0]


def file_date(fname: str) -> str:
    return fname.replace("_TrafficForML_CICFlowMeter.csv", "").replace(".csv", "")


def save(fig, out: Path, stem: str, produced: list) -> None:
    for ext in ("pdf", "png"):
        p = out / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
        produced.append(p)
    plt.close(fig)


def check(cond: bool, msg: str, checks: list) -> None:
    checks.append({"check": msg, "passed": bool(cond)})
    if not cond:
        raise SystemExit(f"CHECK FAILED: {msg}")


# --------------------------------------------------------------------------- Fig. R2
def fig_r2(per_file: pd.DataFrame, shift: pd.DataFrame, out: Path, produced: list, checks: list) -> None:
    e = per_file[per_file["run"] == "E0_seed42"].copy()
    e["file_date"] = e["file"].map(file_date)
    e["attack_rows"] = e["tp"] + e["fn"]
    check(int(e["rows_evaluated"].sum()) == TOTAL_ROWS_CIC18, "R2: per-file rows sum to 16,232,943", checks)
    check(int(e["fn"].sum()) == TOTAL_MISSED_CIC18, "R2: per-file missed attacks sum to 2,707,290", checks)
    check(int(e["attack_rows"].sum()) == TOTAL_ATTACK_CIC18, "R2: per-file attack rows sum to 2,748,235", checks)

    s = shift[shift["run"].str.startswith("E0_")].copy()
    s["file_date"] = s["file"].map(file_date)
    auc = s.groupby("file_date")["roc_auc"].agg(auc_mean="mean", auc_min="min", auc_max="max")
    check(len(auc) == 10 and s.groupby("file_date").size().eq(3).all(), "R2: three seeds per file in score summary", checks)
    e = e.merge(auc, left_on="file_date", right_index=True, how="left")
    check(e["auc_mean"].notna().all(), "R2: every file has a per-file AUC", checks)
    e = e.sort_values("attack_rows", ascending=True).reset_index(drop=True)  # largest at top
    e[["file_date", "rows_evaluated", "attack_rows", "tp", "fn", "attack_recall", "roc_auc",
       "auc_mean", "auc_min", "auc_max"]].rename(columns={"roc_auc": "roc_auc_seed42"}).to_csv(
        out / "data_Fig_R2.csv", index=False, encoding=ENC)

    high = e[e["auc_mean"] >= 0.95]
    checks.append({"check": f"R2 info: files with 3-seed mean AUC >= 0.95 hold {int(high['fn'].sum()):,} misses "
                            f"({high['fn'].sum() / TOTAL_MISSED_CIC18:.1%})", "passed": True})

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(17.5 * CM, 7.2 * CM), sharey=True,
                                  gridspec_kw={"width_ratios": [7, 3], "wspace": 0.06})
    y = np.arange(len(e))
    h = 0.62
    ax.barh(y, e["fn"] / 1e3, height=h, color=VERM, label="Missed (FN)", edgecolor="white", linewidth=0.5)
    ax.barh(y, e["tp"] / 1e3, left=e["fn"] / 1e3, height=h, color=BLUE, label="Detected (TP)",
            edgecolor="white", linewidth=0.5)
    for yi, (tot, rec, tp) in enumerate(zip(e["attack_rows"], e["attack_recall"], e["tp"])):
        ax.text(tot / 1e3 + 8, yi, f"recall {rec:.3f}  (TP {int(tp):,})", va="center", ha="left",
                fontsize=6.5, color=INK)
    ax.set_yticks(y, [f"{d}  (n = {n:,})" for d, n in zip(e["file_date"], e["attack_rows"])])
    ax.set_xlim(0, 870)
    ax.set_xlabel("ATTACK flows (thousands)")
    ax.xaxis.grid(True, color=GREY_LIGHT, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", handlelength=1.2)
    ax.text(0.0, 1.02, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8)

    ax2.axvspan(0.95, 1.02, color=GREY_LIGHT, zorder=0)
    ax2.axvline(0.5, color=GREY_MID, linestyle="--", linewidth=0.8)
    ax2.text(0.5, len(e) - 0.35, "chance", ha="center", va="bottom", fontsize=6.5, color=GREY_DARK)
    ax2.text(0.975, len(e) - 0.35, "≥ 0.95", ha="center", va="bottom", fontsize=6.5, color=GREY_DARK)
    ax2.hlines(y, e["auc_min"], e["auc_max"], color=INK, linewidth=1.0)
    ax2.plot(e["auc_mean"], y, "o", color=INK, markersize=4.2, markeredgecolor="white", markeredgewidth=0.6)
    ax2.set_xlim(0, 1.02)
    ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("Per-file ROC-AUC (mean, range of 3 seeds)")
    ax2.xaxis.grid(True, color=GREY_LIGHT, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="y", length=0)
    ax2.text(0.0, 1.02, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=8)
    save(fig, out, "Fig_R2_per_file_missed", produced)


# --------------------------------------------------------------------------- Fig. R3
def per_label_cic18(q: pd.DataFrame, checks: list) -> pd.DataFrame:
    a = q[(q["is_attack"].astype(str).str.lower() == "true") & q["run"].str.startswith("E0_")].copy()
    a["w_auc"] = a["n"] * a["roc_auc_vs_file_benign"]
    a["w_share"] = a["n"] * a["share_ge_0.5"]
    g = a.groupby(["original_label", "run"])[["n", "w_auc", "w_share"]].sum()
    g["auc"] = g["w_auc"] / g["n"]
    g["share"] = g["w_share"] / g["n"]
    r = g.groupby("original_label").agg(rows=("n", "first"), auc_mean=("auc", "mean"), auc_min=("auc", "min"),
                                        auc_max=("auc", "max"), share_mean=("share", "mean"),
                                        share_min=("share", "min"), share_max=("share", "max"))
    check(g.groupby("original_label").size().eq(3).all(), "R3a: three seeds for every CSE-CIC-IDS2018 label", checks)
    check(int(r["rows"].sum()) == TOTAL_ATTACK_CIC18, "R3a: label rows sum to 2,748,235 ATTACK flows", checks)
    r = r.reset_index()
    r["label"] = r["original_label"].map(LABEL_SHORT).fillna(r["original_label"])
    return r.sort_values("rows", ascending=False)


CAT_COL = {"AUC >= 0.90, recall <= 0.10": VERM, "recall > 0.10": BLUE, "AUC < 0.90, recall <= 0.10": GREY_DARK}
CAT_MARK = {"AUC >= 0.90, recall <= 0.10": "o", "recall > 0.10": "D", "AUC < 0.90, recall <= 0.10": "s"}


def category(auc: float, rec: float) -> str:
    # same cut-offs as pre-specified hypothesis H2 (AUC >= 0.90 and recall <= 0.10)
    if rec > 0.10:
        return "recall > 0.10"
    return "AUC >= 0.90, recall <= 0.10" if auc >= 0.90 else "AUC < 0.90, recall <= 0.10"


def dot_rows(ax_auc, ax_rec, d: pd.DataFrame, auc_col: str, rec_col: str, rng: bool) -> None:
    y = np.arange(len(d))[::-1]
    for ax in (ax_auc, ax_rec):
        ax.set_ylim(-0.7, len(d) - 0.3)
        ax.yaxis.grid(True, color=GREY_LIGHT, linewidth=0.5)
        ax.set_axisbelow(True)
    ax_auc.axvline(0.5, color=GREY_MID, linestyle="--", linewidth=0.8)
    ax_auc.axvline(0.9, color=GREY_MID, linestyle=":", linewidth=0.8)
    ax_rec.axvline(0.1, color=GREY_MID, linestyle=":", linewidth=0.8)
    for yi, (_, r) in zip(y, d.iterrows()):
        cat = category(r[auc_col], r[rec_col])
        col, mk = CAT_COL[cat], CAT_MARK[cat]
        if rng:
            ax_auc.hlines(yi, r["auc_min"], r["auc_max"], color=col, linewidth=1.1)
            ax_rec.hlines(yi, r["share_min"], r["share_max"], color=col, linewidth=1.1)
        for ax, x in ((ax_auc, r[auc_col]), (ax_rec, r[rec_col])):
            ax.plot(x, yi, mk, color=col, markersize=4.6, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax_rec.text(1.03, yi, f"{r[rec_col]:.3f}", va="center", ha="left", fontsize=6.3, color=INK,
                    transform=ax_rec.get_yaxis_transform())
    ax_auc.set_yticks(y, [f"{r['label']}  ({int(r['rows']):,})" for _, r in d.iterrows()], fontsize=6.6)
    ax_rec.set_yticks(y, [""] * len(d))
    ax_rec.tick_params(axis="y", length=0)


def fig_r3(q: pd.DataFrame, cic19: pd.DataFrame, out: Path, produced: list, checks: list) -> None:
    a = per_label_cic18(q, checks).sort_values("auc_mean", ascending=False)
    b = cic19[cic19["is_attack"].astype(str).str.lower() == "true"].copy()
    b["label"] = b["original_label"]
    b = b.sort_values("roc_auc_vs_all_benign", ascending=False)
    check(len(b) == 7, "R3b: seven CIC-DDoS2019 attack labels", checks)
    check(int(cic19["rows"].sum()) == CIC19_ROWS, "R3b: CIC-DDoS2019 label rows sum to 20,364,525", checks)
    a["category"] = [category(x, z) for x, z in zip(a["auc_mean"], a["share_mean"])]
    b["category"] = [category(x, z) for x, z in zip(b["roc_auc_vs_all_benign"], b["attack_recall_at_0.5"])]
    h2 = int((b["category"] == "AUC >= 0.90, recall <= 0.10").sum())
    checks.append({"check": f"R3b info: {h2} of 7 CIC-DDoS2019 labels meet the H2 condition (pre-specified: >= 4)",
                   "passed": True})
    ra = a[a["category"] == "AUC >= 0.90, recall <= 0.10"]
    checks.append({"check": f"R3a info: {len(ra)} labels with AUC >= 0.90 and recall <= 0.10 hold "
                            f"{int(ra['rows'].sum()):,} flows ({ra['rows'].sum() / TOTAL_ATTACK_CIC18:.1%} of ATTACK)",
                   "passed": True})
    a.to_csv(out / "data_Fig_R3a.csv", index=False, encoding=ENC)
    b[["label", "rows", "roc_auc_vs_all_benign", "attack_recall_at_0.5", "p50", "category"]].to_csv(
        out / "data_Fig_R3b.csv", index=False, encoding=ENC)

    fig, axs = plt.subplots(2, 2, figsize=(17.5 * CM, 12.2 * CM), sharex="col",
                            gridspec_kw={"height_ratios": [len(a), len(b)], "hspace": 0.32, "wspace": 0.08})
    dot_rows(axs[0, 0], axs[0, 1], a, "auc_mean", "share_mean", rng=True)
    dot_rows(axs[1, 0], axs[1, 1], b, "roc_auc_vs_all_benign", "attack_recall_at_0.5", rng=False)
    for ax in axs[:, 0]:
        ax.set_xlim(0, 1.02)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
    for ax in axs[:, 1]:
        ax.set_xlim(-0.02, 1.0)
    axs[0, 0].set_title("(a) CSE-CIC-IDS2018: post-hoc, mean and range of 3 seeds; AUC vs BENIGN of the same file",
                        loc="left", fontsize=7.2, x=-0.62, pad=12)
    axs[1, 0].set_title("(b) CIC-DDoS2019 day 03-11: pre-specified, seed 42; AUC vs all BENIGN flows of the day",
                        loc="left", fontsize=7.2, x=-0.62, pad=12)
    axs[0, 0].text(0.5, len(a) - 0.25, "chance", ha="center", va="bottom", fontsize=6.2, color=GREY_DARK)
    axs[0, 0].text(0.9, len(a) - 0.25, "0.90", ha="center", va="bottom", fontsize=6.2, color=GREY_DARK)
    axs[0, 1].text(0.1, len(a) - 0.25, "0.10", ha="center", va="bottom", fontsize=6.2, color=GREY_DARK)
    axs[0, 1].text(1.03, len(a) - 0.25, "recall", ha="left", va="bottom", fontsize=6.2, color=GREY_DARK,
                   transform=axs[0, 1].get_yaxis_transform())
    axs[1, 0].set_xlabel("ROC-AUC (ranking; higher = attacks scored above benign)")
    axs[1, 1].set_xlabel("ATTACK recall at threshold 0.5 (decision)")
    handles = [Line2D([], [], marker=CAT_MARK[c], color=CAT_COL[c], linestyle="", markersize=4.6,
                      markeredgecolor="white", label=c.replace(">=", "≥").replace("<=", "≤")) for c in CAT_COL]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.035), handletextpad=0.3,
               columnspacing=1.8, title="Category (same cut-offs as pre-specified H2); numbers in brackets = flows",
               title_fontsize=6.5)
    save(fig, out, "Fig_R3_ranking_vs_decision", produced)


# --------------------------------------------------------------------------- Fig. R4
def fig_r4(q: pd.DataFrame, out: Path, produced: list, checks: list) -> None:
    s = q[q["run"] == "E0_seed42"].copy()
    s["is_attack_b"] = s["is_attack"].astype(str).str.lower() == "true"
    att = s[s["is_attack_b"] & (s["n"] >= 1000)].copy()
    ben = s[~s["is_attack_b"]].set_index("file")
    check(len(att) == 12, "R4: 12 (file, attack label) groups with at least 1,000 flows", checks)
    att = att.sort_values("n", ascending=False).reset_index(drop=True)

    rows, stats, pos, cols = [], [], [], []
    n = len(att)
    for i, r in att.iterrows():
        c = n - 1 - i  # largest group at top
        b = ben.loc[r["file"]]
        for kind, src, dy in (("BENIGN", b, -0.19), ("ATTACK", r, 0.19)):
            stats.append(dict(med=src["p50"], q1=src["p25"], q3=src["p75"], whislo=src["p05"], whishi=src["p95"],
                              fliers=[], label=""))
            pos.append(c + dy)
            cols.append(kind)
            rows.append({"file": r["file"], "attack_label": r["original_label"], "box": kind, "n": int(src["n"]),
                         "p05": src["p05"], "p25": src["p25"], "p50": src["p50"], "p75": src["p75"],
                         "p95": src["p95"], "share_ge_0.5": src["share_ge_0.5"]})
    pd.DataFrame(rows).to_csv(out / "data_Fig_R4.csv", index=False, encoding=ENC)

    fig, ax = plt.subplots(figsize=(17.5 * CM, 11.0 * CM))
    kw = dict(positions=pos, widths=0.32, showfliers=False, patch_artist=True, manage_ticks=False)
    try:
        bx = ax.bxp(stats, orientation="horizontal", **kw)   # Matplotlib >= 3.10
    except TypeError:
        bx = ax.bxp(stats, vert=False, **kw)                 # older Matplotlib
    for j, kind in enumerate(cols):
        is_att = kind == "ATTACK"
        col = VERM if is_att else GREY_DARK
        bx["boxes"][j].set_facecolor(VERM if is_att else "#d9d9d9")
        bx["boxes"][j].set_edgecolor(col)
        bx["boxes"][j].set_linewidth(0.7)
        bx["medians"][j].set_color("white" if is_att else INK)
        bx["medians"][j].set_linewidth(1.3)
        for k in ("whiskers", "caps"):
            for ln in bx[k][2 * j: 2 * j + 2]:
                ln.set_color(col)
                ln.set_linewidth(0.7)
    for st, yy, kind in zip(stats, pos, cols):  # median markers keep near-constant distributions visible
        if kind == "ATTACK":
            ax.plot(st["med"], yy, "D", color=VERM, markersize=3.6, markeredgecolor="white", markeredgewidth=0.6,
                    zorder=4)
    ax.axvline(0.5, color=INK, linestyle="--", linewidth=0.8)
    ax.text(0.505, n - 0.45, "threshold 0.5", ha="left", va="bottom", fontsize=6.5)
    centres = [n - 1 - i for i in range(n)]
    ax.set_yticks(centres, [f"{LABEL_SHORT.get(r['original_label'], r['original_label'])}, {r['file'][:-5]}"
                            f"  ({int(r['n']):,})" for _, r in att.iterrows()], fontsize=6.6)
    for c, (_, r) in zip(centres, att.iterrows()):
        ax.text(1.02, c, f"{r['share_ge_0.5']:.3f}", va="center", ha="left", fontsize=6.4, color=INK,
                transform=ax.get_yaxis_transform())
    ax.text(1.02, n - 0.45, "share ≥ 0.5", va="bottom", ha="left", fontsize=6.3, color=GREY_DARK,
            transform=ax.get_yaxis_transform())
    ax.set_ylim(-0.6, n - 0.15)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Predicted P(ATTACK), seed 42  (box: 25th to 75th percentile; whiskers: 5th to 95th percentile)")
    ax.xaxis.grid(True, color=GREY_LIGHT, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.legend([Patch(facecolor=VERM, edgecolor=VERM), Line2D([], [], marker="D", color=VERM, linestyle="",
                                                               markersize=3.6, markeredgecolor="white"),
                Patch(facecolor="#d9d9d9", edgecolor=GREY_DARK)],
               ["Flows of the attack label (box)", "Median of the attack label", "BENIGN flows of the same file"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.07), handlelength=1.2, columnspacing=1.8)
    save(fig, out, "Fig_R4_score_distributions", produced)


# --------------------------------------------------------------------------- Fig. R5
def fig_r5(summ: pd.DataFrame, out: Path, produced: list, checks: list) -> None:
    order = ["E0", "E1", "E2", "E3", "E4"]
    check(set(summ["variant"]) == set(order) and summ.groupby("variant").size().eq(3).all(),
          "R5: five variants with three seeds each", checks)
    nf = summ.groupby("variant")["n_features"].first()
    check(nf.to_dict() == {"E0": 77, "E1": 61, "E2": 60, "E3": 57, "E4": 56}, "R5: feature counts 77/61/60/57/56", checks)
    summ = summ.copy()
    summ["seed"] = summ["seed"].astype(int)
    summ.to_csv(out / "data_Fig_R5.csv", index=False, encoding=ENC)

    metrics = [("macro_f1", "Macro-F1", (0.40, 0.54)), ("attack_recall", "ATTACK recall at 0.5", (0.0, 0.075)),
               ("pr_auc_attack", "PR-AUC (diagnostic)", (0.40, 0.80))]
    markers = {42: "o", 43: "s", 44: "^"}
    offs = {42: -0.14, 43: 0.0, 44: 0.14}
    fig, axes = plt.subplots(1, 3, figsize=(17.5 * CM, 6.2 * CM), gridspec_kw={"wspace": 0.38})
    for ax, (col, name, lim), letter in zip(axes, metrics, "abc"):
        e0 = summ.loc[summ["variant"] == "E0", col].mean()
        if col != "pr_auc_attack":
            ax.axhspan(max(lim[0], e0 - 0.05), min(lim[1], e0 + 0.05), color=GREY_LIGHT, zorder=0, linewidth=0)
        ax.axhline(e0, color=GREY_MID, linewidth=0.7, linestyle=":")
        for i, v in enumerate(order):
            d = summ[summ["variant"] == v]
            for _, r in d.iterrows():
                ax.plot(i + offs[r["seed"]], r[col], markers[r["seed"]], color=BLUE, markersize=4.2,
                        markeredgecolor="white", markeredgewidth=0.5, zorder=3)
            m = d[col].mean()
            ax.hlines(m, i - 0.26, i + 0.26, color=INK, linewidth=1.4, zorder=4)
        ax.set_xticks(range(5), [f"{v}\n({nf[v]})" for v in order])
        ax.set_xlim(-0.6, 4.6)
        ax.set_ylim(*lim)
        ax.set_title(f"({letter}) {name}", loc="left")
        ax.yaxis.grid(True, color=GREY_LIGHT, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].text(4.55, summ.loc[summ['variant'] == 'E0', 'macro_f1'].mean() + 0.047,
                 "materiality band\n(E0 ± 0.05, pre-specified)", ha="right", va="top", fontsize=6, color=GREY_DARK)
    seed_handles = [Line2D([], [], marker=markers[s], color=BLUE, linestyle="", markersize=4.2,
                           markeredgecolor="white", label=f"seed {s}") for s in (42, 43, 44)]
    seed_handles.append(Line2D([], [], color=INK, linewidth=1.4, label="mean of 3 seeds"))
    seed_handles.append(Line2D([], [], color=GREY_MID, linewidth=0.7, linestyle=":", label="E0 mean"))
    fig.legend(handles=seed_handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.17), handletextpad=0.3,
               columnspacing=1.4)
    fig.text(0.5, -0.21, "Variant (number of features): E0 all; E1 constant/duplicate removed; E2 E1 − Destination Port; "
             "E3 E1 − 4 packet-length statistics; E4 E2 and E3", ha="center", fontsize=6.3, color=GREY_DARK)
    save(fig, out, "Fig_R5_ablation", produced)


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=r"D:\RF_CrossDataset_Research")
    ap.add_argument("--out", default=None, help="output folder (default <root>\\results\\figures_results_v2)")
    ap.add_argument("--ablation-summary")
    ap.add_argument("--per-file-long")
    ap.add_argument("--score-summary")
    ap.add_argument("--label-quantiles")
    ap.add_argument("--cic19-per-label")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "results" / "figures_results_v2"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to overwrite existing output folder: {out}\nUse --out with a new folder name.")

    inputs = {
        "ablation_summary": find(root, "ablation_summary_v1.csv", a.ablation_summary),
        "per_file_long": find(root, "ablation_per_file_long_v1.csv", a.per_file_long),
        "score_summary": find(root, "score_shift_summary_posthoc.csv", a.score_summary),
        "label_quantiles": find(root, "score_quantiles_by_label_posthoc.csv", a.label_quantiles),
        "cic19_per_label": find(root, "per_label_metrics.csv", a.cic19_per_label),
    }
    for k, p in inputs.items():
        print(f"  input {k:16s} {p}")
    out.mkdir(parents=True, exist_ok=True)
    style()
    produced, checks = [], []

    summ = pd.read_csv(inputs["ablation_summary"], encoding=ENC)
    per_file = pd.read_csv(inputs["per_file_long"], encoding=ENC)
    shift = pd.read_csv(inputs["score_summary"], encoding=ENC)
    q = pd.read_csv(inputs["label_quantiles"], encoding=ENC)
    c19 = pd.read_csv(inputs["cic19_per_label"], encoding=ENC)

    e0 = summ[summ["run"] == "E0_seed42"].iloc[0]
    check([int(e0.tn), int(e0.fp), int(e0.fn), int(e0.tp)] == [13481733, 2975, 2707290, 40945],
          "Primary confusion matrix E0 seed 42 equals [[13481733, 2975], [2707290, 40945]]", checks)

    fig_r2(per_file, shift, out, produced, checks)
    fig_r3(q, c19, out, produced, checks)
    fig_r4(q, out, produced, checks)
    fig_r5(summ, out, produced, checks)

    produced += sorted(out.glob("data_Fig_*.csv"))
    manifest = {
        "script": Path(__file__).name, "script_sha256": sha256(Path(__file__)),
        "created": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "matplotlib": matplotlib.__version__, "pandas": pd.__version__, "numpy": np.__version__,
        "inputs": {k: {"path": str(p), "sha256": sha256(p)} for k, p in inputs.items()},
        "outputs": {p.name: sha256(p) for p in produced},
        "checks": checks,
        "status": {"Fig_R2": "verified results", "Fig_R3a": "post-hoc, descriptive", "Fig_R3b": "pre-specified",
                   "Fig_R4": "post-hoc, descriptive", "Fig_R5": "exploratory, pre-specified plan"},
    }
    (out / "figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nChecks:")
    for c in checks:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}")
    print(f"\nWrote {len(produced)} files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
