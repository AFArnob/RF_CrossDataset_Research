"""
make_results_figures_rev1.py  --  Revised Results figures R3 (Paper Fig. 5) and R5 (Paper Fig. 7)

Draws, from saved result CSV files only (no dataset is read, no model is run), without modifying
any previous script or output folder:
  Fig. R3 (v2)  Ranking (ROC-AUC) versus decision (ATTACK recall at 0.5) per attack label
                (a) CSE-CIC-IDS2018, post-hoc, 3 seeds   (b) CIC-DDoS2019 day 03-11, pre-specified, seed 42
  Fig. R5 (v2)  Pre-specified feature-group ablation E0 to E4 (1x4 panels: Macro-F1, ATTACK recall,
                PR-AUC, ROC-AUC; per-seed values and means)

Key changes from make_results_figures_v2.py:
  - Fig. R3 (v2): eliminates top clipping via adjusted height/subplots_adjust/pad_inches; updates
    panel titles for "published labels", "pre-specified (this study)", and "all 56,965 BENIGN flows";
    updates x-label to note "p > 0.5, published labels"; annotates LDAP ROC-AUC (0.8924, < 0.90);
    flags small-n web attacks (< 1,000 flows) with a dagger footnote.
  - Fig. R5 (v2): expands to 1x4 compact panels adding ROC-AUC alongside Macro-F1, ATTACK recall,
    and PR-AUC; adds explicit y-axis labels on every panel; annotates Destination Port (E2) drop
    on PR-AUC and ROC-AUC panels; notes prevalence 0.1693 in the footnote.

Run (Windows PowerShell):
  cd D:\\RF_CrossDataset_Research
  .\\.venv\\Scripts\\python.exe make_results_figures_rev1.py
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

ENC = "utf-8-sig"
CM = 1 / 2.54  # inches per cm

# Okabe-Ito colours
BLUE, VERM, GREEN, ORANGE = "#0072B2", "#D55E00", "#009E73", "#E69F00"
GREY_DARK, GREY_MID, GREY_LIGHT, INK = "#5f5f5f", "#8c8c8c", "#e9e9e9", "#222222"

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
        "font.size": 8, "axes.titlesize": 7.6, "axes.labelsize": 7.3,
        "xtick.labelsize": 6.6, "ytick.labelsize": 6.6, "legend.fontsize": 6.6,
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


def save(fig, out: Path, stem: str, produced: list, pad_in: float = 0.10) -> None:
    for ext in ("pdf", "png"):
        p = out / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=pad_in, facecolor="white")
        produced.append(p)
    plt.close(fig)


def check(cond: bool, msg: str, checks: list) -> None:
    checks.append({"check": msg, "passed": bool(cond)})
    if not cond:
        raise SystemExit(f"CHECK FAILED: {msg}")


# --------------------------------------------------------------------------- Fig. R3 (Paper Fig. 5)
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
    if rec > 0.10:
        return "recall > 0.10"
    return "AUC >= 0.90, recall <= 0.10" if auc >= 0.90 else "AUC < 0.90, recall <= 0.10"


def dot_rows(ax_auc, ax_rec, d: pd.DataFrame, auc_col: str, rec_col: str, rng: bool, flag_small_n: bool = False) -> None:
    y = np.arange(len(d))[::-1]
    for ax in (ax_auc, ax_rec):
        ax.set_ylim(-0.7, len(d) - 0.3)
        ax.yaxis.grid(True, color=GREY_LIGHT, linewidth=0.5)
        ax.set_axisbelow(True)
    ax_auc.axvline(0.5, color=GREY_MID, linestyle="--", linewidth=0.8)
    ax_auc.axvline(0.9, color=GREY_MID, linestyle=":", linewidth=0.8)
    ax_rec.axvline(0.1, color=GREY_MID, linestyle=":", linewidth=0.8)
    ylabels = []
    for yi, (_, r) in zip(y, d.iterrows()):
        cat = category(r[auc_col], r[rec_col])
        col, mk = CAT_COL[cat], CAT_MARK[cat]
        if rng:
            ax_auc.hlines(yi, r["auc_min"], r["auc_max"], color=col, linewidth=1.1)
            ax_rec.hlines(yi, r["share_min"], r["share_max"], color=col, linewidth=1.1)
        for ax, x in ((ax_auc, r[auc_col]), (ax_rec, r[rec_col])):
            ax.plot(x, yi, mk, color=col, markersize=4.6, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax_rec.text(1.03, yi, f"{r[rec_col]:.3f}", va="center", ha="left", fontsize=6.2, color=INK,
                    transform=ax_rec.get_yaxis_transform())
        dagger = "†" if (flag_small_n and int(r["rows"]) < 1000) else ""
        ylabels.append(f"{r['label']}{dagger}  ({int(r['rows']):,})")
    ax_auc.set_yticks(y, ylabels, fontsize=6.5)
    ax_rec.set_yticks(y, [""] * len(d))
    ax_rec.tick_params(axis="y", length=0)


def fig_r3(q: pd.DataFrame, cic19: pd.DataFrame, out: Path, produced: list, checks: list) -> None:
    a = per_label_cic18(q, checks).sort_values("auc_mean", ascending=False).reset_index(drop=True)
    b = cic19[cic19["is_attack"].astype(str).str.lower() == "true"].copy()
    b["label"] = b["original_label"]
    b = b.sort_values("roc_auc_vs_all_benign", ascending=False).reset_index(drop=True)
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

    fig, axs = plt.subplots(2, 2, figsize=(17.5 * CM, 14.2 * CM), sharex="col",
                            gridspec_kw={"height_ratios": [len(a), len(b)]})
    fig.subplots_adjust(top=0.91, bottom=0.20, left=0.29, right=0.92, hspace=0.40, wspace=0.10)

    dot_rows(axs[0, 0], axs[0, 1], a, "auc_mean", "share_mean", rng=True, flag_small_n=True)
    dot_rows(axs[1, 0], axs[1, 1], b, "roc_auc_vs_all_benign", "attack_recall_at_0.5", rng=False, flag_small_n=False)

    # Annotate LDAP in panel (b) showing exact ROC-AUC just below 0.90
    y_b = np.arange(len(b))[::-1]
    for yi, (_, r) in zip(y_b, b.iterrows()):
        if "LDAP" in str(r["label"]).upper():
            val = float(r["roc_auc_vs_all_benign"])
            axs[1, 0].annotate(f"{val:.4f}", xy=(val, yi), xytext=(val - 0.11, yi),
                               ha="right", va="center", fontsize=6.0, color=GREY_DARK,
                               arrowprops=dict(arrowstyle="-", color=GREY_MID, lw=0.6))

    for ax in axs[:, 0]:
        ax.set_xlim(0, 1.02)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
    for ax in axs[:, 1]:
        ax.set_xlim(-0.02, 1.0)

    axs[0, 0].set_title("(a) CSE-CIC-IDS2018: post-hoc, mean & range of 3 seeds; AUC vs same-file BENIGN (published labels)",
                        loc="left", fontsize=7.0, x=-0.68, pad=11)
    axs[1, 0].set_title("(b) CIC-DDoS2019 day 03-11: pre-specified (this study), seed 42; AUC vs all 56,965 BENIGN flows",
                        loc="left", fontsize=7.0, x=-0.68, pad=11)

    axs[0, 0].text(0.5, len(a) - 0.22, "chance", ha="center", va="bottom", fontsize=6.0, color=GREY_DARK)
    axs[0, 0].text(0.9, len(a) - 0.22, "0.90", ha="center", va="bottom", fontsize=6.0, color=GREY_DARK)
    axs[0, 1].text(0.1, len(a) - 0.22, "0.10", ha="center", va="bottom", fontsize=6.0, color=GREY_DARK)
    axs[0, 1].text(1.03, len(a) - 0.22, "recall", ha="left", va="bottom", fontsize=6.0, color=GREY_DARK,
                   transform=axs[0, 1].get_yaxis_transform())

    axs[1, 0].set_xlabel("ROC-AUC (ranking)\nhigher = attacks scored above benign", fontsize=6.6, labelpad=4)
    axs[1, 1].set_xlabel("ATTACK recall at threshold 0.5\n(decision; p > 0.5, published labels)", fontsize=6.6, labelpad=4)

    handles = [Line2D([], [], marker=CAT_MARK[c], color=CAT_COL[c], linestyle="", markersize=4.6,
                      markeredgecolor="white", label=c.replace(">=", "≥").replace("<=", "≤")) for c in CAT_COL]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.50, 0.042), handletextpad=0.3,
               columnspacing=1.8, title="Category (same cut-offs as pre-specified H2); numbers in brackets = flows",
               title_fontsize=6.3)
    fig.text(0.50, 0.010, "† Small-n web attack classes (n < 1,000); interpret per-label rates cautiously.",
             ha="center", va="bottom", fontsize=5.9, color=GREY_DARK, style="italic")

    save(fig, out, "Fig_R3_ranking_vs_decision_v2", produced, pad_in=0.10)


# --------------------------------------------------------------------------- Fig. R5 (Paper Fig. 7)
def fig_r5(summ: pd.DataFrame, out: Path, produced: list, checks: list) -> None:
    order = ["E0", "E1", "E2", "E3", "E4"]
    check(set(summ["variant"]) == set(order) and summ.groupby("variant").size().eq(3).all(),
          "R5: five variants with three seeds each", checks)
    nf = summ.groupby("variant")["n_features"].first()
    check(nf.to_dict() == {"E0": 77, "E1": 61, "E2": 60, "E3": 57, "E4": 56}, "R5: feature counts 77/61/60/57/56", checks)
    check("roc_auc" in summ.columns, "R5: roc_auc column present in ablation_summary_v1.csv", checks)
    summ = summ.copy()
    summ["seed"] = summ["seed"].astype(int)
    summ.to_csv(out / "data_Fig_R5.csv", index=False, encoding=ENC)

    metrics = [
        ("macro_f1", "Macro-F1", "Macro-F1 (0–1)", (0.40, 0.54), True),
        ("attack_recall", "ATTACK recall", "ATTACK recall (p > 0.5)", (0.0, 0.075), True),
        ("pr_auc_attack", "PR-AUC (ranking)", "PR-AUC (prevalence 0.1693)", (0.43, 0.78), False),
        ("roc_auc", "ROC-AUC (ranking)", "ROC-AUC", (0.72, 0.90), False),
    ]
    markers = {42: "o", 43: "s", 44: "^"}
    offs = {42: -0.15, 43: 0.0, 44: 0.15}

    fig, axes = plt.subplots(1, 4, figsize=(17.5 * CM, 6.5 * CM), gridspec_kw={"wspace": 0.48})
    fig.subplots_adjust(top=0.86, bottom=0.28, left=0.07, right=0.985)

    for ax, (col, title, ylabel, lim, show_band), letter in zip(axes, metrics, "abcd"):
        e0 = summ.loc[summ["variant"] == "E0", col].mean()
        if show_band:
            ax.axhspan(max(lim[0], e0 - 0.05), min(lim[1], e0 + 0.05), color=GREY_LIGHT, zorder=0, linewidth=0)
        ax.axhline(e0, color=GREY_MID, linewidth=0.7, linestyle=":")
        for i, v in enumerate(order):
            d = summ[summ["variant"] == v]
            for _, r in d.iterrows():
                ax.plot(i + offs[r["seed"]], r[col], markers[r["seed"]], color=BLUE, markersize=3.8,
                        markeredgecolor="white", markeredgewidth=0.45, zorder=3)
            m = d[col].mean()
            ax.hlines(m, i - 0.27, i + 0.27, color=INK, linewidth=1.35, zorder=4)
        ax.set_xticks(range(5), [f"{v}\n({nf[v]})" for v in order], fontsize=6.3)
        ax.set_xlim(-0.6, 4.6)
        ax.set_ylim(*lim)
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=7.2, pad=6)
        ax.set_ylabel(ylabel, fontsize=6.6, labelpad=3)
        ax.yaxis.grid(True, color=GREY_LIGHT, linewidth=0.5)
        ax.set_axisbelow(True)

    # Materiality band label in panel (a)
    e0_f1 = summ.loc[summ["variant"] == "E0", "macro_f1"].mean()
    axes[0].text(4.52, e0_f1 + 0.046, "E0 ± 0.05\nband", ha="right", va="top", fontsize=5.4, color=GREY_DARK,
                 linespacing=1.05)

    # Callout annotations for Destination Port (E2) drop in open bottom-left whitespace
    e0_pr = summ.loc[summ["variant"] == "E0", "pr_auc_attack"].mean()
    e2_pr = summ.loc[summ["variant"] == "E2", "pr_auc_attack"].mean()
    axes[2].annotate(f"−Dest Port\n{e0_pr:.3f} → {e2_pr:.3f}",
                     xy=(1.72, e2_pr), xytext=(0.45, 0.485), ha="center", va="center",
                     fontsize=5.2, color=VERM, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=VERM, lw=0.7, shrinkA=2, shrinkB=2))

    e0_roc = summ.loc[summ["variant"] == "E0", "roc_auc"].mean()
    e2_roc = summ.loc[summ["variant"] == "E2", "roc_auc"].mean()
    axes[3].annotate(f"−Dest Port\n{e0_roc:.3f} → {e2_roc:.3f}",
                     xy=(1.72, e2_roc), xytext=(0.45, 0.755), ha="center", va="center",
                     fontsize=5.2, color=VERM, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=VERM, lw=0.7, shrinkA=2, shrinkB=2))

    seed_handles = [Line2D([], [], marker=markers[s], color=BLUE, linestyle="", markersize=3.9,
                           markeredgecolor="white", label=f"seed {s}") for s in (42, 43, 44)]
    seed_handles.append(Line2D([], [], color=INK, linewidth=1.35, label="mean of 3 seeds"))
    seed_handles.append(Line2D([], [], color=GREY_MID, linewidth=0.7, linestyle=":", label="E0 mean"))
    fig.legend(handles=seed_handles, loc="lower center", ncol=5, bbox_to_anchor=(0.50, 0.085), handletextpad=0.3,
               columnspacing=1.3, fontsize=6.2)
    fig.text(0.50, 0.02, "Variant (features): E0 all (77); E1 const/dup removed (61); E2 E1 − Destination Port (60); "
             "E3 E1 − 4 pkt-len stats (57); E4 E2 and E3 (56) | CSE-CIC-IDS2018 prevalence = 0.1693",
             ha="center", va="bottom", fontsize=5.8, color=GREY_DARK)

    save(fig, out, "Fig_R5_ablation_v2", produced, pad_in=0.08)


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=r"D:\RF_CrossDataset_Research")
    ap.add_argument("--out", default=None, help="output folder (default <root>\\results\\figures_rev1)")
    ap.add_argument("--ablation-summary")
    ap.add_argument("--label-quantiles")
    ap.add_argument("--cic19-per-label")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "results" / "figures_rev1"

    inputs = {
        "ablation_summary": find(root, "ablation_summary_v1.csv", a.ablation_summary),
        "label_quantiles": find(root, "score_quantiles_by_label_posthoc.csv", a.label_quantiles),
        "cic19_per_label": find(root, "per_label_metrics.csv", a.cic19_per_label),
    }
    for k, p in inputs.items():
        print(f"  input {k:16s} {p}")
    out.mkdir(parents=True, exist_ok=True)
    style()
    produced, checks = [], []

    summ = pd.read_csv(inputs["ablation_summary"], encoding=ENC)
    q = pd.read_csv(inputs["label_quantiles"], encoding=ENC)
    c19 = pd.read_csv(inputs["cic19_per_label"], encoding=ENC)

    e0 = summ[summ["run"] == "E0_seed42"].iloc[0]
    check([int(e0.tn), int(e0.fp), int(e0.fn), int(e0.tp)] == [13481733, 2975, 2707290, 40945],
          "Primary confusion matrix E0 seed 42 equals [[13481733, 2975], [2707290, 40945]]", checks)

    fig_r3(q, c19, out, produced, checks)
    fig_r5(summ, out, produced, checks)

    csvs = [out / "data_Fig_R3a.csv", out / "data_Fig_R3b.csv", out / "data_Fig_R5.csv"]
    produced += [p for p in csvs if p.is_file()]
    manifest = {
        "script": Path(__file__).name, "script_sha256": sha256(Path(__file__)),
        "created": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "matplotlib": matplotlib.__version__, "pandas": pd.__version__, "numpy": np.__version__,
        "inputs": {k: {"path": str(p), "sha256": sha256(p)} for k, p in inputs.items()},
        "outputs": {p.name: sha256(p) for p in produced},
        "checks": checks,
        "status": {"Fig_R3a_v2": "post-hoc, descriptive", "Fig_R3b_v2": "pre-specified (this study)",
                   "Fig_R5_v2": "exploratory, pre-specified plan"},
        "note": "Round 1 revision figures. Original make_results_figures_v2.py unchanged.",
    }
    (out / "results_figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nChecks:")
    for c in checks:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}")
    print(f"\nWrote {len(produced)} files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
