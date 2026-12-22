"""
make_methods_figures_rev1.py  --  Revised Methods schematics M1 to M3 (Round 1 revision)

Creates _v2 versions of Fig. M1 (Paper Fig. 1), Fig. M2 (Paper Fig. 2), and Fig. M3 (Paper Fig. 3)
into results\\figures_rev1\\ without modifying any previous script or output folder.

Key changes from make_methods_figures_v2.py:
  - Fig. M1: replaces "Confirmatory" with "Pre-specified (this study)" / "locally frozen plan",
             clarifies P3 uses a 64-bit hash-based approximation, adds a subtle model-config note.
  - Fig. M2: increases canvas height (8.2 -> 8.9 cm) and uses bbox_inches="tight" with generous
             pad_inches to eliminate top clipping of the P5 side branch and step badges.
  - Fig. M3: replaces "confirmatory run" with "pre-specified run" in legend.
  - Saves to results\\figures_rev1\\ with _v2 stems and methods_figure_manifest.json.

Run (Windows PowerShell):
  cd D:\\RF_CrossDataset_Research
  .\\.venv\\Scripts\\python.exe make_methods_figures_rev1.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle, Arc  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

CM = 1 / 2.54
BLUE, VERM, GREEN, ORANGE = "#0072B2", "#D55E00", "#009E73", "#E69F00"
SKY_FILL, GREEN_FILL, ORANGE_FILL = "#dceaf5", "#d9f0e8", "#fdf0dc"
GREY, GREY_DARK, GREY_LIGHT, INK = "#8c8c8c", "#5f5f5f", "#ececec", "#222222"


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "text.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    })


def canvas(w_cm: float, h_cm: float):
    fig = plt.figure(figsize=(w_cm * CM, h_cm * CM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_cm)
    ax.set_ylim(0, h_cm)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text="", *, ec=GREY_DARK, fc="white", lw=0.8, ls="-", fs=6.5, weight="normal",
        ha="center", pad=0.06, r=0.12, color=INK, z=2):
    """Rounded box with lower-left corner (x, y), size (w, h) in cm."""
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", ec=ec, fc=fc, lw=lw,
                       ls=ls, zorder=z)
    ax.add_patch(p)
    if text:
        tx = x + w / 2 if ha == "center" else x + pad + 0.08
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, fontweight=weight, color=color,
                zorder=z + 1, linespacing=1.15)
    return p


def arrow(ax, x0, y0, x1, y1, *, color=INK, lw=0.8, ls="-", head=True, z=1, ms=6):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=z,
                arrowprops=dict(arrowstyle="-|>" if head else "-", color=color, lw=lw, linestyle=ls,
                                mutation_scale=ms, shrinkA=0, shrinkB=0))


def line(ax, xs, ys, *, color=INK, lw=0.8, ls="-", z=1):
    ax.add_line(Line2D(xs, ys, color=color, lw=lw, linestyle=ls, zorder=z, solid_capstyle="butt"))


def padlock(ax, x, y, s=0.16, color=GREEN):
    """Small padlock centred at (x, y); s = body half-width in cm."""
    ax.add_patch(Rectangle((x - s, y - s * 0.95), 2 * s, 1.3 * s, fc=color, ec=color, lw=0.5, zorder=6))
    ax.add_patch(Arc((x, y + 0.35 * s), 1.3 * s, 1.5 * s, theta1=0, theta2=180, ec=color, lw=1.1, zorder=6))


def save(fig, out: Path, stem: str, produced: list, pad_in: float = 0.10) -> None:
    for ext in ("pdf", "png"):
        p = out / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=pad_in, facecolor="white")
        produced.append(p)
    plt.close(fig)


# =============================================================================================== M1
def fig_m1(out: Path, produced: list) -> None:
    W, H = 17.5, 10.35
    fig, ax = canvas(W, H)

    # geometry (cm) — shifted up +0.35 cm to make room for subtle config note at bottom
    yoff = 0.32
    dx, dw = 0.2, 3.2                              # dataset column
    bx_feat, bx_eval, bx_fit = 3.72, 4.17, 4.62    # buses, left to right
    px, pw, ph, gap = 5.0, 7.85, 0.78, 0.98        # protocol column
    ox = px + pw + 0.42                            # output column
    top = 8.95 + yoff
    ys = [top - i * gap for i in range(8)]         # centres of P1..P8

    ax.text(dx, 9.72 + yoff, "Datasets", fontsize=7.5, fontweight="bold")
    ax.text(px, 9.72 + yoff, "Analyses", fontsize=7.5, fontweight="bold")
    ax.text(ox, 9.72 + yoff, "Main outputs", fontsize=7.5, fontweight="bold")

    # dataset boxes
    ds = {
        "17": ("CIC-IDS2017", "8 CSV files\n2,830,743 labelled flows\nTraining source", ys[1] + 0.15, 2.0, BLUE, SKY_FILL),
        "18": ("CSE-CIC-IDS2018", "10 CSV files\n16,232,943 labelled flows\nExternal test only", ys[4] - 0.1, 2.0,
               GREY_DARK, "white"),
        "19": ("CIC-DDoS2019, day 03-11", "7 CSV files\n20,364,525 labelled flows\nPre-specified test only",
               (ys[6] + ys[7]) / 2, 1.75, GREEN, "white"),
    }
    for name, sub, yc, hh, ec, fc in ds.values():
        box(ax, dx, yc - hh / 2, dw, hh, "", ec=ec, fc=fc, lw=1.0)
        ax.text(dx + 0.16, yc + hh / 2 - 0.22, name, fontsize=6.9, fontweight="bold", va="top")
        ax.text(dx + 0.16, yc + hh / 2 - 0.6, sub, fontsize=6.1, va="top", linespacing=1.3)

    # separator between training source and test datasets
    ysep = (ds["17"][2] - 1.0 + ds["18"][2] + 1.0) / 2 + 0.2
    line(ax, [dx, dx + dw], [ysep, ysep], color=VERM, lw=1.3, ls=(0, (4, 2)), z=3)
    ax.text(dx + dw / 2, ysep - 0.07, "below: never used for fitting, imputation,\nfeature rules or model selection",
            fontsize=5.3, color=VERM, ha="center", va="top", linespacing=1.05,
            bbox=dict(fc="white", ec="none", pad=0.15), zorder=4)

    # protocol boxes
    P = [
        ("P1", "Random stratified split within CIC-IDS2017\n(80/20; RF, 200 trees)", "grey"),
        ("P2", "File holdout within CIC-IDS2017\n(train on 6 files; test on Friday DDoS and PortScan files)", "grey"),
        ("P3", "Overlap-controlled file holdout\n(62,928 training rows removed; 64-bit hash-based approximation)", "grey"),
        ("P4", "External test CIC-IDS2017 → CSE-CIC-IDS2018 (balanced 400,000-row\n"
               "training sample; RF, 120 trees; seed 42 primary, seeds 43 and 44)", "primary"),
        ("P5", "Feature-group ablation E0 to E4 on CSE-CIC-IDS2018\n(5 variants × 3 seeds; plan frozen before the runs)",
         "explor"),
        ("P6", "Score-distribution analysis of the saved P4 probabilities\n(per file and per original label)", "posthoc"),
        ("P7", "Pre-specified test on CIC-DDoS2019 (within this study)\n(frozen P4 model; locally frozen plan, evaluated once)", "confirm"),
        ("P8", "Label-free feature-definition audits\n(feature arithmetic only; no labels, no model)", "labelfree"),
    ]
    sty = {
        "grey": dict(ec=GREY, lw=0.8, ls="-"),
        "primary": dict(ec=BLUE, lw=2.0, ls="-"),
        "explor": dict(ec=ORANGE, lw=1.3, ls=(0, (4, 2))),
        "posthoc": dict(ec=GREY_DARK, lw=1.1, ls=(0, (1, 1.5))),
        "confirm": dict(ec=GREEN, lw=1.5, ls="-"),
        "labelfree": dict(ec=INK, lw=0.6, ls="-"),
    }
    tag = {"posthoc": "post-hoc", "labelfree": "no labels"}
    for (pid, txt, k), yc in zip(P, ys):
        box(ax, px, yc - ph / 2, pw, ph, "", **sty[k], r=0.1)
        ax.text(px + 0.14, yc, pid, fontsize=7.2, fontweight="bold", va="center",
                color=BLUE if k == "primary" else (GREEN if k == "confirm" else INK))
        ax.text(px + 0.62, yc, txt, fontsize=5.85, va="center", linespacing=1.2)
        if k in tag:
            ax.text(px + pw - 0.1, yc + ph / 2 - 0.07, tag[k], fontsize=5.5, ha="right", va="top",
                    color=GREY_DARK, style="italic")
        if k == "confirm":
            padlock(ax, px + pw - 0.28, yc + 0.06, s=0.1)

    outs = ["Macro-F1, MCC", "Macro-F1, MCC,\nper-file ATTACK recall", "Macro-F1, MCC\n(change vs P2)",
            "Confusion matrix, Macro-F1, MCC,\nbalanced accuracy, ROC-AUC, PR-AUC",
            "Change vs E0, judged by a\npre-specified materiality rule", "Per-label ROC-AUC,\nscore quantiles",
            "Pre-specified hypotheses\nH1 to H3", "Formula agreement\nby flow length"]
    for t, yc in zip(outs, ys):
        arrow(ax, px + pw + 0.05, yc, ox - 0.08, yc, color=GREY, lw=0.6, ms=5)
        ax.text(ox, yc, t, fontsize=5.9, va="center", linespacing=1.2)

    y17, y18, y19 = ds["17"][2], ds["18"][2], ds["19"][2]
    # features only (thin black): all three datasets -> P8
    stubs = [y17 - 0.75, y18 - 0.75, y19 - 0.45]
    for yy in stubs:
        line(ax, [dx + dw, bx_feat], [yy, yy], color=INK, lw=0.5)
        ax.plot([bx_feat], [yy], "o", ms=1.8, color=INK, zorder=4)
    line(ax, [bx_feat, bx_feat], [stubs[0], ys[7]], color=INK, lw=0.5)
    arrow(ax, bx_feat, ys[7], px - 0.02, ys[7], color=INK, lw=0.5, ms=5, z=3)
    ax.text((bx_feat + px) / 2 + 0.05, ys[7] - 0.07, "features only", fontsize=5.4, ha="center", va="top")
    # fit (solid blue): CIC17 -> P1..P5
    line(ax, [dx + dw, bx_fit], [y17, y17], color=BLUE, lw=1.1, z=2)
    line(ax, [bx_fit, bx_fit], [ys[0] + 0.15, ys[4] + 0.15], color=BLUE, lw=1.1, z=2)
    for yc in ys[:5]:
        yy = yc + 0.15 if yc in (ys[3], ys[4]) else yc
        if yc in (ys[0], ys[1], ys[2]):
            line(ax, [bx_fit, bx_fit], [yc, yc], color=BLUE)
        arrow(ax, bx_fit, yy, px - 0.02, yy, color=BLUE, lw=1.1, ms=6, z=3)
    line(ax, [bx_fit, bx_fit], [ys[0], ys[4] + 0.15], color=BLUE, lw=1.1, z=2)
    ax.text(dx + dw + 0.08, y17 + 0.06, "fit", fontsize=6.2, color=BLUE, va="bottom", fontweight="bold")
    # evaluate only (dashed grey): CIC18 -> P4..P6
    line(ax, [dx + dw, bx_eval], [y18, y18], color=GREY_DARK, lw=1.0, ls=(0, (3, 2)))
    line(ax, [bx_eval, bx_eval], [ys[3] - 0.15, ys[5]], color=GREY_DARK, lw=1.0, ls=(0, (3, 2)))
    for yy in (ys[3] - 0.15, ys[4] - 0.15, ys[5]):
        arrow(ax, bx_eval, yy, px - 0.02, yy, color=GREY_DARK, lw=1.0, ls=(0, (3, 2)), ms=6, z=3)
    ax.text((bx_eval + px) / 2, ys[5] + 0.1, "evaluate\nonly", fontsize=5.6, color=GREY_DARK, va="bottom", ha="center",
            linespacing=1.0)
    # evaluate only (dashed green): CIC19 -> P7
    arrow(ax, dx + dw, ys[6], px - 0.02, ys[6], color=GREEN, lw=1.1, ls=(0, (3, 2)), ms=6, z=3)
    ax.text(bx_feat + 0.05, ys[6] + 0.06, "evaluate only", fontsize=5.3, color=GREEN, va="bottom")

    # legend
    ly = 0.72
    items = [("primary", "Primary result"), ("grey", "Within-dataset"), ("explor", "Exploratory (plan fixed)"),
             ("posthoc", "Post-hoc, descriptive"), ("confirm", "Pre-specified (this study)"),
             ("labelfree", "Label-free audit")]
    widths = [2.35, 2.35, 3.05, 2.8, 3.35, 2.4]
    x = dx
    for (k, lab), wdt in zip(items, widths):
        box(ax, x, ly - 0.15, 0.55, 0.3, "", **sty[k], r=0.06)
        if k == "confirm":
            padlock(ax, x + 0.275, ly, s=0.065)
        ax.text(x + 0.65, ly, lab, fontsize=5.95, va="center")
        x += wdt
    ax.text(dx, ly + 0.40, "Border style = evidential status of each analysis:", fontsize=6.0, color=GREY_DARK,
            va="center")
    ax.text(dx, 0.22, "Note: P1–P3 and P4–P7 differ in model configuration (200 vs 120 trees) and training sample "
            "(full CIC-IDS2017 partitions vs balanced 400,000-row sample).", fontsize=5.5, color=GREY_DARK, va="center")
    save(fig, out, "Fig_M1_study_design_v2", produced, pad_in=0.10)


# =============================================================================================== M2
def fig_m2(out: Path, produced: list) -> None:
    W, H = 17.5, 8.9  # increased from 8.2 cm to provide generous headroom above top side branch
    fig, ax = canvas(W, H)
    n, x0, bw, g = 9, 1.6, 1.6, 0.11
    xs = [x0 + i * (bw + g) for i in range(n)]
    bh = 1.32
    yt, yb = 5.5, 1.95     # lower edge of top / bottom lane boxes

    ax.add_patch(Rectangle((0.12, yt - 0.5), W - 0.24, bh + 0.72, fc="#f3f8fc", ec="none", zorder=0))
    ax.add_patch(Rectangle((0.12, yb - 0.5), W - 0.24, bh + 0.72, fc="#f5f5f5", ec="none", zorder=0))
    ax.text(0.25, yt + bh / 2, "Training\n\nCIC-IDS2017", fontsize=6.3, fontweight="bold", va="center",
            linespacing=1.1, color=BLUE)
    ax.text(0.25, yb + bh / 2, "Evaluation\n\nCSE-CIC-\nIDS2018;\nCIC-\nDDoS2019", fontsize=6.0, fontweight="bold",
            va="center", linespacing=1.1)

    shared = ["Read CSV\nin chunks of\n100,000 rows",
              "Clean headers;\nskip repeated\nheader rows\nand blank\nlabels",
              "Binary label:\nBENIGN = 0,\nall other\nlabels = 1",
              "Exclude IDs:\nFlow ID, IPs,\nSrc Port,\nTimestamp,\nrow index"]
    conv = "Convert to\nnumbers; ±inf,\nnon-numeric\n→ missing"
    top = shared + ["Keep 77\nnumeric\nfeatures (drop\nFwd Header\nLength.1)", conv,
                    "Class-wise\nreservoir\nsample, 200k\nper class\n(seed 42)",
                    "Fit median\nimputer",
                    "Fit Random\nForest\n(120 trees)"]
    bot = shared + ["Map columns\nto the 77\nCIC-IDS2017\nnames (CIC18:\n50 renamed)", conv,
                    "No sampling:\nevery valid\nrow scored",
                    "Apply the\nCIC-IDS2017\nmedians\n(transform\nonly)",
                    "Predict\nP(ATTACK);\nATTACK if\n> 0.5\n(predict only)"]
    fitted, differs, same = {6, 7, 8}, {4, 6, 7, 8}, (0, 1, 2, 3, 5)
    for i, (t, bt) in enumerate(zip(top, bot)):
        f = i in fitted
        box(ax, xs[i], yt, bw, bh, t, ec=BLUE if f else GREY_DARK, fc=SKY_FILL if f else "white",
            lw=1.2 if f else 0.7, fs=5.8, r=0.1)
        box(ax, xs[i], yb, bw, bh, bt, ec=GREY_DARK, fc="white", lw=0.8,
            ls=(0, (3, 1.5)) if i in differs else "-", fs=5.8, r=0.1)
        for yy in (yt, yb):
            ax.text(xs[i] + 0.02, yy + bh, str(i + 1), fontsize=5, color="white", ha="center", va="center",
                    fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="circle,pad=0.18", fc=GREY_DARK, ec="none"))
        if i < n - 1:
            for yy in (yt, yb):
                arrow(ax, xs[i] + bw + 0.005, yy + bh / 2, xs[i + 1] - 0.005, yy + bh / 2, color=GREY_DARK,
                      lw=0.6, ms=4.5, z=4)
    ymid = (yb + bh + yt - 0.5) / 2 + 0.12
    for i in same:
        cx = xs[i] + bw / 2
        line(ax, [cx, cx], [yb + bh + 0.06, yt - 0.48], color=GREY, lw=0.5, ls=(0, (1, 1.5)))
        ax.text(cx, ymid, "=", fontsize=7, ha="center", va="center", color=GREY_DARK,
                bbox=dict(fc="white", ec="none", pad=0.5))
    for i, lab in ((7, "CIC-IDS2017\nmedians"), (8, "frozen\nmodel")):
        cx = xs[i] + bw / 2
        arrow(ax, cx, yt - 0.03, cx, yb + bh + 0.03, color=BLUE, lw=1.1, ls=(0, (3, 2)), ms=6, z=3)
        ax.text(cx + 0.08, ymid, lab, fontsize=5.6, color=BLUE, va="center", ha="left",
                linespacing=1.05, bbox=dict(fc="white", ec="none", pad=0.3), zorder=4)
    ax.text(xs[6] + bw / 2, ymid, "not used", fontsize=5.4, color=GREY_DARK, ha="center", va="center",
            style="italic")
    # badge over fitted steps
    bx0, bx1 = xs[6], xs[8] + bw
    yb_top = yt + bh + 0.18
    line(ax, [bx0, bx0, bx1, bx1], [yb_top - 0.07, yb_top, yb_top, yb_top - 0.07], color=BLUE, lw=0.9)
    box(ax, (bx0 + bx1) / 2 - 1.55, yb_top + 0.06, 3.1, 0.36, "fitted on CIC-IDS2017 only", ec=BLUE, fc=BLUE,
        fs=6.2, color="white", weight="bold", r=0.08, z=4)
    # side branch: E1 to E4 rules (now comfortably below H = 8.9 cm)
    sx, sy, sw = xs[2] + 0.2, yt + bh + 0.42, 5.45
    box(ax, sx, sy, sw, 0.68, "Ablation (P5): E1 to E4 feature rules (constant or\nexactly duplicated "
        "columns) derived from this sample only", ec=ORANGE, fc=ORANGE_FILL, lw=0.9, ls=(0, (3, 1.5)), fs=5.55,
        r=0.08, z=4)
    ax.annotate("", xy=(sx + sw + 0.02, sy + 0.34), xytext=(xs[6] + 0.3, yt + bh + 0.02), zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.9, mutation_scale=5,
                                connectionstyle="arc3,rad=0.3", shrinkA=0, shrinkB=0))
    # count strips
    kw = dict(fontsize=5.9, va="center", bbox=dict(fc="#f3f8fc", ec="none", pad=0.2))
    ax.text(x0, yt - 0.27, "CIC-IDS2017: 8 files, 2,830,743 labelled flows (2,273,097 BENIGN, 557,646 ATTACK) "
            "→ balanced training sample of 400,000 flows", **kw)
    kw["bbox"] = dict(fc="#f5f5f5", ec="none", pad=0.2)
    ax.text(x0, yb - 0.27, "CSE-CIC-IDS2018: 16,232,943 valid rows; 59 header or blank-label rows skipped", **kw)
    ax.text(x0 + 8.55, yb - 0.27, "CIC-DDoS2019, day 03-11: 20,364,525 valid rows; 0 skipped", **kw)
    # legend
    ly = 0.82
    box(ax, x0, ly - 0.14, 0.55, 0.28, "", ec=BLUE, fc=SKY_FILL, lw=1.2, r=0.05)
    ax.text(x0 + 0.65, ly, "learns parameters", fontsize=6, va="center")
    box(ax, x0 + 3.0, ly - 0.14, 0.55, 0.28, "", ec=GREY_DARK, fc="white", lw=0.8, ls=(0, (3, 1.5)), r=0.05)
    ax.text(x0 + 3.65, ly, "differs from the training lane", fontsize=6, va="center")
    arrow(ax, x0 + 7.15, ly, x0 + 7.8, ly, color=BLUE, lw=1.1, ls=(0, (3, 2)), ms=6)
    ax.text(x0 + 7.9, ly, "fitted parameters passed on unchanged", fontsize=6, va="center")
    ax.text(x0 + 12.1, ly, "= identical step and code", fontsize=6, va="center")
    ax.text(x0, 0.3, "Shown: transfer model (P4 to P7). Within-dataset protocols P1 to P3 use steps 1 to 6 and a "
            "median imputer on full CIC-IDS2017 partitions (RF, 200 trees; no reservoir sample).",
            fontsize=5.6, va="center", color=GREY_DARK)
    save(fig, out, "Fig_M2_preprocessing_pipeline_v2", produced, pad_in=0.12)


# =============================================================================================== M3
def fig_m3(out: Path, produced: list, root: Path | None = None) -> None:
    W, H = 17.5, 7.4
    fig, ax = canvas(W, H)
    ev = [  # (day, time, text, kind, row)
        ("21", "17:31", "Primary P4 model\nsaved", "run", 1),
        ("21", "17:49", "P4 external test:\nCSE-CIC-IDS2018\nlabels and results seen", "seen", 2),
        ("21", "19:11–21:34", "Feature-shift\ndiagnostics,\nmapping validation", "run", 1),
        ("22", "16:51", "Results snapshot,\nSHA256 manifest\n(44 files)", "frozen", 0),
        ("22", "17:01, 17:13", "Semantic audits\nv1, v2\n(features only)", "free", 2),
        ("22", "17:25:59", "Ablation plan frozen\nSHA256 ACACF79C…", "frozen", 0),
        ("22", "23:38", "CSE-CIC-IDS2018\ncache built,\n70 checks passed", "run", 1),
        ("23", "17:26–17:58", "15 ablation runs\n(E0 seed 42 first:\nidentical to P4)", "run", 2),
        ("23", "18:21", "Post-hoc score\nanalysis", "run", 1),
        ("25", "18:07", "CIC-DDoS2019\nlabel-only audit\n(no scores)", "free", 2),
        ("25", "18:26:04", "CIC-DDoS2019 plan\nfrozen\nSHA256 FD0A308F…", "frozen", 0),
        ("25", "18:39", "CIC-DDoS2019\nevaluation,\nrun once", "confirm", 1),
        ("25", "18:55", "Label-free formula\ncheck, three\ndatasets", "free", 2),
    ]
    t26 = "time n/a"
    if root is not None:
        jp = Path(root) / "results" / "training_composition_v1" / "reconstruction_check.json"
        if jp.is_file():
            t26 = json.loads(jp.read_text(encoding="utf-8")).get("created", "")[11:16] or "time n/a"
    ev.append(("26", t26, "Training-sample\ncomposition\nreconstructed\n(CIC-IDS2017 only)", "free", 1))
    xl, xr = 0.9, W - 0.85
    days = ["21", "22", "23", "24", "25", "26"]
    slot, dgap = 1.17, 0.5
    xs, cur, prev = [], xl + 0.35, None
    day_span = {}
    for d, *_ in ev:
        if prev is not None and d != prev:
            cur += dgap
            if prev == "23" and d == "25":
                day_span["24"] = (cur, cur + 0.7)
                cur += 0.7 + dgap
        xs.append(cur)
        day_span.setdefault(d, [cur, cur])
        day_span[d][1] = cur
        cur += slot
        prev = d
    scale = (xr - 0.35 - xl) / (xs[-1] - xl)
    xs = [xl + (x - xl) * scale for x in xs]
    day_span = {k: (xl + (v[0] - xl) * scale, xl + (v[1] - xl) * scale) for k, v in day_span.items()}

    ya = 3.55
    xs_seen = xs[1] - 0.25
    ax.add_patch(Rectangle((xs_seen, 0.55), xr + 0.3 - xs_seen, 6.3, fc=ORANGE_FILL, ec="none", zorder=0))
    ax.text(xr + 0.25, 6.62, "CSE-CIC-IDS2018 results known from here: ablation (P5) and score analysis (P6) are "
            "exploratory or post-hoc", fontsize=6, ha="right", va="center", color="#9a5b00")
    line(ax, [xs_seen, xs_seen], [0.55, 6.8], color=ORANGE, lw=0.8, ls=(0, (3, 2)))
    line(ax, [xl, xr], [ya, ya], color=INK, lw=1.0)
    order = [d for d in days if d in day_span]
    for j, d in enumerate(order):
        a, b = day_span[d]
        cx = (a + b) / 2
        if j > 0:
            pa, pb = day_span[order[j - 1]]
            xsep = (pb + a) / 2
            line(ax, [xsep, xsep], [0.6, 6.3], color=GREY, lw=0.6, ls=(0, (1, 2)), z=1)
        if d == "24":
            ax.text(cx, ya, "//", fontsize=8, ha="center", va="center", color=INK,
                    bbox=dict(fc=ORANGE_FILL, ec="none", pad=0.2), zorder=3)
            ax.text(cx, 6.05, "24 Oct\n(no runs)", fontsize=5.8, ha="center", va="center", color=GREY_DARK,
                    linespacing=1.05)
            continue
        ax.text(cx, 6.05, f"{d} Oct 2026", fontsize=6.6, ha="center", va="center", fontweight="bold")
    ax.text(xl - 0.1, ya, "time\n(UTC+8)", fontsize=5.6, ha="right", va="center", color=GREY_DARK, linespacing=1.05)

    colors = {"run": BLUE, "seen": VERM, "free": BLUE, "frozen": GREEN, "confirm": GREEN}
    for x, (d, t, txt, kind, row) in zip(xs, ev):
        c = colors[kind]
        if kind == "frozen":
            ax.plot([x], [ya], "D", ms=6.2, color=GREEN, mec="white", mew=0.7, zorder=5)
            ytxt = ya + 0.75
            line(ax, [x, x], [ya + 0.12, ytxt - 0.05], color=GREEN, lw=0.7)
            ax.text(x, ytxt, f"{t}\n{txt}", fontsize=5.7, ha="center", va="bottom", color=INK, linespacing=1.1,
                    bbox=dict(fc="white", ec=GREEN, lw=0.6, boxstyle="round,pad=0.25"), zorder=4)
        else:
            fc = "white" if kind == "free" else c
            ax.plot([x], [ya], "o", ms=5.4, mfc=fc, mec=c, mew=1.1, zorder=5)
            ytxt = ya - (0.95 if row == 1 else 2.0)
            line(ax, [x, x], [ya - 0.1, ytxt + 0.05], color=GREY, lw=0.5)
            ax.text(x, ytxt, f"{t}\n{txt}", fontsize=5.6, ha="center", va="top", linespacing=1.1,
                    color=INK, zorder=4, bbox=dict(fc="white", ec="none", pad=0.25))
            if kind == "confirm":
                ax.plot([x], [ya], "o", ms=7.5, mfc=GREEN, mec=GREEN, zorder=5)
                padlock(ax, x + 0.32, ya + 0.3, s=0.09)
    ly = 0.25
    items = [("D", GREEN, GREEN, "decision frozen (hash recorded)"), ("o", BLUE, BLUE, "run using labels"),
             ("o", "white", BLUE, "label-free audit or label-count audit"), ("o", VERM, VERM, "first external result"),
             ("o", GREEN, GREEN, "pre-specified run (after its plan)")]
    x = xl
    for mk, fc, ec, lab in items:
        ax.plot([x], [ly], mk, ms=5, mfc=fc, mec=ec, mew=1.0)
        ax.text(x + 0.2, ly, lab, fontsize=5.9, va="center")
        x += 0.45 + 0.098 * len(lab)
    save(fig, out, "Fig_M3_analysis_timeline_v2", produced, pad_in=0.10)


# =============================================================================================== main
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest().upper()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\RF_CrossDataset_Research")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else Path(a.root) / "results" / "figures_rev1"
    out.mkdir(parents=True, exist_ok=True)
    style()
    produced: list[Path] = []
    fig_m1(out, produced)
    fig_m2(out, produced)
    fig_m3(out, produced, Path(a.root))
    manifest = {"script": Path(__file__).name, "script_sha256": sha256(Path(__file__)),
                "created": datetime.now().isoformat(timespec="seconds"), "matplotlib": matplotlib.__version__,
                "outputs": {p.name: sha256(p) for p in produced},
                "note": "Round 1 revision schematics; no data read. Original make_methods_figures_v2.py unchanged."}
    (out / "methods_figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(produced)} methods figure files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
