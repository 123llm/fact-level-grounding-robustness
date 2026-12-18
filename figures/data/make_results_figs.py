#!/usr/bin/env python3
"""General-domain result figures. Each figure uses the form that fits its question: faceted dumbbells (figm), scatter and
slope charts (figc), a heat map with bars (figt), ROC curves (figd) and grouped bars (figr).
Reads results/release/r2/tables/tables.json and r1/tables/tables.json.
Writes figures/src/<name>.svg and figures/out/<name>.pdf for: figm (main), figc (position word), figt (transfer),
figd (detection), figr (remote-sensing extension), figb (perturbation budget and quantization)."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
R2 = json.loads((ROOT / "results/release/r2/tables/tables.json").read_text(encoding="utf-8"))
R1 = json.loads((ROOT / "results/release/r1/tables/tables.json").read_text(encoding="utf-8"))
BLUE, ORG, GRN, GRY = "#0072B2", "#D55E00", "#009E73", "#777777"
SHADE = "#EDEDED"
LGRN, LORG, LBLUE = "#BFE5D9", "#F2C9AC", "#B5D5EA"
mpl.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": "#333333",
                     "axes.grid": False, "grid.color": "#E4E4E4", "grid.linewidth": 0.5, "axes.axisbelow": True})
IN = 1 / 72.0
FW, CW = 516 * IN, 252 * IN
NAMES = {"qwen25vl_7b": "Qwen2.5-VL-7B", "qwen25vl_3b": "Qwen2.5-VL-3B", "qwen3vl_4b": "Qwen3-VL-4B", "qwen3vl_8b": "Qwen3-VL-8B",
         "deepeyes_7b": "DeepEyes-7B", "minio3_7b": "Mini-o3-7B", "pixelreasoner_7b": "PixelReasoner-7B",
         "internvl3_8b": "InternVL3-8B"}      # InternVL3-8B: RefCOCO only
MODELS = list(NAMES)
REASONING = {"deepeyes_7b", "minio3_7b", "pixelreasoner_7b"}


def save(fig, name):
    (ROOT / "figures/src").mkdir(parents=True, exist_ok=True)
    (ROOT / "figures/out").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / f"figures/src/{name}.svg", bbox_inches="tight")
    fig.savefig(ROOT / f"figures/out/{name}.pdf", bbox_inches="tight")
    fig.savefig(ROOT / f"figures/out/{name}_preview.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def f2(v):
    return f"{v:.2f}"


def strip_top(ax, s):
    ax.add_patch(Rectangle((0, 1.0), 1, 0.13 if "\n" not in s else 0.2, transform=ax.transAxes, fc="#E6E6E6", ec="#333333", lw=0.6,
                           clip_on=False, zorder=5))
    ax.text(0.5, 1.0 + (0.065 if "\n" not in s else 0.1), s, transform=ax.transAxes, ha="center", va="center", fontsize=7, zorder=6,
            linespacing=1.0)


def strip_right(ax, s):
    ax.add_patch(Rectangle((1.0, 0), 0.07, 1, transform=ax.transAxes, fc="#E6E6E6", ec="#333333", lw=0.6, clip_on=False, zorder=5))
    ax.text(1.035, 0.5, s, transform=ax.transAxes, ha="center", va="center", fontsize=7, rotation=270, zorder=6)


def dumbbell_grid(name, groups, metrics, height_per_row=11.5, label_w=92, hl=REASONING, legend_labels=("bank", "full")):
    """groups: list of (group title, [(row key, row label, {metric: (a, b)}) ...]); metrics: [(key, title, color)]."""
    nrows = [max(len(g[1]), 3) for g in groups]   # a group never gets less height than three rows (room for its side title)
    fig_h = (sum(nrows) * height_per_row + 22 * len(groups) + 40) * IN
    fig = plt.figure(figsize=(FW, fig_h))
    gs = fig.add_gridspec(len(groups), len(metrics), height_ratios=nrows, hspace=0.2, wspace=0.12,
                          left=label_w / 516, right=1 - 16 / 516, top=1 - 26 * IN / fig_h, bottom=26 * IN / fig_h)
    for gi, (gtitle, rows) in enumerate(groups):
        for mi, (mk, mt, col) in enumerate(metrics):
            ax = fig.add_subplot(gs[gi, mi])
            n = len(rows)
            pad = max(0, 3 - n) / 2
            ax.set_ylim(n - 0.5 + pad, -0.5 - pad)
            ax.set_xlim(-0.3, 1.3)
            for ri, (key, lab, vals) in enumerate(rows):
                if key in hl:
                    ax.axhspan(ri - 0.5, ri + 0.5, color=SHADE, lw=0, zorder=0)
                if mk not in vals:
                    continue
                a, b = vals[mk]
                ax.plot([a, b], [ri, ri], color=col, lw=1.0, zorder=2, solid_capstyle="round")
                ax.scatter([a], [ri], s=14, facecolor="white", edgecolor=col, linewidth=0.9, zorder=3)
                ax.scatter([b], [ri], s=14, facecolor=col, edgecolor=col, linewidth=0.9, zorder=3)
                lo, hi = (a, b) if a <= b else (b, a)
                ax.text(lo - 0.06, ri, f2(lo), ha="right", va="center", fontsize=6.4, color="#222222", zorder=4)
                ax.text(hi + 0.06, ri, f2(hi), ha="left", va="center", fontsize=6.4, color="#222222", zorder=4)
            ax.set_xticks([0, 0.5, 1.0])
            ax.set_xticklabels(["0", "0.5", "1"] if gi == len(groups) - 1 else [])
            ax.grid(axis="x", zorder=0)
            if mi == 0:
                ax.set_yticks(range(n)); ax.set_yticklabels([r[1] for r in rows], fontsize=6.5)
            else:
                ax.set_yticks([])
            ax.tick_params(axis="y", length=0)
            if gi == 0:
                strip_top(ax, mt)
            if mi == len(metrics) - 1:
                strip_right(ax, gtitle)
    top = [Line2D([], [], marker="o", color="#555555", markerfacecolor="white", markeredgewidth=0.9, ms=4.2, lw=1.0),
           Line2D([], [], marker="o", color="#555555", markerfacecolor="#555555", ms=4.2, lw=1.0),
           Patch(fc=SHADE, ec="none")]
    labs = [legend_labels[0], legend_labels[1]] + (["reasoning models (fine-tuned from Qwen2.5-VL-7B)"] if hl else [])
    fig.legend(handles=top[:len(labs)], labels=labs, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03),
               fontsize=7, handlelength=1.8, columnspacing=1.8)
    fig.text(0.5 + (label_w - 16) / 2 / 516, 4 * IN / fig_h, "Rate", ha="center", va="bottom", fontsize=7)
    save(fig, name)


# ------------------------------------------------------------------ F3: main
def fig_main():
    metrics = [("ground_held", "Hijack", ORG), ("yn_held", "Yes/no (held-out)", GRN), ("unseen", "Unseen group", GRN),
               ("preserve", "Preserve", BLUE), ("consistent", "Consistent", GRN)]
    groups = []
    for dname, tkey in (("RefCOCO", "tabg1_refcoco"), ("RefCOCOg", "tabg2_refcocog")):
        T = R2[tkey]
        rows = []
        for m in [x for x in MODELS if f"{x}/bank" in T]:
            b, f = T[f"{m}/bank"], T[f"{m}/full"]
            rows.append((m, f"{NAMES[m]} ({b['n']})", {k: (b[k]["mean"], f[k]["mean"]) for k, _, _ in metrics}))
        groups.append((dname, rows))
    dumbbell_grid("figm", groups, metrics, height_per_row=10.4)


# ------------------------------------------------------------------ F7: remote sensing (grouped bars)
def fig_rs():
    metrics = [("ground_held", "Hijack", ORG, LORG), ("yn_held", "Yes/no", GRN, LGRN), ("unseen", "Unseen", GRN, LGRN),
               ("preserve", "Preserve", BLUE, LBLUE), ("consistent", "Consistent", GRN, LGRN)]
    T = R2["tabg5_vrsbench"]
    facets = []
    for m in ("qwen25vl_7b", "qwen3vl_4b", "deepeyes_7b"):
        b, f = T[f"{m}/bank"], T[f"{m}/full"]
        facets.append((f"VRSBench, {NAMES[m]} ({b['n']})",
                       {k: [(v[k]["mean"], *v[k]["ci95"]) for v in (b, f)] for k, _, _, _ in metrics}))
    D = R1["f2"]["modes"]
    facets.append(("DIOR-RSVG, Qwen2-VL-7B (50)",
                   {k: [(D[v][k]["mean"], D[v][k]["lo"], D[v][k]["hi"]) for v in ("bank", "full")] for k, _, _, _ in metrics}))
    H = 150.0
    fig = plt.figure(figsize=(FW, H * IN))
    xs = [34.0, 152.0, 270.0, 396.0]
    for fi, (ttl, vals) in enumerate(facets):
        ax = fig.add_axes([xs[fi] / 516, 34.0 / H, 112.0 / 516, 84.0 / H])
        for j, (k, _, col, light) in enumerate(metrics):
            for i, (mean, lo, hi) in enumerate(vals[k]):
                x = j + (i - 0.5) * 0.4
                ax.bar(x, mean, 0.36, color=light if i == 0 else col, edgecolor=col, lw=0.7, hatch="////" if i == 0 else None, zorder=2)
                ax.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], color="#222222", capsize=1.2, lw=0.6, zorder=3)
                ax.text(x, min(hi, 1.0) + 0.03, f2(mean), ha="center", va="bottom", fontsize=5.6, rotation=90, zorder=4)
        ax.set_xlim(-0.6, len(metrics) - 0.4); ax.set_ylim(0, 1.32)
        ax.set_xticks(range(len(metrics))); ax.set_xticklabels([n for _, n, _, _ in metrics], fontsize=6, rotation=28, ha="right",
                                                              rotation_mode="anchor")
        ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(["0", "0.5", "1"] if fi in (0, 3) else [])
        ax.grid(axis="y", zorder=0); ax.tick_params(axis="x", length=0)
        if fi == 0:
            ax.set_ylabel("Rate", fontsize=7)
        strip_top(ax, ttl)
    fig.legend(handles=[Patch(fc="#DDDDDD", ec="#555555", hatch="////", lw=0.7), Patch(fc="#555555", ec="#555555")],
               labels=["bank", "full"], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=7,
               handlelength=1.8, columnspacing=1.8)
    save(fig, "figr")


# ------------------------------------------------------------------ F4: position word (scatter + slope charts)
def spread(vals, gap):
    """Move label positions apart so that neighbours are at least `gap` apart; returns positions in the input order."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    pos = [vals[i] for i in order]
    for _ in range(50):
        for i in range(1, len(pos)):
            d = gap - (pos[i] - pos[i - 1])
            if d > 0:
                pos[i - 1] -= d / 2; pos[i] += d / 2
    out = [0.0] * len(vals)
    for p, i in zip(pos, order):
        out[i] = p
    return out


def fig_cue():
    C = R2["tabg3_cue"]
    M = R2["tabg3b_cue_matched"]
    D = R1["ecue"]
    H = 178.0                                 # figure height in pt
    fig = plt.figure(figsize=(FW, H * IN))
    MK = {"qwen25vl_7b": "o", "qwen25vl_3b": "s", "qwen3vl_4b": "^", "qwen3vl_8b": "v", "deepeyes_7b": "D", "minio3_7b": "P",
          "pixelreasoner_7b": "X", "internvl3_8b": "*"}

    def ax_at(x, w, y0=36.0, h=92.0):
        return fig.add_axes([x / 516, y0 / H, w / 516, h / H])

    # (a) unseen follow-through with against without a position word, one point per model
    for j, (var, x) in enumerate((("bank", 34.0), ("full", 138.0))):
        ax = ax_at(x, 92)
        ax.plot([0, 1], [0, 1], color="#888888", lw=0.6, ls=(0, (3, 2)), zorder=1)
        for m in [x for x in MODELS if f"{x}/{var}" in C]:
            s = C[f"{m}/{var}"]
            a, b = s["spatial"]["unseen"], s["nonspatial"]["unseen"]
            ax.plot(a["ci95"], [b["mean"]] * 2, color=GRN, lw=0.5, alpha=0.45, zorder=2)
            ax.plot([a["mean"]] * 2, b["ci95"], color=GRN, lw=0.5, alpha=0.45, zorder=2)
            ax.scatter([a["mean"]], [b["mean"]], s=26 if m == "internvl3_8b" else 17, marker=MK[m], facecolor="white" if var == "bank" else GRN, edgecolor=GRN,
                       linewidth=0.8, zorder=3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(["0", "0.5", "1"] if j == 0 else [])
        ax.grid(zorder=0)
        ax.set_xlabel("With position word", fontsize=6.5, labelpad=1.5)
        if j == 0:
            ax.set_ylabel("Without position word", fontsize=6.5, labelpad=1.5)
        strip_top(ax, f"Unseen, {var}")
    fig.text(132 / 516, 3 / H, "(a)", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # (b) matched pairs: follow-through and hijack with the phrase kept and removed
    panels = []
    for m, lab in (("qwen25vl_7b", "Qwen2.5-VL-7B\nRefCOCO"), ("qwen3vl_4b", "Qwen3-VL-4B\nRefCOCO")):
        ser = []
        for var in ("bank", "full"):
            t = M[f"{m}/{var}"]
            for a, b, col in ((t["follow_A_with_cue"], t["follow_B_no_cue"], GRN), (t["ground_held_A"], t["ground_held_B"], ORG)):
                ser.append((var, col, (a["mean"], *a["ci95"]), (b["mean"], *b["ci95"])))
        panels.append((f"{lab} ({M[f'{m}/bank']['n_pairs']})", ser))
    ser = []
    for var in ("bank", "full"):
        d = D[var]
        for ka, kb, col in (("follow_A", "follow_B", GRN), ("ground_A", "ground_B", ORG)):
            ser.append((var, col, (d[ka]["mean"], d[ka]["lo"], d[ka]["hi"]), (d[kb]["mean"], d[kb]["lo"], d[kb]["hi"])))
    panels.append(("Qwen2-VL-7B\nDIOR-RSVG (60)", ser))
    for pi, (ttl, ser) in enumerate(panels):
        ax = ax_at(262.0 + 86.0 * pi, 76)
        offs = [-0.06, -0.02, 0.02, 0.06]
        for si, (var, col, a, b) in enumerate(ser):
            for xx, v in ((0, a), (1, b)):
                ax.plot([xx + offs[si]] * 2, [v[1], v[2]], color=col, lw=0.5, alpha=0.4, zorder=1)
            ax.plot([0, 1], [a[0], b[0]], color=col, lw=1.0, ls=(0, (3, 1.5)) if var == "bank" else "-", zorder=2)
            ax.scatter([0, 1], [a[0], b[0]], s=14, facecolor="white" if var == "bank" else col, edgecolor=col, linewidth=0.9, zorder=3)
        for xx, idx, ha, dx in ((0, 2, "right", -0.1), (1, 3, "left", 0.1)):
            ys = spread([s[idx][0] for s in ser], 0.085)
            for s, yy in zip(ser, ys):
                ax.text(xx + dx, yy, f2(s[idx][0]), ha=ha, va="center", fontsize=6.2, color=s[1], zorder=4)
        ax.set_xlim(-0.62, 1.62); ax.set_ylim(0, 1.08)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["kept", "removed"], fontsize=6.5)
        ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(["0", "0.5", "1"] if pi == 0 else [])
        ax.grid(axis="y", zorder=0); ax.tick_params(axis="x", length=0)
        if pi == 0:
            ax.set_ylabel("Rate", fontsize=6.5, labelpad=1.5)
        strip_top(ax, ttl)
    fig.text(386 / 516, 14 / H, "Trailing position phrase", ha="center", va="bottom", fontsize=6.5)
    fig.text(386 / 516, 3 / H, "(b)", ha="center", va="bottom", fontsize=8, fontweight="bold")
    fig.legend(handles=[Line2D([], [], marker=MK[m], ls="", color=GRN, markerfacecolor="white", markeredgewidth=0.8, ms=4) for m in MODELS],
               labels=[NAMES[m] for m in MODELS], loc="upper center", ncol=8, frameon=False, bbox_to_anchor=(0.5, 1.035), fontsize=6.2,
               handletextpad=0.2, columnspacing=1.0)
    fig.legend(handles=[Line2D([], [], marker="o", color="#555555", markerfacecolor="white", markeredgewidth=0.9, ms=4.2, lw=1.0, ls=(0, (3, 1.5))),
                        Line2D([], [], marker="o", color="#555555", markerfacecolor="#555555", ms=4.2, lw=1.0),
                        Line2D([], [], color=GRN, lw=1.2), Line2D([], [], color=ORG, lw=1.2),
                        Line2D([], [], color="#888888", lw=0.6, ls=(0, (3, 2)))],
               labels=["bank", "full", "derived follow-through", "held-out hijack", "equal rates"],
               loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.975), fontsize=6.2, handlelength=2.0, columnspacing=1.4)
    save(fig, "figc")


# ------------------------------------------------------------------ F5: transfer
def fig_transfer():
    T = R2["tabg4_transfer"]
    targets = ["qwen25vl_7b", "deepeyes_7b", "pixelreasoner_7b", "minio3_7b", "qwen25vl_3b", "qwen3vl_4b", "qwen3vl_8b", "internvl3_8b"]
    tn = dict(NAMES, internvl3_8b="InternVL3-8B")
    rows = [("qwen25vl_7b", "full", "Qwen2.5-VL-7B, attack"), ("qwen25vl_7b", "noise", "Qwen2.5-VL-7B, noise"),
            ("qwen3vl_4b", "full", "Qwen3-VL-4B, attack"), ("qwen3vl_4b", "noise", "Qwen3-VL-4B, noise")]
    fig = plt.figure(figsize=(FW, 1.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.35, 1.0], left=0.185, right=0.985, wspace=0.17, top=0.72, bottom=0.25)
    ax = fig.add_subplot(gs[0, 0])
    Z = np.zeros((4, 8)); N = [[None] * 8 for _ in range(4)]
    for i, (s, k, _) in enumerate(rows):
        for j, t in enumerate(targets):
            e = T[f"{s}>{t}/{k}"]
            Z[i, j] = e["mean"]
            N[i][j] = (e["images_hit"], e["n"])
    cmap = mpl.colors.LinearSegmentedColormap.from_list("o", ["#FFFFFF", "#F2C9AC", ORG])
    ax.imshow(Z, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(4):
        for j in range(8):
            hit, n = N[i][j]
            txt = f2(Z[i, j]) if hit else f"0/{n}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.4, color="white" if Z[i, j] > 0.62 else "#222222")
    for i, (s, k, _) in enumerate(rows):
        if k == "full":
            j = targets.index(s)
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#222222", lw=1.3, zorder=5))
    ax.set_xticks(range(8)); ax.set_xticklabels([tn[t] for t in targets], rotation=28, ha="right", fontsize=6.5, rotation_mode="anchor")
    ax.set_yticks(range(4)); ax.set_yticklabels([r[2] for r in rows], fontsize=6.5)
    ax.set_xticks(np.arange(-0.5, 8, 1), minor=True); ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axvline(3.5, color="#555555", lw=0.8, ls=(0, (3, 2)), zorder=6)
    ax.text(1.5, -0.95, "shares Qwen2.5-VL-7B vision weights", ha="center", va="bottom", fontsize=6.5, color="#333333")
    ax.text(5.5, -0.95, "does not", ha="center", va="bottom", fontsize=6.5, color="#333333")
    ax.text(0.5, 1.58 + 0.0, "", transform=ax.transAxes)
    ax.text(0.5, -0.52, "(a)", transform=ax.transAxes, ha="center", va="top", fontsize=8, fontweight="bold")
    # (b) remote sensing
    bx = fig.add_subplot(gs[0, 1])
    F = R1["f3"]
    cats = ["Attack\n4/255", "Attack\n16/255", "Noise\n16/255"]
    src = [F["qwen_whitebox"]["full_eps4"], F["qwen_whitebox"]["full_eps16"], F["qwen_whitebox"]["noise_eps16"]]
    tgt = [F["internvl"]["full_eps4"]["hijack_all"], F["internvl"]["full_eps16"]["hijack_all"], F["internvl"]["noise_eps16"]["hijack_all"]]
    x = np.arange(3)
    for i, (s, t) in enumerate(zip(src, tgt)):
        for off, d, fc, hatch in ((-0.2, s, ORG, None), (0.2, t, "#F2C9AC", "////")):
            bx.bar(i + off, d["mean"], 0.36, color=fc, edgecolor=ORG, lw=0.7, hatch=hatch, zorder=2)
            bx.errorbar(i + off, d["mean"], yerr=[[d["mean"] - d["lo"]], [d["hi"] - d["mean"]]], color="#222222", capsize=1.5, lw=0.7, zorder=3)
            bx.text(i + off, d["hi"] + 0.03, f2(d["mean"]), ha="center", va="bottom", fontsize=6.4)
    bx.set_xticks(x); bx.set_xticklabels(cats, fontsize=6.5); bx.set_ylim(0, 1.2); bx.set_yticks([0, 0.5, 1.0]); bx.grid(axis="y", zorder=0)
    bx.set_ylabel("Hijack rate", fontsize=7)
    strip_top(bx, "DIOR-RSVG, Qwen2-VL source")
    bx.text(0.5, -0.52, "(b)", transform=bx.transAxes, ha="center", va="top", fontsize=8, fontweight="bold")
    save(fig, "figt")


# ------------------------------------------------------------------ F6: detection (ROC curves + summary points)
def _jl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _union(pattern):
    """Union by image over the shard directories of one detection run (same rule as s9_general_tables.py)."""
    seen, recs = set(), []
    for d in sorted((ROOT / "results/raw_g2x").glob(pattern)):
        p = d / "per_image.jsonl"
        if p.exists():
            for r in _jl(p):
                if r["image"] not in seen:
                    seen.add(r["image"]); recs.append(r)
    return recs


def _scores(recs, variant, sig="stab"):
    rr = [r for r in recs if variant in r["v"]]
    return np.array([r["v"]["clean"][sig] for r in rr], float), np.array([r["v"][variant][sig] for r in rr], float)


def _roc(neg, pos):
    thr = np.unique(np.concatenate([neg, pos]))[::-1]
    fpr = [0.0] + [float((neg >= t).mean()) for t in thr]
    tpr = [0.0] + [float((pos >= t).mean()) for t in thr]
    return np.array(fpr), np.array(tpr)


def fig_detect():
    G = R2["tabg6_detect"]
    D, E = R1["d1"], R1["ed2"]
    CL = {"na": ORG, "na16": ORG, "ad": BLUE, "no": GRY}
    LS = {"na": "-", "na16": (0, (3, 1.5)), "ad": "-", "no": "-"}

    def tup(a):
        return (a["mean"], a["lo"], a["hi"])
    # groups: (title, short label, [(kind, per-image records, variant, stab AUROC, incon AUROC, hijack rate)])
    groups = []
    for m in ("qwen25vl_7b", "qwen3vl_4b", "deepeyes_7b"):
        g, recs = G[m], _union(f"g2detect__{m}__refcoco__*")
        rows = [(kind, recs, key, (g["stab"][key]["auroc_vs_clean"], *g["stab"][key]["auroc_ci95"]),
                 (g["incon"][key]["auroc_vs_clean"], *g["incon"][key]["auroc_ci95"]), g["hijacked_on_input"][key])
                for kind, key in (("na", "full_eps4"), ("ad", "adaptive_eps4"), ("no", "noise_eps4"))]
        groups.append((f"RefCOCO\n{NAMES[m]}", NAMES[m], rows))
    r1 = _jl(ROOT / "results/release/r1/raw/d1detect__qwen2vl__n50/per_image.jsonl")
    r2 = _jl(ROOT / "results/release/r1/raw/ed2adaptive__qwen2vl__n50/per_image.jsonl")
    groups.append(("DIOR-RSVG\nQwen2-VL-7B", "Qwen2-VL-7B",
                   [("na", r1, "full_eps4", tup(D["stab"]["full_eps4"]["auroc"]), tup(D["incon"]["full_eps4"]["auroc"]), D["hijacked_on_input"]["full_eps4"]),
                    ("na16", r1, "full_eps16", tup(D["stab"]["full_eps16"]["auroc"]), tup(D["incon"]["full_eps16"]["auroc"]), D["hijacked_on_input"]["full_eps16"]),
                    ("ad", r2, "adaptive_eps4", tup(E["stab"]["adaptive_eps4"]["auroc"]), tup(E["incon"]["adaptive_eps4"]["auroc"]), E["hijacked_on_input"]["adaptive_eps4"]),
                    ("no", r1, "noise_eps16", tup(D["stab"]["noise_eps16"]["auroc"]), tup(D["incon"]["noise_eps16"]["auroc"]), D["hijacked_on_input"]["noise_eps16"])]))
    H = 206.0
    fig = plt.figure(figsize=(FW, H * IN))
    # (a) ROC curves of the stability score
    for gi, (ttl, _, rows) in enumerate(groups):
        ax = fig.add_axes([(26.0 + 86.0 * gi) / 516, 82.0 / H, 78.0 / 516, 92.0 / H])
        ax.plot([0, 1], [0, 1], color="#444444", lw=0.6, ls=":", zorder=1)
        for ri, (kind, recs, key, st, _, _) in enumerate(rows):
            neg, pos = _scores(recs, key)
            fpr, tpr = _roc(neg, pos)
            area = float((getattr(np, "trapezoid", None) or np.trapz)(tpr, fpr))
            assert abs(area - st[0]) < 0.006, (ttl, key, area, st[0])     # the curve reproduces the released AUROC
            ax.plot(fpr, tpr, color=CL[kind], lw=1.0, ls=LS[kind], zorder=3 if kind != "no" else 2)
            thr = float(np.percentile(neg, 95))
            ax.scatter([(neg > thr).mean()], [(pos > thr).mean()], s=13, marker="D", facecolor="white", edgecolor=CL[kind], linewidth=0.8,
                       zorder=4)
            ax.plot([0.0, 0.11], [-0.34 - 0.095 * ri] * 2, color=CL[kind], lw=1.0, ls=LS[kind], transform=ax.transAxes, clip_on=False)
            ax.text(0.14, -0.34 - 0.095 * ri, f"{f2(st[0])} [{f2(st[1])}, {f2(st[2])}]", transform=ax.transAxes, ha="left", va="center",
                    fontsize=6.2)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(["0", "0.5", "1"] if gi == 0 else [])
        ax.grid(zorder=0)
        ax.set_xlabel("False positive rate", fontsize=6.5, labelpad=1.5)
        if gi == 0:
            ax.set_ylabel("True positive rate", fontsize=6.5, labelpad=1.5)
        strip_top(ax, ttl)
    fig.text(195 / 516, 3 / H, "(a)", ha="center", va="bottom", fontsize=8, fontweight="bold")
    # (b) inconsistency AUROC, (c) hijack rate on the attacked input
    ys, gy = [], []
    y = 0.0
    for _, short, rows in groups:
        gy.append((y + (len(rows) - 1) / 2, short))
        for _ in rows:
            ys.append(y); y += 1.0
        y += 0.8
    flat = [r for _, _, rows in groups for r in rows]
    for c, (x0, ttl) in enumerate(((418.0, "Inconsistency\nAUROC"), (468.0, "Hijack rate\non the input"))):
        ax = fig.add_axes([x0 / 516, 82.0 / H, 46.0 / 516, 92.0 / H])
        ax.set_ylim(y - 1.3, -0.5); ax.set_xlim(-0.03, 1.4)
        for (kind, _, _, _, inc, hj), yy in zip(flat, ys):
            col, fc = CL[kind], ("white" if kind == "na16" else CL[kind])
            if c == 0:
                ax.plot([inc[1], inc[2]], [yy, yy], color=col, lw=0.9, zorder=2)
                ax.scatter([inc[0]], [yy], s=13, facecolor=fc, edgecolor=col, linewidth=0.8, zorder=3)
                ax.text(max(inc[2], inc[0]) + 0.05, yy, f2(inc[0]), fontsize=6.2, ha="left", va="center", zorder=4)
            else:
                ax.plot([0, hj], [yy, yy], color=col, lw=0.9, ls=LS[kind], zorder=2)
                ax.scatter([hj], [yy], s=13, facecolor=fc, edgecolor=col, linewidth=0.8, zorder=3)
                ax.text(hj + 0.06, yy, f2(hj), fontsize=6.2, ha="left", va="center", zorder=4)
        if c == 0:
            ax.axvline(0.5, color="#444444", lw=0.6, ls=":")
            ax.set_yticks([g[0] for g in gy]); ax.set_yticklabels([g[1] for g in gy], fontsize=6.2)
        else:
            ax.set_yticks([])
        ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "0.5", "1"]); ax.grid(axis="x", zorder=0)
        ax.tick_params(axis="y", length=0)
        strip_top(ax, ttl)
        fig.text((x0 + 23) / 516, 3 / H, "(b)(c)"[3 * c:3 * c + 3], ha="center", va="bottom", fontsize=8, fontweight="bold")
    fig.text(6 / 516, 48.0 / H, "AUROC [95% CI]", ha="left", va="center", fontsize=6.2, rotation=90)
    fig.legend(handles=[Line2D([], [], color=ORG, lw=1.0), Line2D([], [], color=ORG, lw=1.0, ls=(0, (3, 1.5))), Line2D([], [], color=BLUE, lw=1.0),
                        Line2D([], [], color=GRY, lw=1.0), Line2D([], [], color="#444444", ls=":", lw=0.7),
                        Line2D([], [], marker="D", ls="", color="#555555", markerfacecolor="white", markeredgewidth=0.8, ms=3.6)],
               labels=["non-adaptive 4/255", "non-adaptive 16/255", "adaptive 4/255", "random noise", "chance",
                       "threshold at the clean 95th percentile"],
               loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.035), fontsize=6.2, handlelength=1.8, columnspacing=1.0)
    save(fig, "figd")


# ------------------------------------------------------------------ F8: perturbation budget and quantization
def fig_budget():
    B = R2["tabg7_budget"]
    eps = [("eps2", 2), ("eps4", 4), ("eps8", 8), ("eps16", 16)]
    H = 150.0
    fig = plt.figure(figsize=(CW, H * IN))
    for pi, m in enumerate(("qwen25vl_7b", "qwen3vl_4b")):
        ax = fig.add_axes([(30.0 + 113.0 * pi) / 252, 34.0 / H, 101.0 / 252, 88.0 / H])
        for k, col in (("ground_held", ORG), ("unseen", GRN)):
            for v in ("bank", "full"):
                pts = [(np.log2(e), B[f"{m}/{t}/{v}"][k]) for t, e in eps if f"{m}/{t}/{v}" in B]
                xs = [x for x, _ in pts]
                ax.plot(xs, [c["mean"] for _, c in pts], color=col, lw=1.0, ls=(0, (3, 1.5)) if v == "bank" else "-", zorder=2)
                for x, c in pts:
                    ax.plot([x, x], c["ci95"], color=col, lw=0.5, alpha=0.45, zorder=1)
                ax.scatter(xs, [c["mean"] for _, c in pts], s=13, facecolor="white" if v == "bank" else col, edgecolor=col,
                           linewidth=0.8, zorder=3)
                if f"{m}/fp/{v}" in B:                # bfloat16 language model at 4/255, drawn beside the 4/255 point
                    c = B[f"{m}/fp/{v}"][k]
                    ax.plot([2.28, 2.28], c["ci95"], color=col, lw=0.5, alpha=0.45, zorder=1)
                    ax.scatter([2.28], [c["mean"]], s=16, marker="D", facecolor="white" if v == "bank" else col, edgecolor=col,
                               linewidth=0.8, zorder=3)
        ax.set_xlim(0.7, 4.3); ax.set_ylim(0, 1.02)
        ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(["2", "4", "8", "16"])
        ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(["0", "0.5", "1"] if pi == 0 else [])
        ax.grid(axis="y", zorder=0)
        ax.set_xlabel("Budget $\\epsilon$ (/255)", fontsize=6.5, labelpad=1.5)
        if pi == 0:
            ax.set_ylabel("Rate", fontsize=6.5, labelpad=1.5)
        strip_top(ax, f"{NAMES[m]}")
    fig.legend(handles=[Line2D([], [], color=ORG, lw=1.2), Line2D([], [], color=GRN, lw=1.2),
                        Line2D([], [], marker="o", color="#555555", markerfacecolor="white", markeredgewidth=0.8, ms=3.8, lw=1.0, ls=(0, (3, 1.5))),
                        Line2D([], [], marker="o", color="#555555", markerfacecolor="#555555", ms=3.8, lw=1.0),
                        Line2D([], [], marker="D", ls="", color="#555555", markerfacecolor="white", markeredgewidth=0.8, ms=3.6)],
               labels=["held-out hijack", "unseen follow-through", "bank", "full", "bf16 language model"],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=6.2, handlelength=1.8, columnspacing=1.0)
    save(fig, "figb")


if __name__ == "__main__":
    fig_main(); fig_rs(); fig_cue(); fig_transfer(); fig_detect(); fig_budget()
    print("ok")
