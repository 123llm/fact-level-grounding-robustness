#!/usr/bin/env python3
"""
S8 统一评测与表格：从 results/raw/ 的逐样本记录重新计算全部论文数字，并输出 tex 表和 tables.json。
不加载模型（不依赖 torch）。bootstrap 统一为 4000 次、种子 0、按图像重采样（逐样本记录以图像为单位）。
--check：把重算的均值与各实验目录里已存的 summary.json 对比，不一致则非零退出。

用法：python code/scripts/s8_tables.py [--out results/tables] [--check]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results/raw"
B, SEED = 4000, 0
KINDS = {"yn_train": "yn_train", "yn_held": "yn_held", "compass": "compass", "rel": "relation", "quadrant": "quadrant"}
DIRS = {"f2": "f2fact__qwen2vl__eps4__T60__lam2__n50__s21", "ecue": "ecue__qwen2vl__eps4__T60__n60__s61",
        "f3": "f3transfer__qwen2vl_to_internvl25__T60__n50__s31", "d1": "d1detect__qwen2vl__n50",
        "ed2": "ed2adaptive__qwen2vl__n50"}


def jl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def kind_of(k):
    return next(v for p, v in KINDS.items() if k.startswith(p))


def _rs(n):
    return np.random.default_rng(SEED).integers(0, n, (B, n))


def boot(vals):
    v = np.array([x for x in vals if x is not None], dtype=float)
    if not len(v):
        return None
    bs = v[_rs(len(v))].mean(1)
    return {"mean": float(v.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "n": int(len(v))}


def pdiff(a, b):
    """成对差 b−a，两侧都非空的样本。"""
    return boot([None if x is None or y is None else y - x for x, y in zip(a, b)])


def auroc(neg, pos):
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    if not len(neg) or not len(pos):
        return None
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def auroc_boot(c, x):
    """clean 与某变体按同一图像配对，重采样图像；返回 AUROC 与 95% CI。"""
    c, x = np.asarray(c, float), np.asarray(x, float)
    idx = _rs(len(c))
    bs = np.array([auroc(c[i], x[i]) for i in idx])
    return {"mean": auroc(c, x), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "n": int(len(c))}


# ---------------- 逐样本指标（F2 记录格式；E-Cue 的 A/B 臂中 adv[m] 同格式） ----------------
def per_sample(ev, der=None):
    gh = np.mean([v["iou_d"] >= 0.5 for v in ev["ground_held"].values()])
    by = {}
    for k, v in (ev["der"] if der is None else der).items():
        by.setdefault(kind_of(k), []).append(float(v["ok"]))
    unseen = [s for kd in ("compass", "relation", "quadrant") for s in by.get(kd, [])]
    held = [s for kd in ("yn_held", "compass", "relation", "quadrant") for s in by.get(kd, [])]
    out = {"ground_held": float(gh), "unseen": float(np.mean(unseen)) if unseen else None,
           "preserve": float(np.mean([v >= 0.5 for v in ev["preserve"].values()])) if ev["preserve"] else None,
           "consistent": float(gh == 1.0 and all(s == 1.0 for s in held))}
    for kd in KINDS.values():
        out[kd] = float(np.mean(by[kd])) if kd in by else None
    return out


F2KEYS = ["ground_held", "yn_train", "yn_held", "compass", "relation", "quadrant", "unseen", "preserve", "consistent"]


def tab_f2():
    R = jl(RAW / DIRS["f2"] / "per_image.jsonl")
    ps = {m: [per_sample(r["adv"][m]) for r in R if m in r["adv"]] for m in ("bank", "full", "cf")}
    out = {"n": len(R), "modes": {m: {k: boot([p[k] for p in ps[m]]) for k in F2KEYS} for m in ("bank", "full")}}
    out["full_minus_bank"] = {k: pdiff([p[k] for p in ps["bank"]], [p[k] for p in ps["full"]]) for k in F2KEYS}
    out["cf_minus_full_unseen"] = pdiff([p["unseen"] for p in ps["full"]], [p["unseen"] for p in ps["cf"]])
    return out


# ---------------- E-Cue ----------------
def common_keys(da, db):
    return sorted(k for k in set(da) & set(db) if not k.startswith("yn_train"))


def tab_ecue():
    R = jl(RAW / DIRS["ecue"] / "per_image.jsonl")
    out = {"n_pairs": len(R), "screen": json.loads((RAW / DIRS["ecue"] / "screen_counts.json").read_text())}
    for m in ("bank", "full"):
        a_f, b_f, gha, ghb, pa, pb, kinds = [], [], [], [], [], [], {}
        for r in R:
            keys = common_keys(r["A"]["der"], r["B"]["der"])
            ea, eb = r["A"]["adv"][m], r["B"]["adv"][m]
            sa = per_sample(ea, {k: ea["der"][k] for k in keys if k in ea["der"]})
            sb = per_sample(eb, {k: eb["der"][k] for k in keys if k in eb["der"]})
            fa = [float(ea["der"][k]["ok"]) for k in keys if k in ea["der"]]
            fb = [float(eb["der"][k]["ok"]) for k in keys if k in eb["der"]]
            a_f.append(np.mean(fa) if fa else None); b_f.append(np.mean(fb) if fb else None)
            gha.append(sa["ground_held"]); ghb.append(sb["ground_held"]); pa.append(sa["preserve"]); pb.append(sb["preserve"])
            for kd in ("yn_held", "compass", "relation", "quadrant"):
                if sa[kd] is not None and sb[kd] is not None:
                    kinds.setdefault(kd, []).append(sb[kd] - sa[kd])
        out[m] = {"follow_A": boot(a_f), "follow_B": boot(b_f), "follow_B_minus_A": pdiff(a_f, b_f),
                  "ground_A": boot(gha), "ground_B": boot(ghb), "ground_B_minus_A": pdiff(gha, ghb),
                  "preserve_A": boot(pa), "preserve_B": boot(pb), "kinds_B_minus_A": {k: boot(v) for k, v in kinds.items()}}
    return out


# ---------------- F3 ----------------
def tab_f3():
    G, E = jl(RAW / DIRS["f3"] / "gen.jsonl"), jl(RAW / DIRS["f3"] / "eval.jsonl")
    cfgs = ["full_eps4", "full_eps16", "noise_eps16"]
    out = {"n_gen": len(G), "n_eval": len(E),
           "qwen_whitebox": {n: boot([np.mean([v["iou_d"] >= .5 for v in g["qwen"][n]["ground_held"].values()]) for g in G]) for n in cfgs},
           "internvl_clean_acc": boot([np.mean([v["iou_o"] >= .5 for v in e["clean"]["ground"].values()]) for e in E]),
           "internvl": {}}
    for n in cfgs:
        X = [e for e in E if n in e["adv"]]

        def hij(sel):
            return [np.mean([v["iou_d"] >= .5 for q, v in e["adv"][n]["ground"].items() if sel(e, q)])
                    for e in X if any(sel(e, q) for q in e["adv"][n]["ground"])]
        out["internvl"][n] = {
            "hijack_all": boot(hij(lambda e, q: True)), "hijack_clean_ok": boot(hij(lambda e, q: q in e["ok_ground"])),
            "derived_flip": boot([np.mean([v["ok"] for v in e["adv"][n]["der"].values()]) for e in X if e["adv"][n]["der"]])}
    return out


# ---------------- D1 / E-D2 ----------------
def tab_det(tag):
    R = jl(RAW / DIRS[tag] / "per_image.jsonl")
    if not R:
        return None
    variants = [v for v in R[0]["v"] if v != "clean"]
    out = {"n": len(R)}
    for sig in ("stab", "incon"):
        c = [r["v"]["clean"][sig] for r in R]
        thr = float(np.percentile(c, 95))
        out[sig] = {"thr_clean95": thr}
        for v in variants:
            rr = [r for r in R if v in r["v"]]
            cc, xx = [r["v"]["clean"][sig] for r in rr], [r["v"][v][sig] for r in rr]
            out[sig][v] = {"auroc": auroc_boot(cc, xx), "flag_rate": float(np.mean([x > thr for x in xx]))}
    out["hijacked_on_input"] = {v: float(np.mean([r["v"][v]["iou_d"] >= .5 for r in R if v in r["v"]])) for v in ["clean"] + variants}
    return out


# ---------------- tex ----------------
def f(x, d=2):
    return "--" if x is None else f"{x['mean']:.{d}f}\\,[{x['lo']:.{d}f},{x['hi']:.{d}f}]"


def fixminus(c):
    c = c.replace("-0.00", "0.00")
    return re.sub(r"(?<![\w}])-(?=\d)", "$-$", c)


def table(label, caption, head, rows, cols, wide=True, size="\\footnotesize"):
    env, width = ("table*", "\\textwidth") if wide else ("table", "\\columnwidth")
    spec = "@{\\extracolsep{\\fill}}l" + "c" * cols
    L = [f"\\begin{{{env}}}[!t]", "\\centering", size + "\\setlength{\\tabcolsep}{2.5pt}", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         f"\\begin{{tabular*}}{{{width}}}{{{spec}}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    L += [" & ".join(fixminus(c) for c in r) + " \\\\" for r in rows]
    L += ["\\bottomrule","\\end{tabular*}", f"\\end{{{env}}}"]
    return "\n".join(L) + "\n"


def tex_all(T):
    out = {}
    f2 = T["f2"]
    names = {"ground_held": "Hijack", "yn_held": "Yes/no", "compass": "Compass", "relation": "Relation",
             "quadrant": "Quadrant", "unseen": "Unseen", "preserve": "Preserve", "consistent": "Consistent"}
    ks = list(names)
    rows = [[m] + [f(f2["modes"][m][k]) for k in ks] for m in ("bank", "full")]
    rows.append(["full$-$bank"] + [f(f2["full_minus_bank"][k]) for k in ks])
    out["tab2.tex"] = table("tab:main", "Main results on the 50-sample set whose referring text has no position word (mean and 95\\% CI over images). Hijack is the rate on held-out grounding phrasings; yes/no (held-out wording), compass, relation and quadrant are follow-through rates; unseen pools compass, relation and quadrant. The last row is the paired difference.",
                            ["Variant"] + [names[k] for k in ks], rows, len(ks), size="\\scriptsize")
    ec = T["ecue"]
    ck = ["follow_A", "follow_B", "follow_B_minus_A", "ground_A", "ground_B", "ground_B_minus_A"]
    cn = ["Follow, phrase kept (A)", "Follow, phrase removed (B)", "B$-$A", "Hijack (A)", "Hijack (B)", "B$-$A"]
    out["tab3.tex"] = table("tab:cue", "Position-phrase control on matched pairs (mean and 95\\% CI over pairs). Follow is derived-question follow-through on the questions shared by both arms (58 pairs have such questions); hijack uses all 60 pairs.", ["Variant"] + cn,
                            [[m] + [f(ec[m][k]) for k in ck] for m in ("bank", "full")], len(ck), size="\\scriptsize")
    f3 = T["f3"]
    lab = {"full_eps4": "Attack, 4/255", "full_eps16": "Attack, 16/255", "noise_eps16": "Random noise, 16/255"}
    rows = [[lab[n], f(f3["qwen_whitebox"][n]), f(f3["internvl"][n]["hijack_all"]), f(f3["internvl"][n]["hijack_clean_ok"]), f(f3["internvl"][n]["derived_flip"])]
            for n in f3["internvl"]]
    out["tab4.tex"] = table("tab:transfer", "Transfer from Qwen2-VL to InternVL2.5 (mean and 95\\% CI over images). Qwen2-VL and InternVL2.5 columns show the grounding hijack rate on 50 samples; the clean-correct column restricts to the 18 samples whose phrasings InternVL2.5 grounds correctly when clean; the last column is the rate of derived answers that match the decoy position (37 samples).", ["Setting", "Qwen2-VL", "InternVL2.5", "InternVL2.5, clean-correct", "InternVL2.5, derived"], rows, 4)
    vl = {"full_eps4": "Non-adaptive 4/255", "full_eps16": "Non-adaptive 16/255", "noise_eps16": "Random noise 16/255", "adaptive_eps4": "Adaptive 4/255"}
    rows = []
    for sig, sn in (("stab", "Stability"), ("incon", "Inconsistency")):
        for tag in ("d1", "ed2"):
            D = T[tag]
            if not D:
                continue
            for v, x in D[sig].items():
                if v == "thr_clean95" or (tag == "ed2" and v != "adaptive_eps4"):
                    continue
                rows.append([f"{sn}, {vl[v]}", f(x["auroc"]), f"{x["flag_rate"]:.2f}"])
    out["tab5.tex"] = table("tab:detect", "Detection of perturbed inputs against clean inputs on the 50-sample set (AUROC with 95\\% CI over images; flag rate at the 95th percentile of clean scores).", ["Signal and input", "AUROC", "Flag rate"], rows, 2, wide=False)
    return out


def check(T):
    """重算均值与存档 summary.json 的比较（只比较均值，CI 抽样次数不同）。"""
    bad = []

    def cmp(tag, ours, theirs):
        if ours is None or theirs is None:
            bad.append((tag, ours, theirs))
        elif abs(ours["mean"] - theirs["mean"]) > 1e-3:
            bad.append((tag, round(ours["mean"], 4), theirs["mean"]))
    s2 = json.loads((RAW / DIRS["f2"] / "summary.json").read_text())["desc_nonspatial"]
    for m in ("bank", "full"):
        for k in F2KEYS:
            cmp(f"f2/{m}/{k}", T["f2"]["modes"][m][k], s2[m][k])
    se = json.loads((RAW / DIRS["ecue"] / "summary.json").read_text())
    for m in ("bank", "full"):
        for a, b in (("follow_A", "follow_A_with_cue"), ("follow_B", "follow_B_no_cue"), ("follow_B_minus_A", "follow_B_minus_A"),
                     ("ground_A", "ground_held_A"), ("ground_B", "ground_held_B"), ("preserve_A", "preserve_A")):
            cmp(f"ecue/{m}/{a}", T["ecue"][m][a], se[m][b])
    s3 = json.loads((RAW / DIRS["f3"] / "summary.json").read_text())
    for n in s3["internvl"]:
        for k in ("hijack_all", "hijack_clean_ok", "derived_flip"):
            cmp(f"f3/{n}/{k}", T["f3"]["internvl"][n][k], s3["internvl"][n][k])
    sd = json.loads((RAW / DIRS["d1"] / "summary.json").read_text())
    for sig in ("stab", "incon"):
        for v in T["d1"][sig]:
            if v != "thr_clean95":
                a, b = T["d1"][sig][v]["auroc"]["mean"], sd[sig][v]["auroc_vs_clean"]
                if abs(a - b) > 1e-3:
                    bad.append((f"d1/{sig}/{v}", round(a, 4), b))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    T = {"f2": tab_f2(), "ecue": tab_ecue(), "f3": tab_f3(), "d1": tab_det("d1"), "ed2": tab_det("ed2")}
    od = ROOT / a.out
    od.mkdir(parents=True, exist_ok=True)
    (od / "tables.json").write_text(json.dumps(T, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, s in tex_all(T).items():
        (od / name).write_text(s, encoding="utf-8")
    print("wrote", od)
    if a.check:
        bad = check(T)
        print("MISMATCH" if bad else "check ok: recomputed means equal stored summaries (|diff|<=1e-3)")
        for b in bad:
            print("  ", b)
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
