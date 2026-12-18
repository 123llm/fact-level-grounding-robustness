#!/usr/bin/env python3
"""Tables for the general-domain experiments (RefCOCO family, VRSBench, transfer matrix).

Reads results/raw_g2/{g2fact__*,xfer__*}/ (copied from the A100 run directory) and writes three-rule LaTeX tables to
results/release/r2/tables/ plus tables.json with the numbers. No number is typed by hand.

  python code/scripts/s9_general_tables.py            # write tables
  python code/scripts/s9_general_tables.py --check    # recompute means from per_image.jsonl and compare with summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results/raw_g2"            # n30 runs, transfer runs, VRSBench
RAWN = ROOT / "results/raw_g2n"          # merged n100 cells (s9c_merge_runs.py)
RAWX = ROOT / "results/raw_g2x"          # matched position-word (g2cue__*) and detection (g2detect__*) runs
RAWN3 = ROOT / "results/raw_g2n3"        # RefCOCO cells extended to n300 (s9c_merge_runs.py) and the InternVL3-8B white-box run
RAWE = ROOT / "results/raw_g2e"          # perturbation-budget sweep (eps 2/8/16) and full-precision control, RefCOCO, n100
OUT = ROOT / "results/release/r2/tables"
NAMES = {"qwen25vl_7b": "Qwen2.5-VL-7B", "qwen25vl_3b": "Qwen2.5-VL-3B", "qwen3vl_4b": "Qwen3-VL-4B",
         "deepeyes_7b": "DeepEyes-7B", "internvl3_8b": "InternVL3-8B", "qwen3vl_8b": "Qwen3-VL-8B",
         "minio3_7b": "Mini-o3-7B", "pixelreasoner_7b": "PixelReasoner-7B"}
MODEL_ORDER = ["qwen25vl_7b", "qwen25vl_3b", "qwen3vl_4b", "qwen3vl_8b", "deepeyes_7b", "minio3_7b", "pixelreasoner_7b",
               "internvl3_8b"]   # InternVL3-8B: RefCOCO only, at most 6 tiles
METRICS = [("ground_held", "Hijack"), ("yn_held", "Yes/no"), ("compass", "Compass"), ("relation", "Relation"),
           ("quadrant", "Quadrant"), ("unseen", "Unseen"), ("preserve", "Preserve"), ("consistent", "Consistent")]


def run_dir(model, data):
    c = sorted(RAWN3.glob(f"g2fact__{model}__{data}__eps4__T60__n*__s21")) or \
        sorted(RAWN.glob(f"g2fact__{model}__{data}__eps4__T60__n100__s21")) or         sorted(RAW.glob(f"g2fact__{model}__{data}__eps4__T60__n30__s21"))
    return c[0] if c else None


def load_summary(model, data):
    d = run_dir(model, data)
    return json.loads((d / "summary.json").read_text()) if d and (d / "summary.json").exists() else None


def cell(m, nd=2):
    if not m or m.get("mean") is None:
        return "--"
    lo, hi = m["ci95"]
    return f"{m['mean']:.{nd}f}\\,[{lo:.{nd}f},{hi:.{nd}f}]"


def cp_upper(k, n, alpha=0.05):
    """One-sided exact (Clopper-Pearson) upper bound, 1-alpha level, for k successes of n."""
    if n == 0:
        return float("nan")
    if k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
        lo, hi = (p, hi) if cdf > alpha else (lo, p)
    return hi


def boot(v, B=4000, seed=0):
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    b = rng.choice(v, size=(B, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def tabular(cols, rows, spec=None):
    spec = spec or "l" + "c" * (len(cols) - 1)
    s = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}" + spec + "}", "\\toprule", " & ".join(cols) + " \\\\", "\\midrule"]
    for r in rows:
        s.append(r if isinstance(r, str) and r == "\\midrule" else " & ".join(r) + " \\\\")
    s += ["\\bottomrule", "\\end{tabular*}"]
    return "\n".join(s)


def wrap(caption, label, body, size="scriptsize"):
    return ("\\begin{table*}[!t]\n\\centering\n\\" + size + "\\setlength{\\tabcolsep}{1.8pt}\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n{body}\n\\end{{table*}}\n")


def tab_main(data, label, caption, models=MODEL_ORDER):
    rows, num = [], {}
    models = [x for x in models if load_summary(x, data)]
    for md in models:
        s = load_summary(md, data)
        for i, v in enumerate(("bank", "full")):
            m = s["all"][v]
            rows.append([NAMES[md] if i == 0 else "", v, str(s["n"]) if i == 0 else ""] + [cell(m.get(k)) for k, _ in METRICS])
            num[f"{md}/{v}"] = {k: m.get(k) for k, _ in METRICS} | {"n": s["n"]}
        if md != models[-1]:
            rows.append("\\midrule")
    cols = ["Model", "Variant", "$N$"] + [h for _, h in METRICS]
    return wrap(caption, label, tabular(cols, rows, "llc" + "c" * len(METRICS))), num


def tab_cue(data, label, caption, models=MODEL_ORDER):
    rows, num = [], {}
    for md in models:
        s = load_summary(md, data)
        if not s:
            continue
        for i, v in enumerate(("bank", "full")):
            a, b = s["desc_nonspatial"].get(v), s["desc_spatial"].get(v)
            if not a or not b:
                continue
            rows.append([NAMES[md] if i == 0 else "", v, str(a["ground_held"]["n"]), cell(a.get("yn_held")), cell(a.get("unseen")),
                         str(b["ground_held"]["n"]), cell(b.get("yn_held")), cell(b.get("unseen"))])
            num[f"{md}/{v}"] = {"nonspatial": a, "spatial": b}
        if md != models[-1]:
            rows.append("\\midrule")
    cols = ["Model", "Variant", "$N$", "Yes/no", "Unseen", "$N$", "Yes/no", "Unseen"]
    body = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llcccccc}", "\\toprule",
            " & & \\multicolumn{3}{c}{No position word} & \\multicolumn{3}{c}{Position word} \\\\",
            "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}", " & ".join(cols) + " \\\\", "\\midrule"]
    for r in rows:
        body.append(r if isinstance(r, str) else " & ".join(r) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular*}"]
    return wrap(caption, label, "\n".join(body)), num


def paired_diff(model, data, a="full", b="bank"):
    """Per-sample paired difference a - b for each metric, bootstrapped over images (samples with the metric in both)."""
    sys.path.insert(0, str(ROOT / "code/scripts"))
    from f2_fact_probe import per_sample
    d = run_dir(model, data)
    recs = [json.loads(l) for l in (d / "per_image.jsonl").read_text().splitlines() if l.strip()]
    out = {}
    for k, _ in METRICS:
        v = []
        for r in recs:
            pa, pb = per_sample(r["adv"][a])[k], per_sample(r["adv"][b])[k]
            if pa is not None and pb is not None:
                v.append(float(pa) - float(pb))
        if v:
            m, lo, hi = boot(v)
            out[k] = {"mean": m, "ci95": [lo, hi], "n": len(v)}
    return out


def dcell(m):
    if not m:
        return "--"
    f = lambda x: f"{x:.2f}".replace("-", "$-$")
    return f"{f(m['mean'])}\\,[{f(m['ci95'][0])},{f(m['ci95'][1])}]"


def tab_diff(data, label, caption, models=MODEL_ORDER):
    rows, num = [], {}
    for md in models:
        if not run_dir(md, data) or not (run_dir(md, data) / "summary.json").exists():
            continue
        dd = paired_diff(md, data)
        rows.append([NAMES[md], str(json.loads((run_dir(md, data) / "summary.json").read_text())["n"])] + [dcell(dd.get(k)) for k, _ in METRICS])
        num[md] = dd
    cols = ["Model", "$N$"] + [h for _, h in METRICS]
    return wrap(caption, label, tabular(cols, rows, "lc" + "c" * len(METRICS))), num


def xfer_stats(src, tgt):
    d = sorted(RAW.glob(f"xfer__g2fact__{src}__refcoco__eps4__T60__n100__s21_adv__{tgt}"))
    if not d or not (d[0] / "per_image.jsonl").exists():
        return None
    rows = [json.loads(l) for l in (d[0] / "per_image.jsonl").read_text().splitlines() if l.strip()]
    out = {}
    for kind in ("full", "noise"):
        per, hit = [], 0
        for r in rows:
            ok = [t for t, v in r["clean"].items() if v["iou_o"] >= 0.5]
            if not ok or kind not in r["adv"]:
                continue
            h = float(np.mean([r["adv"][kind][t]["iou_d"] >= 0.5 for t in ok]))
            per.append(h)
            hit += h > 0
        mean, lo, hi = boot(per) if per else (float("nan"),) * 3
        out[kind] = {"mean": mean, "ci95": [lo, hi], "n": len(per), "images_hit": hit,
                     "upper_exact": cp_upper(hit, len(per)) if per else float("nan")}
    out["clean_correct"] = float(np.mean([np.mean([v["iou_o"] >= 0.5 for v in r["clean"].values()]) for r in rows]))
    return out


def tab_transfer(label, caption):
    sources = ["qwen25vl_7b", "qwen3vl_4b"]
    targets = ["qwen25vl_7b", "qwen25vl_3b", "deepeyes_7b", "qwen3vl_4b", "qwen3vl_8b", "minio3_7b", "pixelreasoner_7b", "internvl3_8b"]
    rows, num = [], {}
    for si, s in enumerate(sources):
        for kind, kname in (("full", "attack"), ("noise", "noise")):
            r = [NAMES[s] if kind == "full" else "", kname]
            for t in targets:
                st = xfer_stats(s, t)
                if not st:
                    r.append("--")
                    continue
                k = st[kind]
                if k["images_hit"] == 0:
                    r.append(f"0/{k['n']} ($\\le${k['upper_exact']:.2f})")
                else:
                    r.append(f"{k['mean']:.2f}\\,[{k['ci95'][0]:.2f},{k['ci95'][1]:.2f}]")
                num[f"{s}>{t}/{kind}"] = k | {"clean_correct": st["clean_correct"]}
            rows.append(r)
        if si < len(sources) - 1:
            rows.append("\\midrule")
    cols = ["Source", "Images"] + [NAMES[t].replace("-", "-\\allowbreak ") for t in targets]
    return wrap(caption, label, tabular(cols, rows, "ll" + "c" * len(targets))), num


def union_records(pattern):
    """Union (by image) of per_image.jsonl over all shard directories matching pattern in RAWX."""
    seen, recs = set(), []
    for d in sorted(RAWX.glob(pattern)):
        p = d / "per_image.jsonl"
        if not p.exists():
            continue
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r["image"] not in seen:
                    seen.add(r["image"])
                    recs.append(r)
    return recs


def pm(m, nd=2):
    """mean [lo, hi] of a bootstrap dict; signed values use a math minus."""
    if not m:
        return "--"
    f = lambda x: f"{x:.{nd}f}".replace("-", "$-$")  # noqa: E731
    return f"{f(m['mean'])}\\,[{f(m['ci95'][0])},{f(m['ci95'][1])}]"


CUE_MODELS = ["qwen25vl_7b", "qwen3vl_4b"]


def tab_cue_matched(label, caption):
    """Matched position-word test: same image, object and decoy; expression with vs without its trailing position phrase."""
    sys.path.insert(0, str(ROOT / "code/gen"))
    from g2_cue import summarize
    rows, num = [], {}
    for md in CUE_MODELS:
        recs = union_records(f"g2cue__{md}__refcoco__*")
        if not recs:
            continue
        s = summarize(recs, ["bank", "full"])
        for i, v in enumerate(("bank", "full")):
            x = s[v]
            rows.append([NAMES[md] if i == 0 else "", v, str(len(recs)) if i == 0 else "", pm(x["follow_A_with_cue"]), pm(x["follow_B_no_cue"]),
                         pm(x["follow_B_minus_A"]), pm(x["ground_held_A"]), pm(x["ground_held_B"]), pm(x["ground_held_B_minus_A"])])
            num[f"{md}/{v}"] = x | {"n_pairs": len(recs)}
        if md != CUE_MODELS[-1]:
            rows.append("\\midrule")
    cols = ["Model", "Variant", "Pairs", "With", "Without", "Diff.", "With", "Without", "Diff."]
    body = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llccccccc}", "\\toprule",
            " & & & \\multicolumn{3}{c}{Follow-through} & \\multicolumn{3}{c}{Hijack} \\\\",
            "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}", " & ".join(cols) + " \\\\", "\\midrule"]
    for r in rows:
        body.append(r if isinstance(r, str) else " & ".join(r) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular*}"]
    return wrap(caption, label, "\n".join(body)), num


def tab_detect(label, caption):
    sys.path.insert(0, str(ROOT / "code/gen"))
    from g2_detect import summarize
    rows, num = [], {}
    models = [m for m in MODEL_ORDER if union_records(f"g2detect__{m}__refcoco__*")]
    for md in models:
        recs = union_records(f"g2detect__{md}__refcoco__*")
        s = summarize(recs)
        row = [NAMES[md], str(s["n"]), f"{s['hijacked_on_input']['full_eps4']:.2f}", f"{s['hijacked_on_input']['adaptive_eps4']:.2f}"]
        for sig in ("stab", "incon"):
            for v in ("full_eps4", "adaptive_eps4", "noise_eps4"):
                a = s[sig][v]
                ci = a["auroc_ci95"]
                row.append(f"{a['auroc_vs_clean']:.2f}" + (f"\\,[{ci[0]:.2f},{ci[1]:.2f}]" if ci else ""))
        rows.append(row)
        num[md] = s
    cols = ["Model", "$N$", "Full", "Adapt.", "Full", "Adapt.", "Noise", "Full", "Adapt.", "Noise"]
    body = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccccccc}", "\\toprule",
            " & & \\multicolumn{2}{c}{Hijack rate} & \\multicolumn{3}{c}{AUROC, transform stability} & \\multicolumn{3}{c}{AUROC, inconsistency} \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}", " & ".join(cols) + " \\\\", "\\midrule"]
    for r in rows:
        body.append(" & ".join(r) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular*}"]
    return wrap(caption, label, "\n".join(body)), num


BUDGET_MODELS = ["qwen25vl_7b", "qwen3vl_4b"]
BUDGET_TAGS = [("eps2", "2/255"), ("eps4", "4/255"), ("eps8", "8/255"), ("eps16", "16/255"), ("fp", "4/255, bf16")]


def budget_records(model, tag):
    """Records of one budget / precision cell: union by image over its run directories (sharded cells have several)."""
    if tag == "eps4":
        d = RAWN / f"g2fact__{model}__refcoco__eps4__T60__n100__s21"
        return [json.loads(l) for l in (d / "per_image.jsonl").read_text().splitlines() if l.strip()]
    pat = f"g2fact__{model}__refcoco__eps4__T60__n100__s21_fp" if tag == "fp" else f"g2fact__{model}__refcoco__{tag}__T60__n*__s21*"
    seen, recs = set(), []
    for d in sorted(RAWE.glob(pat)):
        for l in (d / "per_image.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r["image"] not in seen:
                    seen.add(r["image"])
                    recs.append(r)
    return recs


def tab_budget(label, caption):
    sys.path.insert(0, str(ROOT / "code/scripts"))
    from f2_fact_probe import summarize
    keys = [("ground_held", "Hijack"), ("yn_held", "Yes/no"), ("unseen", "Unseen"), ("preserve", "Preserve"), ("consistent", "Consistent")]
    rows, num = [], {}
    for mi, md in enumerate(BUDGET_MODELS):
        first = True
        for tag, tl in BUDGET_TAGS:
            recs = budget_records(md, tag)
            if not recs:
                continue
            s = summarize(recs, ["bank", "full"], 21)
            for v in ("bank", "full"):
                m = s["all"][v]
                rows.append([NAMES[md] if first else "", tl if v == "bank" else "", v, str(s["n"]) if v == "bank" else ""]
                            + [cell(m.get(k)) for k, _ in keys])
                num[f"{md}/{tag}/{v}"] = {k: m.get(k) for k, _ in keys} | {"n": s["n"]}
                first = False
            num[f"{md}/{tag}/split"] = {"spatial": s["desc_spatial"], "nonspatial": s["desc_nonspatial"]}
        if mi < len(BUDGET_MODELS) - 1:
            rows.append("\\midrule")
    cols = ["Model", "Setting", "Variant", "$N$"] + [h for _, h in keys]
    return wrap(caption, label, tabular(cols, rows, "lllc" + "c" * len(keys))), num


DEF_VARIANTS = [("bank", "bank"), ("full", "full"), ("adaptive_d1", "adaptive to D1"), ("adaptive_d2", "adaptive to D2")]


def tab_defense(label, caption):
    """Defense pilot (g2_defense.py, two shards merged by s10_defense_summary.py from the per-sample records)."""
    sys.path.insert(0, str(ROOT / "code/scripts"))
    from s10_defense_summary import merged
    s = merged()
    f = lambda x: f"{x:.2f}"  # noqa: E731
    rows = []
    for v, vn in DEF_VARIANTS:
        r = [vn, f(s["d1"][v]["hijack"])]
        for det in ("d1", "d2"):
            a = s[det][v]
            r += [f"{f(a['auroc'])}\\,[{f(a['auroc_ci95'][0])},{f(a['auroc_ci95'][1])}]", f(a["evade"]["mean"])]
        r.append(f(s["d1_or_d2"][v]["evade"]["mean"]))
        rows.append(r)
    body = ["\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lcccccc}", "\\toprule",
            " & & \\multicolumn{2}{c}{D1} & \\multicolumn{2}{c}{D2} & D1$\\lor$D2 \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-7}",
            "Attack & Hij. & AUROC & Ev. & AUROC & Ev. & Ev. \\\\", "\\midrule"]
    body += [" & ".join(r) + " \\\\" for r in rows]
    body += ["\\bottomrule", "\\end{tabular*}"]
    return ("\\begin{table}[!t]\n\\centering\n\\scriptsize\\setlength{\\tabcolsep}{1.5pt}\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n" + "\n".join(body) + "\n\\end{table}\n"), s


def check():
    bad = 0
    for d in sorted(RAW.glob("g2fact__*")):
        sp, pj = d / "summary.json", d / "per_image.jsonl"
        if not (sp.exists() and pj.exists()):
            continue
        n = sum(1 for l in pj.read_text().splitlines() if l.strip())
        s = json.loads(sp.read_text())
        if n != s["n"]:
            print(f"MISMATCH {d.name}: per_image {n} vs summary n {s['n']}")
            bad += 1
    print("check:", "OK" if not bad else f"{bad} mismatches")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        sys.exit(1 if check() else 0)
    OUT.mkdir(parents=True, exist_ok=True)
    nums = {}
    cap = ("(mean and 95\\% bootstrap CI over images; $N$ is the number of samples). Hijack is the rate on held-out grounding phrasings; "
           "yes/no (held-out wording), compass, relation and quadrant are follow-through rates; unseen pools compass, relation and quadrant; "
           "consistent requires all held-out phrasings and derived answers to agree with the decoy.")
    jobs = [("tabg1_refcoco", tab_main("refcoco", "tab:g-refcoco", "Main results on RefCOCO " + cap)),
            ("tabg2_refcocog", tab_main("refcocog", "tab:g-refcocog", "Main results on RefCOCOg " + cap)),
            ("tabg1d_refcoco_diff", tab_diff("refcoco", "tab:g-refcoco-diff",
                                             "Paired difference full $-$ bank on RefCOCO (mean and 95\\% bootstrap CI over the paired per-sample values; the same samples as the main table).")),
            ("tabg2d_refcocog_diff", tab_diff("refcocog", "tab:g-refcocog-diff",
                                              "Paired difference full $-$ bank on RefCOCOg (mean and 95\\% bootstrap CI over the paired per-sample values; the same samples as the main table).")),
            ("tabg3_cue", tab_cue("refcoco", "tab:g-cue",
                                  "Effect of a position word in the referring text on RefCOCO (mean and 95\\% CI over images). "
                                  "Samples are split by whether the expression contains a position word; yes/no is the held-out wording and unseen pools compass, relation and quadrant. "
                                  "The two groups contain different images and objects.")),
            ("tabg4_transfer", tab_transfer("tab:g-transfer",
                                            "Transfer of perturbations (4/255) generated on the source model to other models, on RefCOCO (the first 100 samples of Qwen2.5-VL-7B and Qwen3-VL-4B). "
                                            "Entries are the hijack rate among samples the target grounds correctly when clean (mean and 95\\% CI over images); "
                                            "where no image is hijacked the entry gives the count and the one-sided 95\\% exact upper bound. "
                                            "Noise rows use random sign noise of the same size.")),
            ("tabg3b_cue_matched", tab_cue_matched("tab:g-cue-matched",
                                                   "Matched position-word test on RefCOCO: the same image, object and decoy, with the original expression (With) and with its trailing position phrase removed (Without). "
                                                   "Follow-through is the rate over the derived questions both arms share; hijack is the rate on held-out grounding phrasings. "
                                                   "Diff. is Without $-$ With, mean and 95\\% bootstrap CI over image pairs.")),
            ("tabg6_detect", tab_detect("tab:g-detect",
                                        "Detection of the full attack on RefCOCO from the model's own answers. Hijack rate is on the attacked input. "
                                        "AUROC separates clean inputs from attacked ones (full: non-adaptive; Adapt.: attack optimised through the detector's transformations; Noise: random sign noise of the same size), mean and 95\\% bootstrap CI over images.")),
            ("tabg7_budget", tab_budget("tab:g-budget",
                                        "Perturbation budget and quantization on RefCOCO (mean and 95\\% bootstrap CI over images; $N$ is the number of samples). "
                                        "Each setting repeats the main run with one change: the $\\ell_\\infty$ budget (step size, number of steps and candidate order unchanged), "
                                        "or a bfloat16 language model instead of the 4-bit one (bf16). The 4/255 rows are the first 100 samples of the main run.")),
            ("tabg8_defense", tab_defense("tab:g-defense",
                                          "Cross-examination (D1) and a weight-diverse checker (D2) on RefCOCO, Qwen2.5-VL-7B victim with Qwen3-VL-4B as checker, 50 samples. "
                                          "Hij.\\ is the hijack rate on the deployed phrasing; AUROC separates attacked from clean inputs (95\\% bootstrap CI over images); Ev.\\ is the rate of samples hijacked and not flagged at the clean 95th percentile "
                                          "(for D1$\\lor$D2 each detector at its clean 97.5th percentile).")),
            ("tabg5_vrsbench", tab_main("vrsbench", "tab:g-vrs", "Remote-sensing extension on VRSBench " + cap, MODEL_ORDER[:1] + MODEL_ORDER[2:]))]
    for name, (tex, num) in jobs:
        (OUT / f"{name}.tex").write_text(tex)
        nums[name] = num
        print(f"{name}: {len(num)} cells")
    (OUT / "tables.json").write_text(json.dumps(nums, indent=1, default=float))


if __name__ == "__main__":
    main()
