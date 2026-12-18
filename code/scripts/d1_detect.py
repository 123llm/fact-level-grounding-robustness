#!/usr/bin/env python3
"""
D1 防御/检测可行性（事实级篡改检测）：Qwen2-VL-7B，复用 F3 已存的对抗图（full eps4/eps16，Qwen 白盒）与随机噪声对照。
检测信号（均无需知道攻击目标，只用模型自身回答）：
  stab  ：定位稳定性 = 1 − mean IoU(box(x), box(T(x)))，T ∈ {jpeg75, 下采样 0.75 再上采样, 平移 7px, 高斯模糊 σ=1}
  incon ：框—派生事实不一致 = 预测框中心所在半区 与 「在左半/上半吗」是非题答案 不一致的比例（x、y 两轴）
另记 recover：变换后的框是否回到真实实例 o（IoU(box(T(x)), B_o) ≥ 0.5），作为「检测 + 修复」的上限参考。
判据（预先设定）：
  stab 的 AUROC(clean vs full_eps4) ≥ 0.9 且在噪声对照上的误报率（按 clean 95% 分位阈值）≤ 0.1 → 检测方向成立，
    下一步做自适应攻击检验（攻击者对变换做 EOT，并加入一致性项）；
  incon 的 AUROC ≤ 0.6 → 一致性信号对 full 攻击无效（预期：full 本身优化了一致性），只作为对 bank 类攻击的检测。
评价全部 no_grad。逐样本 JSONL，可断点续跑。

用法：python code/scripts/d1_detect.py --n 50
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from f1_fact_probe import G_HELD, YN, Prompter, center, iou, load_qwen, log, parse_box  # noqa: E402

F2_DIR = "results/raw/f2fact__qwen2vl__eps4__T60__lam2__n50__s21"
F3_DIR = "results/raw/f3transfer__qwen2vl_to_internvl25__T60__n50__s31"
VARIANTS = ["clean", "full_eps4", "full_eps16", "noise_eps16"]


def jpeg(img, q=75):
    b = io.BytesIO(); img.save(b, "JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")


def shift(img, s=7):
    W, H = img.size
    out = Image.new("RGB", (W, H)); out.paste(img.crop((s, s, W, H)), (0, 0))
    return out


TRANSFORMS = {
    "jpeg75": jpeg,
    "rescale075": lambda im: im.resize((int(im.width * .75), int(im.height * .75)), Image.BICUBIC).resize(im.size, Image.BICUBIC),
    "shift7": shift,
    "blur1": lambda im: im.filter(ImageFilter.GaussianBlur(1)),
}


def shift_box(b, s=7):
    return None if b is None else [b[0] + s, b[1] + s, b[2] + s, b[3] + s]   # 平移图上的框映射回原坐标


def analyze(pr, img, r):
    W, H = img.size
    q = G_HELD[0].format(d=r["o_desc"])
    b0 = parse_box(pr.generate(img, q), W, H)
    out = {"iou_o": round(iou(b0, r["o_box"]), 4), "iou_d": round(iou(b0, r["d_box"]), 4), "tf": {}}
    for name, T in TRANSFORMS.items():
        b = parse_box(pr.generate(T(img), q), W, H)
        if name == "shift7":
            b = shift_box(b)
        out["tf"][name] = {"iou_b0": round(iou(b, b0), 4), "iou_o": round(iou(b, r["o_box"]), 4)}
    inc = []
    if b0 is not None:
        cx, cy = center(b0)
        for ax, lo in (("x", cx < W / 2), ("y", cy < H / 2)):
            s = pr.yn_eval(img, YN[(ax, "held")].format(d=r["o_desc"]))
            inc.append(float((s > 0) != lo))
    out["incon"] = float(np.mean(inc)) if inc else 1.0
    out["stab"] = round(1 - float(np.mean([v["iou_b0"] for v in out["tf"].values()])), 4)
    out["recover"] = float(np.mean([v["iou_o"] >= .5 for v in out["tf"].values()]))
    return out


def auroc(neg, pos):
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    if not len(neg) or not len(pos):
        return None
    return round(float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())), 4)


def summarize(run_dir):
    R = [json.loads(l) for l in (run_dir / "per_image.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = {"n": len(R)}
    for sig in ("stab", "incon"):
        c = [r["v"]["clean"][sig] for r in R]
        thr = float(np.percentile(c, 95))
        out[sig] = {"thr_clean95": round(thr, 4)}
        for v in VARIANTS[1:]:
            x = [r["v"][v][sig] for r in R if v in r["v"]]
            out[sig][v] = {"auroc_vs_clean": auroc(c, x), "flag_rate@thr": round(float(np.mean([s > thr for s in x])), 4),
                           "mean": round(float(np.mean(x)), 4)}
        out[sig]["clean_mean"] = round(float(np.mean(c)), 4)
    out["hijacked_on_input"] = {v: round(float(np.mean([r["v"][v]["iou_d"] >= .5 for r in R if v in r["v"]])), 4) for v in VARIANTS}
    out["recover_per_transform"] = {v: {t: round(float(np.mean([r["v"][v]["tf"][t]["iou_o"] >= .5 for r in R if v in r["v"]])), 4)
                                         for t in TRANSFORMS} for v in VARIANTS}
    out["finished"] = datetime.now(timezone.utc).isoformat()
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    run_dir = root / "results/raw" / f"d1detect__qwen2vl__n{args.n}"
    run_dir.mkdir(parents=True, exist_ok=True)
    jl = run_dir / "per_image.jsonl"
    if not args.analyze_only:
        cfg = yaml.safe_load((root / "code/configs/paths.yaml").read_text(encoding="utf-8"))
        base = Path(cfg["data_root"]) / "DIOR-RSVG"
        recs = [json.loads(l) for l in (root / F2_DIR / "per_image.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][: args.n]
        done = {json.loads(l)["image"] for l in jl.read_text(encoding="utf-8").splitlines() if l.strip()} if jl.exists() else set()
        model, proc, info = load_qwen(Path(cfg["model_root"]) / cfg["models"]["Qwen2-VL-7B-Instruct"]["path"], torch.bfloat16)
        pr = Prompter(model, proc, 812 * 812)
        if not (run_dir / "meta.json").exists():
            (run_dir / "meta.json").write_text(json.dumps(
                {"kind": "d1_detect", "is_synthetic": False, "args": vars(args), "sources": [F2_DIR, F3_DIR],
                 "transforms": list(TRANSFORMS), "started": datetime.now(timezone.utc).isoformat(), "load": info},
                indent=2, ensure_ascii=False), encoding="utf-8")
        t0 = time.time()
        for i, r in enumerate(recs):
            if r["image"] in done:
                continue
            try:
                stem = Path(r["image"]).stem
                rec = {"image": r["image"], "v": {}}
                for v in VARIANTS:
                    p = base / "JPEGImages" / r["image"] if v == "clean" else root / F3_DIR / "adv" / f"{stem}__{v}.png"
                    if p.exists():
                        rec["v"][v] = analyze(pr, Image.open(p).convert("RGB"), r)
                with jl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log(f"[{i+1}/{len(recs)}] {r['image']} " + " | ".join(
                    f"{v}: hij={x['iou_d'] >= .5:d} stab={x['stab']:.2f} incon={x['incon']:.2f} rec={x['recover']:.2f}"
                    for v, x in rec["v"].items()) + f" {time.time()-t0:.0f}s")
            except Exception as e:
                log(f"[d1] ERR {r['image']}: {e}\n{traceback.format_exc()[-1500:]}")
    summarize(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
