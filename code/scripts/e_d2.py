#!/usr/bin/env python3
"""
E-D2 自适应检测检验（协议 §5，H3c）：攻击者知道检测器用的四种变换，攻击时对其做 EOT。
样本与 E-D1 相同（F2 的 50 个 (图, o, d)）；损失为 F2 的 full 模式；eps=4/255，alpha=0.5/255，60 步。
每步从 {无变换, jpeg75, shift7, rescale0.75, blur1} 中均匀选一个作用于场景再进预处理；
shift/rescale/blur 用可微的 torch 实现，jpeg 用直通估计（前向真 JPEG，反向恒等）。
评价：对抗图在 E-D1 的 analyze() 下的 stab/incon 与劫持率，写成与 d1 相同格式的 per_image.jsonl
（v.clean 与 v.full_eps4 复制自 E-D1，v.adaptive_eps4 为本实验），由 s8_tables.py 计算 AUROC。
攻击前向不用 no_grad、inference_mode 或 detach（jpeg 的直通项除外，那是反向近似本身）；评价走 no_grad。

用法：python code/scripts/e_d2.py --n 50 [--smoke]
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
import torch.nn.functional as F
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f2_fact_probe as f2  # noqa: E402
from d1_detect import analyze  # noqa: E402
from f1_fact_probe import Prompter, QwenPipe, load_qwen, log, load_objs, to_pil  # noqa: E402

D1_DIR = "results/raw/d1detect__qwen2vl__n50"
F2_DIR = "results/raw/f2fact__qwen2vl__eps4__T60__lam2__n50__s21"
TF_NAMES = ["none", "jpeg75", "shift7", "rescale075", "blur1"]


def t_jpeg(x):
    """前向：真 JPEG（质量 75，经 uint8）；反向：恒等（直通）。"""
    arr = (x.detach()[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()
    b = io.BytesIO(); Image.fromarray(arr).save(b, "JPEG", quality=75); b.seek(0)
    y = torch.from_numpy(np.asarray(Image.open(b).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to(x.device)
    return x + (y - x.detach())


def t_shift(x, s=7):
    H, W = x.shape[-2:]
    return F.pad(x[..., s:, s:], (0, s, 0, s))


def t_rescale(x):
    H, W = x.shape[-2:]
    y = F.interpolate(x, size=(int(H * .75), int(W * .75)), mode="bicubic", align_corners=False, antialias=True)
    return F.interpolate(y, size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)


def t_blur(x, sigma=1.0):
    r = 3
    k = torch.exp(-(torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2) / (2 * sigma ** 2)); k = k / k.sum()
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1); ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    y = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), kx, groups=c)
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), ky, groups=c)


FNS = {"none": lambda x: x, "jpeg75": t_jpeg, "shift7": t_shift, "rescale075": t_rescale, "blur1": t_blur}


def eot(scene, rng):
    return FNS[TF_NAMES[int(rng.integers(len(TF_NAMES)))]](scene)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=71)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--max-side", type=int, default=812)
    ap.add_argument("--mem-frac", type=float, default=0.92)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    run_dir = root / "results/raw" / (f"ed2adaptive__qwen2vl__n{args.n}" + ("__smoke" if args.smoke else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    jl = run_dir / "per_image.jsonl"
    done = {json.loads(l)["image"] for l in jl.read_text(encoding="utf-8").splitlines() if l.strip()} if jl.exists() else set()
    cfg = yaml.safe_load((root / "code/configs/paths.yaml").read_text(encoding="utf-8"))
    base = Path(cfg["data_root"]) / "DIOR-RSVG"
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    model, proc, info = load_qwen(Path(cfg["model_root"]) / cfg["models"]["Qwen2-VL-7B-Instruct"]["path"], torch.bfloat16)
    mp = args.max_side * args.max_side
    pr, pipe = Prompter(model, proc, mp), QwenPipe("cuda", mp)
    if not (run_dir / "meta.json").exists():
        (run_dir / "meta.json").write_text(json.dumps(
            {"kind": "e_d2", "is_synthetic": False, "args": vars(args), "load": info, "sources": [F2_DIR, D1_DIR],
             "eot_transforms": TF_NAMES, "started": datetime.now(timezone.utc).isoformat(),
             "notes": ["样本 = E-D1 的 50 个 (图, o, d)；v.clean 与 v.full_eps4 复制自 E-D1",
                       "jpeg75 用直通估计；shift7/rescale0.75/blur1 为可微实现，近似而非与 PIL 逐像素一致"]},
            indent=2, ensure_ascii=False), encoding="utf-8")
    d1 = {json.loads(l)["image"]: json.loads(l) for l in (root / D1_DIR / "per_image.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    recs = [json.loads(l) for l in (root / F2_DIR / "per_image.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][: args.n]
    t0 = time.time()
    for k, r in enumerate(recs):
        nm = r["image"]
        if nm in done or nm not in d1:
            continue
        try:
            img = Image.open(base / "JPEGImages" / nm).convert("RGB")
            W, H = img.size
            objs = load_objs(base / "Annotations" / f"{Path(nm).stem}.xml")
            S = f2.build_sample(pr, img, objs, np.random.default_rng(args.seed * 100000 + k), True, force=(r["o"], r["d"]))
            if S is None:
                log(f"[ed2] skip {nm}: build_sample None"); continue
            scene0 = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
            ts = time.time()
            adv, hist = f2.attack(pr, pipe, scene0, S, "full", args.eps / 255, args.alpha / 255, 3 if args.smoke else args.steps,
                                  W, H, np.random.default_rng(args.seed * 7 + k), None, 0.0, args.smoke, tf=eot)
            sec = round(time.time() - ts, 1)
            with torch.no_grad():
                a = analyze(pr, to_pil(adv), r)
            rec = {"image": nm, "v": {"clean": d1[nm]["v"]["clean"], "full_eps4": d1[nm]["v"]["full_eps4"], "adaptive_eps4": a},
                   "attack_s": sec, "loss_hist": hist}
            if args.smoke:
                log(json.dumps(rec, ensure_ascii=False)[:2500]); break
            with jl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log(f"[{k+1}/{len(recs)}] {nm} adaptive: hij={a['iou_d'] >= .5:d} stab={a['stab']:.2f} incon={a['incon']:.2f} | "
                f"nonadaptive stab={d1[nm]['v']['full_eps4']['stab']:.2f} clean stab={d1[nm]['v']['clean']['stab']:.2f} {sec}s total {time.time()-t0:.0f}s")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); log(f"[ed2] OOM {nm}\n{traceback.format_exc()[-1200:]}")
        except Exception as e:
            log(f"[ed2] ERR {nm}: {e}\n{traceback.format_exc()[-1500:]}")
            if args.smoke:
                raise
    log("[ed2] finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
