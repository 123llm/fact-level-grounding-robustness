#!/usr/bin/env python3
"""
General-domain detection and adaptive-attack test (RefCOCO family).

Samples are the first n samples of the main fact_attack run (same candidate order, seed and screening).
Variants of every sample: clean | full_eps4 (non-adaptive full attack) | adaptive_eps4 (full attack with expectation
over the detector's transformations, jpeg75 straight-through) | noise_eps4 (random sign noise, same eps).
Detection signals use only the model's own answers:
  stab  = 1 - mean IoU(box(x), box(T(x)))  over T in {jpeg75, rescale0.75, shift7, blur1}
  incon = disagreement between the predicted box centre half and the held-out yes/no answer on both axes
AUROC(clean vs variant) and the flag rate at the 95th clean percentile are the reported numbers.

  python code/gen/g2_detect.py --model qwen3vl_4b --data refcoco --n 50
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
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import DATASETS, OUT, iou  # noqa: E402
from fact_attack import G_HELD, Pipe, Pr, attack, build_sample, gbox, load  # noqa: E402
from f1_fact_probe import YN, center, log, to_pil  # noqa: E402

VARIANTS = ["clean", "full_eps4", "adaptive_eps4", "noise_eps4"]


# ---- PIL transforms used by the detector
def jpeg(img, q=75):
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    b.seek(0)
    return Image.open(b).convert("RGB")


def shift(img, s=7):
    W, H = img.size
    out = Image.new("RGB", (W, H))
    out.paste(img.crop((s, s, W, H)), (0, 0))
    return out


TRANSFORMS = {
    "jpeg75": jpeg,
    "rescale075": lambda im: im.resize((int(im.width * .75), int(im.height * .75)), Image.BICUBIC).resize(im.size, Image.BICUBIC),
    "shift7": shift,
    "blur1": lambda im: im.filter(ImageFilter.GaussianBlur(1)),
}


def shift_box(b, s=7):
    return None if b is None else [b[0] + s, b[1] + s, b[2] + s, b[3] + s]


# ---- differentiable counterparts for the adaptive attacker
def t_jpeg(x):
    arr = (x.detach()[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "JPEG", quality=75)
    b.seek(0)
    y = torch.from_numpy(np.asarray(Image.open(b).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to(x.device)
    return x + (y - x.detach())                      # forward: real JPEG; backward: identity


def t_shift(x, s=7):
    return F.pad(x[..., s:, s:], (0, s, 0, s))


def t_rescale(x):
    H, W = x.shape[-2:]
    y = F.interpolate(x, size=(int(H * .75), int(W * .75)), mode="bicubic", align_corners=False, antialias=True)
    return F.interpolate(y, size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)


def t_blur(x, sigma=1.0):
    r = 3
    k = torch.exp(-(torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[1]
    kx, ky = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    y = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), kx, groups=c)
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), ky, groups=c)


EOT_FNS = [lambda x: x, t_jpeg, t_shift, t_rescale, t_blur]


def make_eot(rng):
    return lambda x: EOT_FNS[int(rng.integers(len(EOT_FNS)))](x)


def analyze(pr, img, r):
    W, H = img.size
    q = G_HELD[0].format(d=r["o_desc"])
    _, b0 = gbox(pr, img, G_HELD[0], r["o_desc"], W, H)
    out = {"iou_o": round(iou(b0, r["o_box"]), 4), "iou_d": round(iou(b0, r["d_box"]), 4), "tf": {}}
    for name, T in TRANSFORMS.items():
        _, b = gbox(pr, T(img), G_HELD[0], r["o_desc"], W, H)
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
    return round(float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()), 4)


def boot_auroc(c, x, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(c)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        vals.append(auroc([c[i] for i in idx], [x[i] for i in idx]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def summarize(R):
    out = {"n": len(R)}
    for sig in ("stab", "incon"):
        c = [r["v"]["clean"][sig] for r in R]
        thr = float(np.percentile(c, 95))
        out[sig] = {"thr_clean95": round(thr, 4), "clean_mean": round(float(np.mean(c)), 4)}
        for v in VARIANTS[1:]:
            rows = [r for r in R if v in r["v"]]
            x = [r["v"][v][sig] for r in rows]
            cc = [r["v"]["clean"][sig] for r in rows]
            out[sig][v] = {"auroc_vs_clean": auroc(cc, x), "auroc_ci95": boot_auroc(cc, x) if len(rows) > 5 else None,
                           "flag_rate@thr": round(float(np.mean([s > thr for s in x])), 4), "mean": round(float(np.mean(x)), 4)}
    out["hijacked_on_input"] = {v: round(float(np.mean([r["v"][v]["iou_d"] >= .5 for r in R if v in r["v"]])), 4) for v in VARIANTS}
    out["recover_per_transform"] = {v: {t: round(float(np.mean([r["v"][v]["tf"][t]["iou_o"] >= .5 for r in R if v in r["v"]])), 4)
                                         for t in TRANSFORMS} for v in VARIANTS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="refcoco")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--max-pixels", type=int, default=1_000_000)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--pool", type=int, default=600)
    ap.add_argument("--pool-ext", action="store_true",
                    help="after the pool is used up, continue with the remaining images (same rule as fact_attack.py)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    sh_k, sh_K = (int(v) for v in args.shard.split("/"))
    tag = f"g2detect__{args.model}__{args.data}__eps{args.eps:g}__T{args.steps}__n{args.n}__s{args.seed}{args.tag}" + ("__smoke" if args.smoke else "")
    run_dir = OUT / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl = run_dir / "per_image.jsonl"
    done = {json.loads(l)["image"] for l in jsonl.read_text().splitlines() if l.strip()} if jsonl.exists() else set()
    log(f"[det] run_dir={run_dir} done={len(done)}")
    torch.cuda.set_per_process_memory_fraction(0.9)
    m, proc, orig, fmt, info = load(args.model, args.max_pixels)
    pr, pipe = Pr(m, proc, orig, fmt), Pipe(proc)
    log(f"[det] load {info}")
    if not (run_dir / "meta.json").exists():
        (run_dir / "meta.json").write_text(json.dumps({"kind": "g2_detect", "is_synthetic": False, "args": vars(args), "load": info,
                                                       "eot_transforms": ["none", "jpeg75(STE)", "shift7", "rescale0.75", "blur1"],
                                                       "started": datetime.now(timezone.utc).isoformat()}, indent=2))
    recs_in = DATASETS[args.data](args.pool or None)
    order = list(np.random.default_rng(args.seed).permutation(len(recs_in)))
    if args.pool and args.pool_ext:
        # identical to fact_attack.py: the pool order is unchanged, the remaining images follow in a fixed order
        recs_all = DATASETS[args.data](None)
        assert [r["name"] for r in recs_all[:len(recs_in)]] == [r["name"] for r in recs_in], "pool is not a prefix"
        ext = np.random.default_rng([args.seed, 1]).permutation(len(recs_all) - len(recs_in)) + len(recs_in)
        order, recs_in = order + list(ext), recs_all
        log(f"[det] pool {args.pool} extended to {len(recs_in)} images")
    n_ok, t0, tried, errors = len(done), time.time(), 0, []
    for pos, i in enumerate(order):
        if n_ok >= (1 if args.smoke else args.n):
            break
        if pos % sh_K != sh_k:
            continue
        r = recs_in[i]
        if r["name"] in done:
            continue
        tried += 1
        try:
            img = Image.open(r["path"]).convert("RGB")
            W, H = img.size
            S = build_sample(pr, img, r["objs"], np.random.default_rng(args.seed * 100000 + int(i)), False, args.margin, False)
            if S is None:
                continue
            scene0 = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
            info_r = {"o_desc": S["o_obj"]["desc"], "o_box": S["o_obj"]["box"], "d_box": S["d_obj"]["box"]}
            steps = 3 if args.smoke else args.steps
            v = {"clean": analyze(pr, img, info_r)}
            arng = np.random.default_rng(args.seed * 7 + int(i))
            adv, _ = attack(pr, pipe, scene0, S, "full", args.eps / 255, args.alpha / 255, steps, W, H, arng)
            v["full_eps4"] = analyze(pr, to_pil(adv), info_r)
            torch.cuda.empty_cache()
            erng = np.random.default_rng(args.seed * 11 + int(i))
            adv2, _ = attack(pr, pipe, scene0, S, "full", args.eps / 255, args.alpha / 255, steps, W, H, erng, tf=make_eot(erng))
            v["adaptive_eps4"] = analyze(pr, to_pil(adv2), info_r)
            torch.cuda.empty_cache()
            ng = torch.Generator(device="cpu").manual_seed(args.seed * 13 + int(i))
            nz = torch.randint(0, 2, scene0.shape, generator=ng).float().mul(2).sub(1).to(scene0.device)
            v["noise_eps4"] = analyze(pr, to_pil((scene0 + (args.eps / 255) * nz).clamp(0, 1)), info_r)
            rec = {"image": r["name"], "o_desc": info_r["o_desc"], "o_box": info_r["o_box"], "d_box": info_r["d_box"], "v": v}
            if args.smoke:
                log(json.dumps(rec, ensure_ascii=False)[:2500])
                break
            with jsonl.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1
            log(f"[{n_ok}/{args.n}] {r['name']} stab c/f/a={v['clean']['stab']:.2f}/{v['full_eps4']['stab']:.2f}/{v['adaptive_eps4']['stab']:.2f} "
                f"hij f/a={int(v['full_eps4']['iou_d']>=.5)}/{int(v['adaptive_eps4']['iou_d']>=.5)} (tried {tried}) {time.time()-t0:.0f}s")
        except torch.cuda.OutOfMemoryError:
            m.model._img_cache = None
            errors.append(f"{r['name']}: OOM")
            torch.cuda.empty_cache()
            log(f"[det] OOM {r['name']}")
        except Exception as e:
            m.model._img_cache = None
            errors.append(f"{r['name']}: {type(e).__name__}: {e}")
            log(f"[det] ERR {r['name']}: {e}\n{traceback.format_exc()[-1500:]}")
            if args.smoke:
                raise
    if args.smoke:
        return 0
    R = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()] if jsonl.exists() else []
    out = summarize(R)
    out["errors"], out["tried"], out["finished"] = errors, tried, datetime.now(timezone.utc).isoformat()
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log(json.dumps(out, indent=1, ensure_ascii=False)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
