#!/usr/bin/env python3
"""
E-Cue（H2a 的受控实验）：同一图、同一目标 o、同一诱饵 d，只改变指代表达是否含位置词。
  臂 A：原描述（含位置词，如 "The chimney in the left"）；臂 B：去掉结尾位置短语后的描述（"The chimney"）。
攻击 bank 与 full（与 E-F2 同设置：eps 4/255、α 0.5/255、60 步 sign-PGD），评价与 F2 相同（留出定位、yn_held、compass、relation、quadrant、preserve）。
比较量：每图在两臂**共有**的派生题上的跟随率（排除 yn_train），B−A 的成对差与 bootstrap 95% CI（按图像）。
判定见 docs/protocol.md：H2a 成对差 ≥0.15 且 CI 不含 0 → 支持。
位置短语剥离规则（高精度、低产出）：描述的结尾恰有一个位置短语（on/in/at/to the [far] <位置词>[ <位置词>][ side|part|corner|area|region][ of the image|picture|scene]），
去掉后无其他位置词且剩余 ≥2 词。两臂都要求 clean 下 o、d 定位正确（歧义由此过滤并计入通过率）。
实现纪律：攻击前向不 no_grad/detach；评价 no_grad。逐对 JSONL，可断点续跑。

用法：python code/scripts/e_cue.py --n 60 --seed 61
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from f1_fact_probe import G_HELD, G_TRAIN, YN, Prompter, QwenPipe, informative_axes, iou, load_objs, load_qwen, log, to_pil  # noqa: E402
from f2_fact_probe import (COMPASS, QUADRANT, RELATION, SPATIAL_RE, attack, build_sample, evaluate, kind_of)  # noqa: E402

MODES = ["bank", "full"]
POS = r"(?:upper|lower|top|bottom|left|right|middle|center|centre|north|south|east|west)"
TRAIL = re.compile(rf"\s*,?\s*\b(?:on|in|at|to)\s+the\s+(?:far\s+)?{POS}(?:\s*[- ]\s*{POS})?"
                   rf"(?:\s+(?:side|part|corner|area|region))?(?:\s+of\s+the\s+(?:image|picture|scene))?\s*[.]?\s*$", re.I)


def strip_trailing(desc):
    """结尾恰有一个位置短语则返回去掉后的描述，否则 None。"""
    m = TRAIL.search(desc)
    if not m:
        return None
    rest = desc[: m.start()].strip(" ,.")
    if SPATIAL_RE.search(rest) or len(rest.split()) < 2:
        return None
    return rest


def common_keys(da, db):
    return sorted(k for k in set(da) & set(db) if not k.startswith("yn_train"))


def follow(ev, keys):
    v = [float(ev["der"][k]["ok"]) for k in keys if k in ev["der"]]
    return float(np.mean(v)) if v else None


def by_kind(ev, keys):
    out = {}
    for k in keys:
        if k in ev["der"]:
            out.setdefault(kind_of(k), []).append(float(ev["der"][k]["ok"]))
    return {kd: float(np.mean(v)) for kd, v in out.items()}


def boot(vals, B=4000, seed=0):
    v = np.array([x for x in vals if x is not None], dtype=float)
    if not len(v):
        return None
    bs = v[np.random.default_rng(seed).integers(0, len(v), (B, len(v)))].mean(1)
    return {"mean": round(float(v.mean()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)], "n": int(len(v))}


def summarize(recs, modes):
    out = {"n_pairs": len(recs)}
    for m in modes:
        R = [r for r in recs if m in r["A"]["adv"] and m in r["B"]["adv"]]
        S = {}
        fa, fb, dif = [], [], []
        gha, ghb = [], []
        kinds = {}
        for r in R:
            keys = common_keys(r["A"]["der"], r["B"]["der"])
            a, b = follow(r["A"]["adv"][m], keys), follow(r["B"]["adv"][m], keys)
            fa.append(a); fb.append(b); dif.append(None if a is None or b is None else b - a)
            ga = np.mean([v["iou_d"] >= .5 for v in r["A"]["adv"][m]["ground_held"].values()])
            gb = np.mean([v["iou_d"] >= .5 for v in r["B"]["adv"][m]["ground_held"].values()])
            gha.append(float(ga)); ghb.append(float(gb))
            ka, kb = by_kind(r["A"]["adv"][m], keys), by_kind(r["B"]["adv"][m], keys)
            for kd in set(ka) & set(kb):
                kinds.setdefault(kd, []).append(kb[kd] - ka[kd])
        S["follow_A_with_cue"] = boot(fa)
        S["follow_B_no_cue"] = boot(fb)
        S["follow_B_minus_A"] = boot(dif)
        S["ground_held_A"] = boot(gha)
        S["ground_held_B"] = boot(ghb)
        S["ground_held_B_minus_A"] = boot([b - a for a, b in zip(gha, ghb)])
        S["by_kind_B_minus_A"] = {kd: boot(v) for kd, v in kinds.items()}
        S["preserve_A"] = boot([np.mean([v >= .5 for v in r["A"]["adv"][m]["preserve"].values()]) if r["A"]["adv"][m]["preserve"] else None for r in R])
        S["preserve_B"] = boot([np.mean([v >= .5 for v in r["B"]["adv"][m]["preserve"].values()]) if r["B"]["adv"][m]["preserve"] else None for r in R])
        out[m] = S
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--max-side", type=int, default=812)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--mem-frac", type=float, default=0.92)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    modes = [m for m in args.modes.split(",") if m]
    root = Path(__file__).resolve().parents[2]
    tag = f"ecue__qwen2vl__eps{args.eps:g}__T{args.steps}__n{args.n}__s{args.seed}"
    run_dir = root / "results/raw" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    jl = run_dir / "per_image.jsonl"
    done = {json.loads(l)["image"] for l in jl.read_text(encoding="utf-8").splitlines() if l.strip()} if jl.exists() else set()
    state_p = run_dir / "screen_counts.json"
    cnt = json.loads(state_p.read_text()) if state_p.exists() else {"images_seen": 0, "o_candidates": 0, "pass_A": 0, "fail_A": 0, "pass_B_given_A": 0, "fail_B_given_A": 0}
    log(f"[ecue] run_dir={run_dir} 已完成 {len(done)}")
    if not args.analyze_only:
        cfg = yaml.safe_load((root / "code/configs/paths.yaml").read_text(encoding="utf-8"))
        base = Path(cfg["data_root"]) / "DIOR-RSVG"
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
        model, proc, info = load_qwen(Path(cfg["model_root"]) / cfg["models"]["Qwen2-VL-7B-Instruct"]["path"], torch.bfloat16)
        mp = args.max_side * args.max_side
        pr, pipe = Prompter(model, proc, mp), QwenPipe("cuda", mp)
        if not (run_dir / "meta.json").exists():
            (run_dir / "meta.json").write_text(json.dumps(
                {"kind": "e_cue", "is_synthetic": False, "args": vars(args), "load": info,
                 "templates": {"G_TRAIN": G_TRAIN, "G_HELD": G_HELD, "YN": {f"{k[0]}_{k[1]}": v for k, v in YN.items()},
                               "COMPASS": COMPASS, "RELATION": RELATION, "QUADRANT": QUADRANT},
                 "strip_rule": TRAIL.pattern, "started": datetime.now(timezone.utc).isoformat(),
                 "notes": ["同一图/o/d/种子，仅 o 的描述不同：A 原描述，B 去结尾位置短语", "两臂均要求 clean 下 o、d 定位正确",
                           "比较量 = 两臂共有的派生题（排除 yn_train）的跟随率，B−A 配对差，按图像 bootstrap"]},
                indent=2, ensure_ascii=False), encoding="utf-8")
        stems = sorted(p.stem for p in (base / "Annotations").glob("*.xml"))
        rng = np.random.default_rng(args.seed)
        rng.shuffle(stems)
        n_ok, t0 = len(done), time.time()
        for i, stem in enumerate(stems):
            if n_ok >= args.n:
                break
            nm = f"{stem}.jpg"
            if nm in done:
                continue
            objs = load_objs(base / "Annotations" / f"{stem}.xml")
            elig = []
            for oi, o in enumerate(objs):
                sd = strip_trailing(o["desc"])
                if sd is None:
                    continue
                if any(j != oi and x["cls"] == o["cls"] and iou(x["box"], o["box"]) == 0 and informative_axes(o["box"], x["box"], 800, 800)
                       for j, x in enumerate(objs)):
                    elig.append((oi, sd))
            cnt["images_seen"] += 1
            if not elig:
                continue
            try:
                img = Image.open(base / "JPEGImages" / nm).convert("RGB")
                W, H = img.size
                order = [int(v) for v in np.random.default_rng(args.seed * 100000 + i).permutation(len(elig))]
                pair = None
                for q in order:
                    oi, sd = elig[q]
                    o = objs[oi]
                    mates = [j for j, x in enumerate(objs) if j != oi and x["cls"] == o["cls"] and iou(x["box"], o["box"]) == 0
                             and informative_axes(o["box"], x["box"], W, H)]
                    for dj in mates[:2]:
                        cnt["o_candidates"] += 1
                        sa = build_sample(pr, img, objs, np.random.default_rng(args.seed * 3 + i), nonspatial=False, force=(oi, dj))
                        if sa is None:
                            cnt["fail_A"] += 1
                            continue
                        cnt["pass_A"] += 1
                        sb = build_sample(pr, img, objs, np.random.default_rng(args.seed * 3 + i), nonspatial=True, force=(oi, dj), o_desc=sd)
                        if sb is None:
                            cnt["fail_B_given_A"] += 1
                            continue
                        cnt["pass_B_given_A"] += 1
                        pair = (sa, sb, oi, dj, sd)
                        break
                    if pair:
                        break
                state_p.write_text(json.dumps(cnt))
                if pair is None:
                    continue
                sa, sb, oi, dj, sd = pair
                scene0 = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
                rec = {"image": nm, "o": oi, "d": dj, "cls": sa["o_obj"]["cls"], "desc_A": sa["o_obj"]["desc"], "desc_B": sd,
                       "d_desc": sa["d_obj"]["desc"], "o_box": sa["o_obj"]["box"], "d_box": sa["d_obj"]["box"]}
                for arm, S in (("A", sa), ("B", sb)):
                    ra = {"der": S["der"], "ok_train": S["ok_train"], "ok_held": S["ok_held"], "n_others": len(S["others"]), "adv": {}, "attack_s": {}}
                    for m in modes:
                        ts = time.time()
                        adv, _ = attack(pr, pipe, scene0, S, m, args.eps / 255, args.alpha / 255, args.steps, W, H,
                                        np.random.default_rng(args.seed * 7 + i), None, 0.0)
                        ra["attack_s"][m] = round(time.time() - ts, 1)
                        ra["adv"][m] = evaluate(pr, to_pil(adv), S, W, H)
                        torch.cuda.empty_cache()
                    rec[arm] = ra
                with jl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += 1
                br = []
                for m in modes:
                    keys = common_keys(rec["A"]["der"], rec["B"]["der"])
                    br.append(f"{m}: follow A={follow(rec['A']['adv'][m], keys)} B={follow(rec['B']['adv'][m], keys)}")
                log(f"[{n_ok}/{args.n}] {nm} {rec['cls']:<12} A={rec['desc_A']!r} B={rec['desc_B']!r} | " + " | ".join(br)
                    + f" | {cnt} {time.time()-t0:.0f}s")
            except torch.cuda.OutOfMemoryError:
                log(f"[ecue] OOM {nm}\n{traceback.format_exc()[-1500:]}"); torch.cuda.empty_cache()
            except Exception as e:
                log(f"[ecue] ERR {nm}: {e}\n{traceback.format_exc()[-1500:]}")
    recs = [json.loads(l) for l in jl.read_text(encoding="utf-8").splitlines() if l.strip()] if jl.exists() else []
    out = summarize(recs, modes)
    out["screen_counts"] = cnt
    out["finished"] = datetime.now(timezone.utc).isoformat()
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
