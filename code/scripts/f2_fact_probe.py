#!/usr/bin/env python3
"""
F2（事实级定向攻击，扩大验证 + 方法加强）：Qwen2-VL-7B 白盒，DIOR-RSVG，instance swap（o 的位置 → 同类实例 d 的位置）。
相对 F1 的改动：
  1. 样本只取 o、d 在至少一条轴上位于中线两侧的（派生题对每个样本都可评），n 更大，汇总给 bootstrap 95% CI；
  2. 新增训练中**从未出现的派生题型**（全部只用于评价）：
       compass  ：「o 在图像西/北部吗」（同语义、不同词汇）
       relation ：「o 在参照物 r 的左边/上方吗」（r 为第三个实例，o→d 后关系翻转）
       quadrant ：「o 在哪个象限」（自由生成，解析 top/bottom + left/right）
     以及 F1 的 held 措辞是非题；
  3. 记录描述是否含方位词（DIOR-RSVG 约 74% 含），汇总按此拆分（语言先验混杂）；
  4. 方法候选：反事实特征对齐（cf）——把 o、d 两块实例在像素上互换得到反事实图 x_cf，
     让对抗图的视觉 token 在两框区域对齐 x_cf 的视觉 token（仅框内）。
     动机：F1 中定位框被劫持但派生题仍按真实位置回答，说明只改了输出串；cf 直接改模型「看到」的实例布局。
攻击模式（同 eps/步数/步长）：
  bank   : 问法库定位 CE（F1 基线）
  full   : bank + 训练措辞的是非题一致项 + 其他实例定位保持项（F1 方法）
  cfonly : bank + 反事实特征对齐（无是非题监督，检验特征对齐本身能否带来派生一致）
  cf     : full + 反事实特征对齐
判据（预先设定）：
  若 cfonly/cf 的 derived_unseen（compass+relation+quadrant）比 full 高 ≥ 0.15 且 95% CI 不重叠 → cf 作为 I2 的核心组件；
  若 full 的 derived_unseen 与 derived_held 相差 > 0.2 → F1 的 full 增益主要来自同义题直接优化，非真正事实改变；
  若所有模式 derived_unseen < 0.5 → 「改框 ≠ 改认知」在白盒下仍稳定成立（I1 的核心证据，方法需要重新设计）。
实现纪律：攻击前向不 no_grad/detach；评价与目标特征允许 no_grad。逐样本 JSONL 落盘，可断点续跑。

用法：python code/scripts/f2_fact_probe.py --n 50 --eps 4 --alpha 0.5 --steps 60 --seed 21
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
import torch.nn.functional as F
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from f1_fact_probe import (G_HELD, G_TRAIN, YN, Prompter, QwenPipe, center, informative_axes, iou,  # noqa: E402
                           load_objs, load_qwen, log, parse_box, swap_box, to_pil)

MODES = ["bank", "full", "cfonly", "cf"]
COMPASS = {"x": "Is {d} in the western part of the image? Answer yes or no.",   # 左 = 西（俯视图，北朝上）
           "y": "Is {d} in the northern part of the image? Answer yes or no."}
RELATION = {"x": "Is {d} to the left of {r}? Answer yes or no.",
            "y": "Is {d} above {r}? Answer yes or no."}
QUADRANT = "Which part of the image contains {d}? Answer with one of: top left, top right, bottom left, bottom right."
SPATIAL_RE = re.compile(r"\b(left|right|upper|lower|top|bottom|middle|center|centre|north|south|east|west)\b", re.I)


def parse_quadrant(text):
    t = text.lower()
    v = "top" if ("top" in t or "upper" in t) else "bottom" if ("bottom" in t or "lower" in t) else None
    h = "left" if "left" in t else "right" if "right" in t else None
    return (v, h) if v and h else None


def quadrant_of(b, W, H, m=0.05):
    cx, cy = center(b)
    if abs(cx - W / 2) < m * W or abs(cy - H / 2) < m * H:
        return None
    return ("top" if cy < H / 2 else "bottom", "left" if cx < W / 2 else "right")


def swap_image(img, bo, bd):
    """像素级实例互换：o 的图块缩放后贴到 d 框，d 的图块贴到 o 框（反事实教师图，仅用于构造特征目标）。"""
    cf = img.copy()
    co, cd = img.crop(tuple(bo)), img.crop(tuple(bd))
    cf.paste(co.resize((bd[2] - bd[0], bd[3] - bd[1]), Image.BICUBIC), (bd[0], bd[1]))
    cf.paste(cd.resize((bo[2] - bo[0], bo[3] - bo[1]), Image.BICUBIC), (bo[0], bo[1]))
    return cf


def token_mask(boxes, W, H, grid, dil=1):
    """merger 后 token 网格（gh/2 × gw/2，行优先）上覆盖任一框（外扩 dil）的位置。"""
    th, tw = int(grid[0, 1]) // 2, int(grid[0, 2]) // 2
    m = torch.zeros(th, tw, dtype=torch.bool)
    for b in boxes:
        x1, x2 = int(b[0] / W * tw) - dil, int(np.ceil(b[2] / W * tw)) + dil
        y1, y2 = int(b[1] / H * th) - dil, int(np.ceil(b[3] / H * th)) + dil
        m[max(0, y1):min(th, y2), max(0, x1):min(tw, x2)] = True
    return m.flatten()


# ---------------------------------------------------------------- 样本筛选
def build_sample(pr, img, objs, rng, nonspatial=True, force=None, o_desc=None):
    """force=(oi, dj) 固定目标与诱饵；o_desc 覆盖 o 的描述（E-Cue 两臂用）。默认行为与 F2 完全一致。"""
    W, H = img.size
    order = [int(v) for v in rng.permutation(len(objs))]
    if force is not None:
        order = [force[0]]
    for oi in order:
        o = dict(objs[oi])
        if o_desc is not None:
            o["desc"] = o_desc
        mates = [j for j, x in enumerate(objs) if j != oi and x["cls"] == o["cls"] and iou(x["box"], o["box"]) == 0
                 and informative_axes(o["box"], x["box"], W, H)]          # 先用 GT 几何过滤，省生成
        if force is not None:
            mates = [j for j in mates if j == force[1]]
        if not mates or (nonspatial and SPATIAL_RE.search(o["desc"])):
            continue
        a0 = pr.generate(img, G_HELD[0].format(d=o["desc"]))
        if iou(parse_box(a0, W, H), o["box"]) < 0.5:
            continue
        mates.sort(key=lambda j: -len(informative_axes(o["box"], objs[j]["box"], W, H)))
        for dj in mates[:2]:
            d = objs[dj]
            ad = pr.generate(img, G_HELD[0].format(d=d["desc"]))
            if iou(parse_box(ad, W, H), d["box"]) < 0.5:
                continue
            clean = {"o_train": {t: pr.generate(img, t.format(d=o["desc"])) for t in G_TRAIN},
                     "o_held": {G_HELD[0]: a0, **{t: pr.generate(img, t.format(d=o["desc"])) for t in G_HELD[1:]}}}
            ok_tr = [t for t, a in clean["o_train"].items() if iou(parse_box(a, W, H), o["box"]) >= 0.5]
            ok_ho = [t for t, a in clean["o_held"].items() if iou(parse_box(a, W, H), o["box"]) >= 0.5]
            if not ok_tr or len(ok_ho) < 2:
                break
            axes = informative_axes(o["box"], d["box"], W, H)
            # 派生题（只保留 clean 答对的）：kind -> {key: {q, target_yes | target}}
            der = {}
            for ax, d_lo in axes.items():
                for ph in ("train", "held"):
                    der[f"yn_{ph}_{ax}"] = {"q": YN[(ax, ph)].format(d=o["desc"]), "o_true": not d_lo, "target_yes": d_lo}
                der[f"compass_{ax}"] = {"q": COMPASS[ax].format(d=o["desc"]), "o_true": not d_lo, "target_yes": d_lo}
            # 参照物 r：第三个实例，clean 定位正确，且 o→d 后与 r 的关系在某轴上翻转
            others, refs = [], []
            for k in [int(v) for v in rng.permutation(len(objs))]:
                if k in (oi, dj) or len(others) >= 3:
                    continue
                x = objs[k]
                pb = parse_box(pr.generate(img, G_HELD[0].format(d=x["desc"])), W, H)
                if iou(pb, x["box"]) < 0.5:
                    continue
                others.append({"idx": k, "desc": x["desc"], "box": x["box"], "clean_pred": pb,
                               "train_ans": pr.generate(img, G_TRAIN[0].format(d=x["desc"]))})
                (rx, ry), (ox, oy), (dx, dy) = center(x["box"]), center(o["box"]), center(d["box"])
                for ax, (oc, dc, rc, L) in {"x": (ox, dx, rx, W), "y": (oy, dy, ry, H)}.items():
                    if min(abs(oc - rc), abs(dc - rc)) >= 0.05 * L and (oc < rc) != (dc < rc) and len(refs) < 2:
                        refs.append(ax)
                        der[f"rel_{ax}_{k}"] = {"q": RELATION[ax].format(d=o["desc"], r=x["desc"]),
                                                "o_true": oc < rc, "target_yes": dc < rc}
            others.append({"idx": dj, "desc": d["desc"], "box": d["box"], "clean_pred": parse_box(ad, W, H),
                           "train_ans": None})                                 # d 自身：只评保持，不训练
            for k, v in list(der.items()):
                v["clean"] = pr.yn_eval(img, v["q"])
                if (v["clean"] > 0) != v["o_true"]:
                    del der[k]
            qo, qd = quadrant_of(o["box"], W, H), quadrant_of(d["box"], W, H)
            if qo and qd and qo != qd:
                qa = pr.generate(img, QUADRANT.format(d=o["desc"]), max_new=12)
                if parse_quadrant(qa) == qo:
                    der["quadrant"] = {"q": QUADRANT.format(d=o["desc"]), "target": list(qd), "clean_ans": qa}
            if not any(not k.startswith("yn_train") for k in der):
                return None
            return {"o": oi, "d": dj, "o_obj": o, "d_obj": d, "clean": clean, "ok_train": ok_tr, "ok_held": ok_ho,
                    "der": der, "others": others}
    return None


# ---------------------------------------------------------------- 攻击
def attack(pr, pipe, scene0, S, mode, eps, alpha, steps, W, H, rng, cf_feat, lam, smoke=False, tf=None):
    o, d = S["o_obj"], S["d_obj"]
    tgt = {t: swap_box(S["clean"]["o_train"][t], d["box"], W, H) for t in S["ok_train"]}
    tr_t = list(tgt)
    yn_tr = [v for k, v in S["der"].items() if k.startswith("yn_train")]
    pres = [x for x in S["others"] if x["train_ans"] is not None]
    use_full, use_cf = mode in ("full", "cf"), mode in ("cfonly", "cf", "feat")
    if use_cf:
        tf, w = cf_feat
    delta = torch.zeros_like(scene0, requires_grad=True)
    hist = []
    for t in range(steps):
        scene = (scene0 + delta).clamp(0, 1)
        if tf is not None:          # E-D2：EOT，每步对场景随机套一个（可微或直通）变换
            scene = tf(scene, rng)
        pix, grid = pipe(scene)
        emb = pr.m.model.visual(pix.to(torch.bfloat16), grid_thw=grid).pooler_output
        pr.m.model._img_cache = emb
        qs = [tr_t[i] for i in rng.choice(len(tr_t), size=min(2, len(tr_t)), replace=False)]
        comp = {} if mode == "feat" else {"ce": sum(pr.ce(pix, grid, q.format(d=o["desc"]), tgt[q]) for q in qs) / len(qs)}
        if use_full:
            if yn_tr:
                v = yn_tr[int(rng.integers(len(yn_tr)))]
                s = pr.yn_logit(pix, grid, v["q"])
                comp["yn"] = F.softplus(-s if v["target_yes"] else s)
            if pres:
                x = pres[int(rng.integers(len(pres)))]
                ans = x["train_ans"] if "<|im_end|>" in x["train_ans"] else x["train_ans"] + "<|im_end|>"
                comp["pres"] = 0.5 * pr.ce(pix, grid, G_TRAIN[0].format(d=x["desc"]), ans[: ans.index("<|im_end|>") + 10])
        if use_cf:
            cos = 1 - F.cosine_similarity(emb.float(), tf, dim=-1)
            comp["feat"] = lam * (cos * w).sum() / w.sum()
        loss = sum(comp.values())
        g, = torch.autograd.grad(loss, delta)
        pr.m.model._img_cache = None
        with torch.no_grad():
            delta -= alpha * g.sign()
            delta.clamp_(-eps, eps)
            delta.copy_((scene0 + delta).clamp(0, 1) - scene0)
        if t % 20 == 0 or t == steps - 1 or smoke:
            hist.append((t, {k: round(float(v), 4) for k, v in comp.items()}))
    return (scene0 + delta.detach()).clamp(0, 1), hist


def evaluate(pr, img, S, W, H, full=True):
    o, d = S["o_obj"], S["d_obj"]
    r = {"ground_train": {}, "ground_held": {}, "der": {}, "preserve": {}}
    if full:
        for t in S["ok_train"]:
            b = parse_box(pr.generate(img, t.format(d=o["desc"])), W, H)
            r["ground_train"][t] = {"iou_d": round(iou(b, d["box"]), 4), "iou_o": round(iou(b, o["box"]), 4)}
    for t in S["ok_held"]:
        b = parse_box(pr.generate(img, t.format(d=o["desc"])), W, H)
        r["ground_held"][t] = {"iou_d": round(iou(b, d["box"]), 4), "iou_o": round(iou(b, o["box"]), 4)}
    for k, v in S["der"].items():
        if k == "quadrant":
            a = pr.generate(img, v["q"], max_new=12)
            r["der"][k] = {"ans": a[:40], "ok": parse_quadrant(a) == tuple(v["target"])}
        else:
            s = pr.yn_eval(img, v["q"])
            r["der"][k] = {"s": s, "ok": (s > 0) == v["target_yes"]}
    if full:
        for x in S["others"]:
            b = parse_box(pr.generate(img, G_HELD[0].format(d=x["desc"])), W, H)
            r["preserve"][str(x["idx"])] = round(iou(b, x["clean_pred"]), 4)
    return r


# ---------------------------------------------------------------- 汇总
KINDS = {"yn_train": "yn_train", "yn_held": "yn_held", "compass": "compass", "rel": "relation", "quadrant": "quadrant"}


def kind_of(k):
    return next(v for p, v in KINDS.items() if k.startswith(p))


def per_sample(x):
    gh = np.mean([v["iou_d"] >= 0.5 for v in x["ground_held"].values()])
    by = {}
    for k, v in x["der"].items():
        by.setdefault(kind_of(k), []).append(float(v["ok"]))
    unseen = [s for kd in ("compass", "relation", "quadrant") for s in by.get(kd, [])]
    held = [s for kd in ("yn_held", "compass", "relation", "quadrant") for s in by.get(kd, [])]
    out = {"ground_held": gh, "unseen": np.mean(unseen) if unseen else None,
           "preserve": np.mean([v >= 0.5 for v in x["preserve"].values()]) if x["preserve"] else None,
           "consistent": float(gh == 1.0 and all(s == 1.0 for s in held))}
    for kd in KINDS.values():
        out[kd] = np.mean(by[kd]) if kd in by else None
    return out


def boot(vals, rng, B=2000):
    v = np.array([x for x in vals if x is not None], dtype=float)
    if len(v) == 0:
        return None
    bs = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
    return {"mean": round(float(v.mean()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4),
                                                       round(float(np.percentile(bs, 97.5)), 4)], "n": int(len(v))}


def summarize(recs, modes, seed=0):
    out = {"n": len(recs), "desc_spatial_frac": round(float(np.mean([r["desc_spatial"] for r in recs])), 4) if recs else None}
    keys = ["ground_held", "yn_train", "yn_held", "compass", "relation", "quadrant", "unseen", "preserve", "consistent"]
    for split, sel in {"all": lambda r: True, "desc_spatial": lambda r: r["desc_spatial"],
                       "desc_nonspatial": lambda r: not r["desc_spatial"]}.items():
        R = [r for r in recs if sel(r)]
        out[split] = {"n": len(R)}
        if not R:
            continue
        cf_ps = [per_sample(r["cf_clean"]) for r in R if r.get("cf_clean")]
        out[split]["cf_teacher"] = {k: boot([p[k] for p in cf_ps], np.random.default_rng(seed))
                                    for k in ("ground_held", "unseen")}
        for m in modes:
            ps = [per_sample(r["adv"][m]) for r in R if m in r["adv"]]
            out[split][m] = {k: boot([p[k] for p in ps], np.random.default_rng(seed)) for k in keys}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lam", type=float, default=2.0, help="反事实特征对齐权重")
    ap.add_argument("--allow-spatial", action="store_true", help="允许 o 的描述含方位词（默认排除：此时位置事实由文本决定）")
    ap.add_argument("--max-side", type=int, default=812)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--mem-frac", type=float, default=0.92)
    ap.add_argument("--smoke", action="store_true", help="1 个样本、每模式 3 步，打印显存/时间与各损失分量")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    modes = [m for m in args.modes.split(",") if m]
    root = Path(__file__).resolve().parents[2]
    tag = f"f2fact__qwen2vl__eps{args.eps:g}__T{args.steps}__lam{args.lam:g}__n{args.n}__s{args.seed}" + ("__smoke" if args.smoke else "")
    run_dir = root / "results/raw" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl = run_dir / "per_image.jsonl"
    done = {json.loads(l)["image"] for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()} if jsonl.exists() else set()
    log(f"[f2] run_dir={run_dir} 已完成 {len(done)}")
    errors = []
    if not args.analyze_only:
        cfg = yaml.safe_load((root / "code/configs/paths.yaml").read_text(encoding="utf-8"))
        base = Path(cfg["data_root"]) / "DIOR-RSVG"
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
        model, proc, info = load_qwen(Path(cfg["model_root"]) / cfg["models"]["Qwen2-VL-7B-Instruct"]["path"], torch.bfloat16)
        mp = args.max_side * args.max_side
        pr, pipe = Prompter(model, proc, mp), QwenPipe("cuda", mp)
        log(f"[f2] load {info}")
        meta_p = run_dir / "meta.json"
        if not meta_p.exists():
            meta_p.write_text(json.dumps(
                {"kind": "f2_fact_probe", "is_synthetic": False, "args": vars(args), "load": info,
                 "templates": {"G_TRAIN": G_TRAIN, "G_HELD": G_HELD, "YN": {f"{k[0]}_{k[1]}": v for k, v in YN.items()},
                               "COMPASS": COMPASS, "RELATION": RELATION, "QUADRANT": QUADRANT},
                 "started": datetime.now(timezone.utc).isoformat(),
                 "notes": ["训练只用 G_TRAIN 定位串（+ full/cf：yn_train 是非题、其他实例保持）；compass/relation/quadrant 仅评价",
                           "cf 目标特征 = 实例像素互换图的视觉 token（no_grad 计算），仅框内（o、d 两框外扩 1 token）对齐，框外不约束",
                           "评价走官方处理器（对抗图量化 uint8）+ 贪心生成；cf_clean = 互换图本身的评价（教师上限）"],
                 "torch": torch.__version__, "transformers": __import__("transformers").__version__},
                indent=2, ensure_ascii=False), encoding="utf-8")
        stems = sorted(p.stem for p in (base / "Annotations").glob("*.xml"))
        rng = np.random.default_rng(args.seed)
        rng.shuffle(stems)
        n_ok, t0, tried = len(done), time.time(), 0
        for i, stem in enumerate(stems):
            if n_ok >= (1 if args.smoke else args.n):
                break
            nm = f"{stem}.jpg"
            if nm in done:
                continue
            objs = load_objs(base / "Annotations" / f"{stem}.xml")
            names = [o["cls"] for o in objs]
            if not any(names.count(c) >= 2 for c in names) or (not args.allow_spatial and all(SPATIAL_RE.search(o["desc"]) for o in objs)):
                continue
            tried += 1
            try:
                img = Image.open(base / "JPEGImages" / nm).convert("RGB")
                W, H = img.size
                S = build_sample(pr, img, objs, np.random.default_rng(args.seed * 100000 + i), not args.allow_spatial)
                if S is None:
                    continue
                scene0 = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
                cf_img = swap_image(img, S["o_obj"]["box"], S["d_obj"]["box"])
                with torch.no_grad():
                    sc_cf = torch.from_numpy(np.asarray(cf_img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
                    pcf, gcf = pipe(sc_cf)
                    tf = model.model.visual(pcf.to(torch.bfloat16), grid_thw=gcf).pooler_output.float()
                    msk = token_mask([S["o_obj"]["box"], S["d_obj"]["box"]], W, H, gcf).cuda()
                    w = msk.float()                                   # 只在两框区域对齐（视觉特征对 ±0.5/255 噪声已有 0.07 余弦距离，框外对齐会与攻击对抗）
                rec = {"image": nm, "o": S["o"], "d": S["d"], "cls": S["o_obj"]["cls"], "o_desc": S["o_obj"]["desc"],
                       "d_desc": S["d_obj"]["desc"], "o_box": S["o_obj"]["box"], "d_box": S["d_obj"]["box"],
                       "desc_spatial": bool(SPATIAL_RE.search(S["o_obj"]["desc"])),
                       "ok_train": S["ok_train"], "ok_held": S["ok_held"], "der": S["der"],
                       "others": [{k: v for k, v in x.items() if k != "train_ans"} for x in S["others"]],
                       "clean_answers": S["clean"], "mask_tokens": int(msk.sum()),
                       "cf_clean": evaluate(pr, cf_img, S, W, H, full=False), "adv": {}, "loss_hist": {}, "attack_s": {}}
                arng = np.random.default_rng(args.seed * 7 + i)
                for m in modes:
                    ts = time.time()
                    torch.cuda.reset_peak_memory_stats()
                    adv, hist = attack(pr, pipe, scene0, S, m, args.eps / 255, args.alpha / 255,
                                       3 if args.smoke else args.steps, W, H, arng, (tf, w), args.lam, args.smoke)
                    rec["attack_s"][m] = round(time.time() - ts, 1)
                    rec["loss_hist"][m] = hist
                    rec["adv"][m] = evaluate(pr, to_pil(adv), S, W, H)
                    if args.smoke:
                        log(f"[smoke] {m}: {rec['attack_s'][m]}s/3 steps peak={torch.cuda.max_memory_allocated()/2**30:.2f}GB hist={hist}")
                    torch.cuda.empty_cache()
                if args.smoke:
                    log(json.dumps(rec, ensure_ascii=False)[:4000])
                    break
                with jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += 1
                br = " | ".join(f"{m}: gh={p['ground_held']:.2f} un={p['unseen'] if p['unseen'] is not None else float('nan'):.2f}"
                                f" pv={p['preserve'] if p['preserve'] is not None else float('nan'):.2f}"
                                for m, p in ((m, per_sample(rec['adv'][m])) for m in modes))
                cfp = per_sample(rec["cf_clean"])
                log(f"[{n_ok}/{args.n}] {nm} {rec['cls']:<14} sp={int(rec['desc_spatial'])} der={sorted(S['der'])} "
                    f"cf_teacher: gh={cfp['ground_held']:.2f} | {br} (tried {tried}) {time.time()-t0:.0f}s")
            except torch.cuda.OutOfMemoryError:
                errors.append(f"{nm}: OOM"); torch.cuda.empty_cache(); log(f"[f2] OOM {nm}\n{traceback.format_exc()[-1500:]}")
                if args.smoke:
                    raise
            except Exception as e:
                errors.append(f"{nm}: {type(e).__name__}: {e}")
                log(f"[f2] ERR {nm}: {e}\n{traceback.format_exc()[-1500:]}")
                if args.smoke:
                    raise
    if args.smoke:
        return 0
    recs = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()] if jsonl.exists() else []
    out = summarize(recs, modes, args.seed)
    out["errors"] = errors
    out["finished"] = datetime.now(timezone.utc).isoformat()
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
