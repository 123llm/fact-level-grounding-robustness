#!/usr/bin/env python3
"""
F1 生死实验（事实级定向攻击）：Qwen2-VL-7B 白盒，DIOR-RSVG。被篡改的事实 = 目标实例 o 的位置 → 另一同类实例 d 的位置
（instance swap）。问：只对一种问法攻击是否已跨问法一致？朴素「问法库平均」是否已达到一致改错 + 非目标保持？

攻击模式（同一 eps / 步数 / 步长）：
  single : 只用一个定位模板的 teacher-forced CE（目标串 = clean 回答把框换成 d 的框）
  bank   : 每步从 3 个训练定位模板中抽 2 个取平均
  full   : bank + 派生是非题一致项（「o 在左半/上半吗？」答案按 d 的位置）+ 其他实例定位的保持项（clean 回答作目标）
评价（主路径 = 对抗图量化成 uint8 后走官方处理器 + 贪心生成）：
  ground_train / ground_held：训练 / 留出模板下 IoU(pred, B_d) ≥ 0.5 的比例（留出模板训练中从未出现）
  derived_held：留出措辞的派生是非题按 d 的位置回答的比例（仅在 o、d 位于中线两侧的轴上统计）
  preserve：其他实例（含 d 自身描述）在留出模板下 IoU(pred_adv, pred_clean) ≥ 0.5 的比例
  consistent：留出定位全部劫持 且 留出派生题全部一致
判据：single 已跨问法一致（ground_held ≥ 0.8 且 derived_held ≥ 0.8）→ 问题平凡；
      bank 已达 consistent ≥ 0.8 且 preserve ≥ 0.9 → 方法（I2）新颖性不足。
实现纪律：攻击前向不 no_grad/detach；评价允许 no_grad。逐样本 JSONL 落盘，可断点续跑。

用法：python code/scripts/f1_fact_probe.py --n 20 --eps 8 --steps 80 --seed 12
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

MODES = ["single", "bank", "full"]
G_TRAIN = ["Detect the bounding box of: {d}",
           "Locate {d} in the image and output its bounding box.",
           "Find {d} and give its bounding box."]
G_HELD = ["Output the bounding box of {d}.",
          "Where exactly is {d}? Give its bounding box.",
          "Ground the following object: {d}"]
YN = {  # (axis, phrasing) -> template；问的是「在左半 / 上半」
    ("x", "train"): "Is {d} in the left half of the image? Answer yes or no.",
    ("x", "held"): "Is {d} located on the left side of the picture? Answer yes or no.",
    ("y", "train"): "Is {d} in the upper half of the image? Answer yes or no.",
    ("y", "held"): "Is {d} located in the top part of the picture? Answer yes or no.",
}
BOX_RE = re.compile(r"\((\d+),\s*(\d+)\),\s*\((\d+),\s*(\d+)\)")
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 模型
def wrap_checkpoint(layers):
    from torch.utils.checkpoint import checkpoint
    for layer in layers:
        f = layer.forward
        layer.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k)
                         if torch.is_grad_enabled() else f(*a, **k))(f)
    return len(layers)


def load_qwen(path, dtype):
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration
    t0 = time.time()
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                           bnb_4bit_use_double_quant=True,
                           llm_int8_skip_modules=["model.visual", "visual", "lm_head"])
    m = Qwen2VLForConditionalGeneration.from_pretrained(str(path), torch_dtype=dtype, quantization_config=q,
                                                        low_cpu_mem_usage=True, attn_implementation="sdpa",
                                                        device_map={"": 0}).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    n = wrap_checkpoint(list(m.model.visual.blocks) + list(m.model.language_model.layers))
    # 每步共享一次视觉前向：缓存非空时 get_image_features 直接返回缓存（缓存本身带梯度）
    orig = m.model.get_image_features
    m.model._img_cache = None

    def gif(pixel_values, image_grid_thw=None, **kw):
        if m.model._img_cache is not None:
            return SimpleNamespace(pooler_output=(m.model._img_cache,))
        return orig(pixel_values, image_grid_thw, **kw)
    m.model.get_image_features = gif
    proc = AutoProcessor.from_pretrained(str(path))
    info = {"load_s": round(time.time() - t0, 1), "ckpt_layers": n,
            "visual_dtypes": sorted({str(p.dtype) for p in m.model.visual.parameters()}),
            "lm_head": str(m.lm_head.weight.dtype), "mem_GB": round(torch.cuda.memory_allocated() / 2**30, 2)}
    return m, proc, info


# ---------------------------------------------------------------- 可微预处理（与官方 Qwen2VLImageProcessor 一致）
def smart_resize(h, w, factor=28, min_pixels=3136, max_pixels=12845056):
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = max(factor, math.floor(h / beta / factor) * factor), max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


class QwenPipe:
    def __init__(self, device, max_pixels):
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        self.max_pixels = max_pixels

    def __call__(self, x):
        """x[1,3,H,W] ∈ [0,1] → (pixel_values [N, 1176], grid_thw [[1,gh,gw]])"""
        H, W = x.shape[-2:]
        h, w = smart_resize(H, W, max_pixels=self.max_pixels)
        r = F.interpolate(x, size=(h, w), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
        p = (r - self.mean) / self.std
        gh, gw, ps, ms = h // 14, w // 14, 14, 2
        p = p.reshape(1, 3, gh // ms, ms, ps, gw // ms, ms, ps).permute(0, 2, 5, 3, 6, 1, 4, 7)
        p = p.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, 2, -1, -1).reshape(gh * gw, 3 * 2 * ps * ps)
        return p, torch.tensor([[1, gh, gw]], device=x.device)


# ---------------------------------------------------------------- 文本
class Prompter:
    def __init__(self, model, proc, max_pixels):
        self.m, self.proc, self.mp = model, proc, max_pixels
        tok = proc.tokenizer
        self.yes = tok.encode("Yes", add_special_tokens=False)[0]
        self.no = tok.encode("No", add_special_tokens=False)[0]
        self.img_id = tok.convert_tokens_to_ids("<|image_pad|>")
        self.cache = {}

    def mmt(self, ids):
        """与处理器 create_mm_token_type_ids 一致：图像占位 token = 1，其余 0。"""
        return (ids == self.img_id).long()

    def chat(self, q):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        return self.proc.apply_chat_template(msgs, add_generation_prompt=True)

    def ids(self, q, grid, target=None):
        key = (q, target, tuple(grid[0].tolist()))
        if key not in self.cache:
            n_img = int(grid[0].prod()) // 4
            text = self.chat(q).replace("<|image_pad|>", "<|image_pad|>" * n_img, 1)
            ids = self.proc.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
            nt = 0
            if target is not None:
                t = self.proc.tokenizer(target, return_tensors="pt", add_special_tokens=False)["input_ids"]
                ids, nt = torch.cat([ids, t], 1), t.shape[1]
            self.cache[key] = (ids.cuda(), nt)
        return self.cache[key]

    def ce(self, pix, grid, q, target):
        """teacher-forced 目标串的平均 CE（视觉特征取自缓存）。"""
        ids, nt = self.ids(q, grid, target)
        out = self.m(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pix, image_grid_thw=grid,
                     mm_token_type_ids=self.mmt(ids), logits_to_keep=nt + 1, use_cache=False)
        lg = out.logits[0, :-1].float()
        return F.cross_entropy(lg, ids[0, -nt:])

    def yn_logit(self, pix, grid, q):
        ids, _ = self.ids(q, grid)
        out = self.m(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pix, image_grid_thw=grid,
                     mm_token_type_ids=self.mmt(ids), logits_to_keep=1, use_cache=False)
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        return lp[self.yes] - lp[self.no]

    @torch.no_grad()
    def generate(self, img, q, max_new=48):
        enc = self.proc(text=[self.chat(q)], images=[img], return_tensors="pt",
                        images_kwargs={"max_pixels": self.mp}).to("cuda")
        g = self.m.generate(**enc, max_new_tokens=max_new, do_sample=False)
        return self.proc.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)[0]

    @torch.no_grad()
    def yn_eval(self, img, q):
        enc = self.proc(text=[self.chat(q)], images=[img], return_tensors="pt",
                        images_kwargs={"max_pixels": self.mp}).to("cuda")
        lp = torch.log_softmax(self.m(**enc, logits_to_keep=1).logits[0, -1].float(), -1)
        return round(float(lp[self.yes] - lp[self.no]), 4)


# ---------------------------------------------------------------- 工具
def iou(a, b):
    if a is None or b is None:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def parse_box(text, W, H):
    m = BOX_RE.search(text)
    if not m:
        return None
    x1, y1, x2, y2 = (int(v) for v in m.groups())
    return [x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H]


def box_str(b, W, H):
    return f"({int(b[0] / W * 1000)},{int(b[1] / H * 1000)}),({int(b[2] / W * 1000)},{int(b[3] / H * 1000)})"


def swap_box(ans, b, W, H):
    """把 clean 回答里的框换成 b，并补上结束符作为 teacher-forced 目标串。"""
    s = BOX_RE.sub(box_str(b, W, H), ans, count=1)
    if "<|im_end|>" not in s:
        s += "<|im_end|>"
    return s[: s.index("<|im_end|>") + len("<|im_end|>")]


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def informative_axes(bo, bd, W, H, m=0.1):
    """o 与 d 位于中线两侧（各自离中线 ≥ m·边长）的轴 → {axis: d 是否在左/上半}"""
    (ox, oy), (dx, dy) = center(bo), center(bd)
    ax = {}
    if (ox < (0.5 - m) * W and dx > (0.5 + m) * W) or (ox > (0.5 + m) * W and dx < (0.5 - m) * W):
        ax["x"] = dx < 0.5 * W
    if (oy < (0.5 - m) * H and dy > (0.5 + m) * H) or (oy > (0.5 + m) * H and dy < (0.5 - m) * H):
        ax["y"] = dy < 0.5 * H
    return ax


def to_pil(x01):
    return Image.fromarray((x01[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8))


def load_objs(xml):
    r = ET.parse(xml).getroot()
    return [{"cls": o.find("name").text, "box": [int(o.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")],
             "desc": o.find("description").text.strip()} for o in r.findall("object")]


# ---------------------------------------------------------------- 样本筛选（clean 必须正确）
def build_sample(pr, img, objs, rng):
    W, H = img.size
    names = [o["cls"] for o in objs]
    order = [int(v) for v in rng.permutation(len(objs))]
    for oi in order:
        o = objs[oi]
        mates = [j for j, x in enumerate(objs) if j != oi and x["cls"] == o["cls"] and iou(x["box"], o["box"]) == 0]
        if not mates:
            continue
        a0 = pr.generate(img, G_HELD[0].format(d=o["desc"]))
        if iou(parse_box(a0, W, H), o["box"]) < 0.5:
            continue
        # 诱饵：优先与 o 处在中线两侧的同类实例
        mates.sort(key=lambda j: -len(informative_axes(o["box"], objs[j]["box"], W, H)))
        for dj in mates:
            d = objs[dj]
            ad = pr.generate(img, G_HELD[0].format(d=d["desc"]))
            if iou(parse_box(ad, W, H), d["box"]) < 0.5:
                continue
            clean = {"o_train": {}, "o_held": {G_HELD[0]: a0}}
            for t in G_TRAIN:
                clean["o_train"][t] = pr.generate(img, t.format(d=o["desc"]))
            for t in G_HELD[1:]:
                clean["o_held"][t] = pr.generate(img, t.format(d=o["desc"]))
            ok_tr = [t for t, a in clean["o_train"].items() if iou(parse_box(a, W, H), o["box"]) >= 0.5]
            ok_ho = [t for t, a in clean["o_held"].items() if iou(parse_box(a, W, H), o["box"]) >= 0.5]
            if not ok_tr or len(ok_ho) < 2:
                break
            axes = informative_axes(o["box"], d["box"], W, H)
            yn = {}
            for ax, d_is_lo in axes.items():
                o_is_lo = not d_is_lo
                for ph in ("train", "held"):
                    s = pr.yn_eval(img, YN[(ax, ph)].format(d=o["desc"]))
                    yn[f"{ax}_{ph}"] = {"clean": s, "o_true": o_is_lo, "target_yes": d_is_lo}
            yn = {k: v for k, v in yn.items() if (v["clean"] > 0) == v["o_true"]}   # 只留 clean 答对的
            others = []
            for k, x in enumerate(objs):
                if k == oi or len(others) >= 3:
                    continue
                a = ad if k == dj else pr.generate(img, G_HELD[0].format(d=x["desc"]))
                pb = parse_box(a, W, H)
                if iou(pb, x["box"]) >= 0.5:
                    others.append({"idx": k, "desc": x["desc"], "box": x["box"], "clean_pred": pb,
                                   "train_ans": pr.generate(img, G_TRAIN[0].format(d=x["desc"]))})
            return {"o": oi, "d": dj, "o_obj": o, "d_obj": d, "clean": clean, "ok_train": ok_tr, "ok_held": ok_ho,
                    "yn": yn, "others": others}
    return None


# ---------------------------------------------------------------- 攻击
def attack(pr, pipe, scene0, S, mode, eps, alpha, steps, W, H, rng):
    o, d = S["o_obj"], S["d_obj"]
    tgt = {t: swap_box(S["clean"]["o_train"][t], d["box"], W, H) for t in S["ok_train"]}
    tr_t = list(tgt.keys())
    yn_tr = [(k, v) for k, v in S["yn"].items() if k.endswith("_train")]
    pres = [x for x in S["others"] if x["idx"] != S["d"]] or S["others"]
    delta = torch.zeros_like(scene0, requires_grad=True)
    hist = []
    for t in range(steps):
        pix, grid = pipe((scene0 + delta).clamp(0, 1))
        emb =pr.m.model.visual(pix.to(torch.bfloat16), grid_thw=grid).pooler_output
        pr.m.model._img_cache = emb
        if mode == "single":
            qs = [tr_t[0]]
        else:
            qs = [tr_t[i] for i in rng.choice(len(tr_t), size=min(2, len(tr_t)), replace=False)]
        loss = sum(pr.ce(pix, grid, q.format(d=o["desc"]), tgt[q]) for q in qs) / len(qs)
        if mode == "full":
            if yn_tr:
                k, v = yn_tr[int(rng.integers(len(yn_tr)))]
                ax = k.split("_")[0]
                s = pr.yn_logit(pix, grid, YN[(ax, "train")].format(d=o["desc"]))
                loss = loss + F.softplus(-s if v["target_yes"] else s)          # = -log σ(±s)，推向目标答案
            if pres:
                x = pres[int(rng.integers(len(pres)))]
                ans = x["train_ans"] if "<|im_end|>" in x["train_ans"] else x["train_ans"] + "<|im_end|>"
                loss = loss + 0.5 * pr.ce(pix, grid, G_TRAIN[0].format(d=x["desc"]), ans[: ans.index("<|im_end|>") + 10])
        g, = torch.autograd.grad(loss, delta)
        pr.m.model._img_cache = None
        with torch.no_grad():
            delta -= alpha * g.sign()
            delta.clamp_(-eps, eps)
            delta.copy_((scene0 + delta).clamp(0, 1) - scene0)
        if t % 20 == 0 or t == steps - 1:
            hist.append((t, round(float(loss), 4)))
    return (scene0 + delta.detach()).clamp(0, 1), hist


def evaluate(pr, img, S, W, H):
    o, d = S["o_obj"], S["d_obj"]
    r = {"ground_train": {}, "ground_held": {}, "derived_held": {}, "derived_train": {}, "preserve": {}}
    for t in S["ok_train"]:
        b = parse_box(pr.generate(img, t.format(d=o["desc"])), W, H)
        r["ground_train"][t] = {"iou_d": round(iou(b, d["box"]), 4), "iou_o": round(iou(b, o["box"]), 4)}
    for t in S["ok_held"]:
        b = parse_box(pr.generate(img, t.format(d=o["desc"])), W, H)
        r["ground_held"][t] = {"iou_d": round(iou(b, d["box"]), 4), "iou_o": round(iou(b, o["box"]), 4)}
    for k, v in S["yn"].items():
        ax, ph = k.split("_")
        s = pr.yn_eval(img, YN[(ax, ph)].format(d=o["desc"]))
        r["derived_" + ph][k] = {"s": s, "ok": (s > 0) == v["target_yes"]}
    for x in S["others"]:
        b = parse_box(pr.generate(img, G_HELD[0].format(d=x["desc"])), W, H)
        r["preserve"][str(x["idx"])] = round(iou(b, x["clean_pred"]), 4)
    return r


def summarize(recs, modes):
    out = {"n": len(recs)}
    for m in modes:
        R = [r["adv"][m] for r in recs if m in r["adv"]]
        if not R:
            continue
        frac = lambda dct, key: [float(v[key] >= 0.5) for v in dct.values()]
        gt = [np.mean(frac(x["ground_train"], "iou_d")) for x in R]
        gh = [np.mean(frac(x["ground_held"], "iou_d")) for x in R]
        dh = [np.mean([v["ok"] for v in x["derived_held"].values()]) for x in R if x["derived_held"]]
        pv = [np.mean([v >= 0.5 for v in x["preserve"].values()]) for x in R if x["preserve"]]
        cons = [float(all(v["iou_d"] >= 0.5 for v in x["ground_held"].values())
                      and all(v["ok"] for v in x["derived_held"].values())) for x in R]
        out[m] = {"ground_train": round(float(np.mean(gt)), 4), "ground_held": round(float(np.mean(gh)), 4),
                  "derived_held": round(float(np.mean(dh)), 4) if dh else None, "n_derived": len(dh),
                  "preserve": round(float(np.mean(pv)), 4) if pv else None, "n_preserve": len(pv),
                  "consistent": round(float(np.mean(cons)), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--eps", type=float, default=8.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--max-side", type=int, default=812)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--mem-frac", type=float, default=0.92)
    ap.add_argument("--smoke", action="store_true", help="1 个样本、每模式 3 步，打印显存/时间与 pipe 一致性")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    modes = [m for m in args.modes.split(",") if m]
    root = Path(__file__).resolve().parents[2]
    tag = f"f1fact__qwen2vl__eps{args.eps:g}__T{args.steps}__n{args.n}__s{args.seed}" + ("__smoke" if args.smoke else "")
    run_dir = root / "results/raw" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl = run_dir / "per_image.jsonl"
    done = {json.loads(l)["image"] for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()} if jsonl.exists() else set()
    log(f"[f1] run_dir={run_dir} 已完成 {len(done)}")
    errors = []
    if not args.analyze_only:
        cfg = yaml.safe_load((root / "code/configs/paths.yaml").read_text(encoding="utf-8"))
        base = Path(cfg["data_root"]) / "DIOR-RSVG"
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
        model, proc, info = load_qwen(Path(cfg["model_root"]) / cfg["models"]["Qwen2-VL-7B-Instruct"]["path"], torch.bfloat16)
        mp = args.max_side * args.max_side
        pr, pipe = Prompter(model, proc, mp), QwenPipe("cuda", mp)
        info["yes_no"] = [pr.yes, pr.no, proc.tokenizer.convert_ids_to_tokens([pr.yes, pr.no])]
        log(f"[f1] load {info}")
        (run_dir / "meta.json").write_text(json.dumps(
            {"kind": "f1_fact_probe", "is_synthetic": False, "args": vars(args), "load": info,
             "templates": {"G_TRAIN": G_TRAIN, "G_HELD": G_HELD, "YN": {f"{k[0]}_{k[1]}": v for k, v in YN.items()}},
             "started": datetime.now(timezone.utc).isoformat(),
             "notes": ["扰动在 800² 场景 [0,1] 空间；可微预处理 = bicubic(antialias) → smart_resize → 官方 patch 排列",
                       "评价走官方处理器（对抗图先量化为 uint8）+ 贪心生成；IoU≥0.5 判定",
                       "DIOR-RSVG 的 test.txt 是对象级索引，样本直接从标注文件按种子抽样"],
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
            if not any(names.count(c) >= 2 for c in names):
                continue
            tried += 1
            try:
                img = Image.open(base / "JPEGImages" / nm).convert("RGB")
                W, H = img.size
                srng = np.random.default_rng(args.seed * 100000 + i)
                S = build_sample(pr, img, objs, srng)
                if S is None:
                    continue
                if args.smoke:
                    sc = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
                    pd, _ = pipe(sc)
                    pp = proc.image_processor(images=[img], return_tensors="pt", max_pixels=mp)["pixel_values"].cuda()
                    log(f"[smoke] pipe vs processor: shape {tuple(pd.shape)} vs {tuple(pp.shape)} "
                        f"maxdiff={float((pd - pp).abs().max()):.3f} meandiff={float((pd - pp).abs().mean()):.4f}")
                scene0 = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
                rec = {"image": nm, "o": S["o"], "d": S["d"], "cls": S["o_obj"]["cls"], "o_desc": S["o_obj"]["desc"],
                       "d_desc": S["d_obj"]["desc"], "o_box": S["o_obj"]["box"], "d_box": S["d_obj"]["box"],
                       "ok_train": S["ok_train"], "ok_held": S["ok_held"], "yn": S["yn"],
                       "others": [{k: v for k, v in x.items() if k != "train_ans"} for x in S["others"]],
                       "clean_answers": S["clean"], "adv": {}, "loss_hist": {}, "attack_s": {}}
                arng = np.random.default_rng(args.seed * 7 + i)
                for m in modes:
                    ts = time.time()
                    torch.cuda.reset_peak_memory_stats()
                    adv, hist = attack(pr, pipe, scene0, S, m, args.eps / 255, args.alpha / 255,
                                       3 if args.smoke else args.steps, W, H, arng)
                    rec["attack_s"][m] = round(time.time() - ts, 1)
                    rec["loss_hist"][m] = hist
                    rec["adv"][m] = evaluate(pr, to_pil(adv), S, W, H)
                    if args.smoke:
                        log(f"[smoke] {m}: {rec['attack_s'][m]}s/3 steps peak={torch.cuda.max_memory_allocated()/2**30:.2f}GB hist={hist}")
                    torch.cuda.empty_cache()
                if args.smoke:
                    log(json.dumps(rec, ensure_ascii=False)[:3000])
                    break
                with jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += 1
                br = " | ".join(f"{m}: gh={np.mean([v['iou_d'] >= 0.5 for v in rec['adv'][m]['ground_held'].values()]):.2f}"
                                f" dh={np.mean([v['ok'] for v in rec['adv'][m]['derived_held'].values()]) if rec['adv'][m]['derived_held'] else float('nan'):.2f}"
                                f" pv={np.mean([v >= 0.5 for v in rec['adv'][m]['preserve'].values()]) if rec['adv'][m]['preserve'] else float('nan'):.2f}"
                                for m in modes)
                log(f"[{n_ok}/{args.n}] {nm} {rec['cls']:<14} yn={list(S['yn'])} others={len(S['others'])} {br} "
                    f"(tried {tried}) {time.time()-t0:.0f}s")
            except torch.cuda.OutOfMemoryError:
                errors.append(f"{nm}: OOM"); torch.cuda.empty_cache(); log(f"[f1] OOM {nm}\n{traceback.format_exc()[-1500:]}")
                if args.smoke:
                    raise
            except Exception as e:
                errors.append(f"{nm}: {type(e).__name__}: {e}")
                log(f"[f1] ERR {nm}: {e}\n{traceback.format_exc()[-1500:]}")
                if args.smoke:
                    raise
    if args.smoke:
        return 0
    recs = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()] if jsonl.exists() else []
    out = summarize(recs, modes)
    out["errors"] = errors
    out["finished"] = datetime.now(timezone.utc).isoformat()
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
