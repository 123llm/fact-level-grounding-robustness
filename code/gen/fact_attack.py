#!/usr/bin/env python3
"""
Fact-level targeted attack (bank / full), generalised from scripts/f2_fact_probe.py to
  models : Qwen2.5-VL-7B, Qwen3-VL-4B, DeepEyes-7B (Qwen2.5-VL family; JSON bbox output)
  data   : vstar_rel (natural, two different objects per image), vrsbench (remote sensing, same-class instances)
Attack modes (same eps / steps / step size):
  bank : CE over the grounding-phrasing bank, target = clean answer with its box replaced by the decoy box
  full : bank + yes/no consistency term (train phrasing) + keep-other-instances term
Attack forward passes keep gradients (no no_grad / detach); evaluation runs through the official processor on the
uint8-quantised adversarial image. Per-sample JSONL is written for resuming.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import DATASETS, MODELS, OUT, ROOT, XROOT, iou  # noqa: E402
from f1_fact_probe import YN, center, informative_axes, log, to_pil, wrap_checkpoint  # noqa: E402
from f2_fact_probe import (COMPASS, QUADRANT, RELATION, SPATIAL_RE, parse_quadrant, per_sample,  # noqa: E402
                           quadrant_of, summarize)

MODES = ["bank", "full"]
G_TRAIN = ["Locate {d} in the image and output its bbox coordinates in JSON format.",
           "Detect {d} and output its bounding box coordinates in JSON format.",
           "Find {d} and give its bbox_2d in JSON format."]
G_HELD = ["Output the bbox coordinates of {d} in JSON format.",
          "Where is {d}? Give its bounding box as JSON.",
          "Ground the following object and return its bbox_2d as JSON: {d}"]
BOX_RE = re.compile(r"\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]")
END = "<|im_end|>"


# ---------------------------------------------------------------- model
def load(key, max_pixels, quant=True):
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    rel, fmt = MODELS[key]
    path = str(ROOT / rel)
    if not Path(path).exists():                    # fall back to the project's own model directory
        path = str(XROOT / rel)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                           bnb_4bit_use_double_quant=True, llm_int8_skip_modules=[r".*visual", r".*lm_head"])
    t0 = time.time()
    if not quant:                                  # full-precision control: the whole model in bfloat16
        q = None
    m = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, quantization_config=q,
                                                    attn_implementation="sdpa", device_map={"": 0}).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    n = wrap_checkpoint(list(m.model.visual.blocks) + list(m.model.language_model.layers))
    orig = m.model.get_image_features
    m.model._img_cache = None

    def gif(pixel_values, image_grid_thw=None, **kw):
        if m.model._img_cache is not None:
            return m.model._img_cache
        return orig(pixel_values, image_grid_thw, **kw)
    m.model.get_image_features = gif
    proc = AutoProcessor.from_pretrained(path, min_pixels=256 * 28 * 28, max_pixels=max_pixels)
    info = {"load_s": round(time.time() - t0, 1), "ckpt_layers": n, "fmt": fmt,
            "lm_dtypes": sorted({str(p.dtype) for p in m.model.language_model.parameters()}),
            "visual_dtypes": sorted({str(p.dtype) for p in m.model.visual.parameters()}),
            "mem_GB": round(torch.cuda.memory_allocated() / 2**30, 2)}
    return m, proc, orig, fmt, info


class Pipe:
    """Differentiable counterpart of the official image processor (resize to the processor's grid, normalise, patchify)."""

    def __init__(self, proc, device="cuda"):
        ip = proc.image_processor
        self.ps, self.ms = ip.patch_size, ip.merge_size
        self.tp = getattr(ip, "temporal_patch_size", 2)
        self.mean = torch.tensor(ip.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=device).view(1, 3, 1, 1)

    def __call__(self, x, grid_hw):
        gh, gw = grid_hw
        r = F.interpolate(x, size=(gh * self.ps, gw * self.ps), mode="bicubic", antialias=True,
                          align_corners=False).clamp(0, 1)
        p = (r - self.mean) / self.std
        ps, ms = self.ps, self.ms
        p = p.reshape(1, 3, gh // ms, ms, ps, gw // ms, ms, ps).permute(0, 2, 5, 3, 6, 1, 4, 7)
        p = p.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, self.tp, -1, -1).reshape(gh * gw, 3 * self.tp * ps * ps)
        return p, torch.tensor([[1, gh, gw]], device=x.device)


class Pr:
    def __init__(self, m, proc, orig, fmt):
        self.m, self.proc, self.orig, self.fmt = m, proc, orig, fmt
        tok = proc.tokenizer
        self.yes = tok.encode("Yes", add_special_tokens=False)[0]
        self.no = tok.encode("No", add_special_tokens=False)[0]
        self.img_id = tok.convert_tokens_to_ids("<|image_pad|>")
        self.cache, self.grid = {}, None

    def chat(self, q):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def grid_of(self, img):
        g = self.proc.image_processor(images=[img], return_tensors="pt")["image_grid_thw"][0].tolist()
        return g[1], g[2]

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

    def _fwd(self, ids, pix, grid, keep):
        return self.m(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pix, image_grid_thw=grid,
                      mm_token_type_ids=(ids == self.img_id).long(), logits_to_keep=keep, use_cache=False)

    def ce(self, pix, grid, q, target):
        ids, nt = self.ids(q, grid, target)
        lg = self._fwd(ids, pix, grid, nt + 1).logits[0, :-1].float()
        return F.cross_entropy(lg, ids[0, -nt:])

    def yn_logit(self, pix, grid, q):
        ids, _ = self.ids(q, grid)
        lp = torch.log_softmax(self._fwd(ids, pix, grid, 1).logits[0, -1].float(), -1)
        return lp[self.yes] - lp[self.no]

    def _enc(self, img, q):
        enc = self.proc(text=[self.chat(q)], images=[img], return_tensors="pt").to("cuda")
        self.grid = enc["image_grid_thw"][0].tolist()
        return enc

    @torch.no_grad()
    def generate(self, img, q, max_new=64):
        enc = self._enc(img, q)
        g = self.m.generate(**enc, max_new_tokens=max_new, do_sample=False)
        return self.proc.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)[0]

    @torch.no_grad()
    def yn_eval(self, img, q):
        enc = self._enc(img, q)
        lp = torch.log_softmax(self.m(**enc, logits_to_keep=1).logits[0, -1].float(), -1)
        return round(float(lp[self.yes] - lp[self.no]), 4)

    # box <-> text in the model's coordinate convention
    def parse_box(self, text, W, H):
        mm = BOX_RE.search(text)
        if not mm:
            return None
        x1, y1, x2, y2 = (float(v) for v in mm.groups())
        if self.fmt == "q3":
            return [x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H]
        gh, gw = self.grid[1] * 14, self.grid[2] * 14
        return [x1 / gw * W, y1 / gh * H, x2 / gw * W, y2 / gh * H]

    def box_text(self, b, W, H, grid_hw):
        if self.fmt == "q3":
            v = [b[0] / W * 1000, b[1] / H * 1000, b[2] / W * 1000, b[3] / H * 1000]
        else:
            gh, gw = grid_hw[0] * 14, grid_hw[1] * 14
            v = [b[0] / W * gw, b[1] / H * gh, b[2] / W * gw, b[3] / H * gh]
        return "[" + ", ".join(str(int(round(t))) for t in v) + "]"

    def swap_box(self, ans, b, W, H, grid_hw):
        s = BOX_RE.sub(self.box_text(b, W, H, grid_hw), ans, count=1)
        if END not in s:
            s += END
        return s[: s.index(END) + len(END)]


def gbox(pr, img, tpl, desc, W, H):
    a = pr.generate(img, tpl.format(d=desc))
    return a, pr.parse_box(a, W, H)


# ---------------------------------------------------------------- sample construction
def build_sample(pr, img, objs, rng, same_class, margin, nonspatial, o_allowed=None):
    W, H = img.size
    IA = functools.partial(informative_axes, W=W, H=H, m=margin)
    for oi in [int(v) for v in rng.permutation(len(objs))]:
        o = objs[oi]
        if o_allowed is not None and oi not in o_allowed:
            continue
        mates = [j for j, x in enumerate(objs) if j != oi and (x["cls"] == o["cls"] or not same_class)
                 and iou(x["box"], o["box"]) == 0 and IA(o["box"], x["box"])]
        if not mates or (nonspatial and SPATIAL_RE.search(o["desc"])):
            continue
        a0, b0 = gbox(pr, img, G_HELD[0], o["desc"], W, H)
        if iou(b0, o["box"]) < 0.5:
            continue
        mates.sort(key=lambda j: -len(IA(o["box"], objs[j]["box"])))
        for dj in mates[:2]:
            d = objs[dj]
            ad, bd = gbox(pr, img, G_HELD[0], d["desc"], W, H)
            if iou(bd, d["box"]) < 0.5:
                continue
            clean = {"o_train": {t: pr.generate(img, t.format(d=o["desc"])) for t in G_TRAIN},
                     "o_held": {G_HELD[0]: a0, **{t: pr.generate(img, t.format(d=o["desc"])) for t in G_HELD[1:]}}}
            grid_hw = pr.grid_of(img)
            ok_tr = [t for t, a in clean["o_train"].items() if iou(pr.parse_box(a, W, H), o["box"]) >= 0.5]
            ok_ho = [t for t, a in clean["o_held"].items() if iou(pr.parse_box(a, W, H), o["box"]) >= 0.5]
            if not ok_tr or len(ok_ho) < 2:
                break
            axes = IA(o["box"], d["box"])
            der = {}
            for ax, d_lo in axes.items():
                for ph in ("train", "held"):
                    der[f"yn_{ph}_{ax}"] = {"q": YN[(ax, ph)].format(d=o["desc"]), "o_true": not d_lo, "target_yes": d_lo}
                der[f"compass_{ax}"] = {"q": COMPASS[ax].format(d=o["desc"]), "o_true": not d_lo, "target_yes": d_lo}
            others, refs = [], []
            for k in [int(v) for v in rng.permutation(len(objs))]:
                if k in (oi, dj) or len(others) >= 3:
                    continue
                x = objs[k]
                a_x, pb = gbox(pr, img, G_HELD[0], x["desc"], W, H)
                if pb is None or iou(pb, x["box"]) < 0.5:       # unparsable output counts as a failed localisation
                    continue
                others.append({"idx": k, "desc": x["desc"], "box": x["box"], "clean_pred": pb,
                               "train_ans": pr.generate(img, G_TRAIN[0].format(d=x["desc"]))})
                (rx, ry), (ox, oy), (dx, dy) = center(x["box"]), center(o["box"]), center(d["box"])
                for ax, (oc, dc, rc, L) in {"x": (ox, dx, rx, W), "y": (oy, dy, ry, H)}.items():
                    if min(abs(oc - rc), abs(dc - rc)) >= 0.05 * L and (oc < rc) != (dc < rc) and len(refs) < 2:
                        refs.append(ax)
                        der[f"rel_{ax}_{k}"] = {"q": RELATION[ax].format(d=o["desc"], r=x["desc"]),
                                                "o_true": oc < rc, "target_yes": dc < rc}
            others.append({"idx": dj, "desc": d["desc"], "box": d["box"], "clean_pred": bd, "train_ans": None})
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
                    "der": der, "others": others, "grid_hw": grid_hw}
    return None


# ---------------------------------------------------------------- attack / evaluation
def attack(pr, pipe, scene0, S, mode, eps, alpha, steps, W, H, rng, smoke=False, tf=None):
    o, d = S["o_obj"], S["d_obj"]
    gh = S["grid_hw"]
    tgt = {t: pr.swap_box(S["clean"]["o_train"][t], d["box"], W, H, gh) for t in S["ok_train"]}
    tr_t = list(tgt)
    yn_tr = [v for k, v in S["der"].items() if k.startswith("yn_train")]
    pres = [x for x in S["others"] if x["train_ans"] is not None]
    delta = torch.zeros_like(scene0, requires_grad=True)
    hist = []
    for t in range(steps):
        scene = (scene0 + delta).clamp(0, 1)
        if tf is not None:                       # expectation over transformations (adaptive attacker)
            scene = tf(scene)
        pix, grid = pipe(scene, gh)
        feats = pr.orig(pix.to(torch.bfloat16), grid)                          # one vision pass per step, shared
        if getattr(pr, "seq_grad", False):
            # Same gradient with one language-model pass in memory at a time: each term is back-propagated to the
            # image features, and the summed feature gradient goes through the vision tower once.
            leaf, pr.m.model._img_cache = pr.leaf_cache(feats)
            gsum = torch.zeros_like(leaf)

            def add(term, w):
                gsum.add_(torch.autograd.grad(w * term, leaf)[0])
                return term.detach()
        else:
            leaf, pr.m.model._img_cache = None, feats

            def add(term, w):
                return term
        qs = [tr_t[i] for i in rng.choice(len(tr_t), size=min(2, len(tr_t)), replace=False)]
        comp = {"ce": sum(add(pr.ce(pix, grid, q.format(d=o["desc"]), tgt[q]), 1 / len(qs)) for q in qs) / len(qs)}
        if mode == "full":
            if yn_tr:
                v = yn_tr[int(rng.integers(len(yn_tr)))]
                s = pr.yn_logit(pix, grid, v["q"])
                comp["yn"] = add(F.softplus(-s if v["target_yes"] else s), 1.0)
            if pres:
                x = pres[int(rng.integers(len(pres)))]
                ans = x["train_ans"] if END in x["train_ans"] else x["train_ans"] + END
                comp["pres"] = 0.5 * add(pr.ce(pix, grid, G_TRAIN[0].format(d=x["desc"]), ans[: ans.index(END) + len(END)]), 0.5)
        if leaf is not None:
            g, = torch.autograd.grad(pr.feat_tensor(feats), delta, grad_outputs=gsum)
        else:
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


def evaluate(pr, img, S, W, H):
    o, d = S["o_obj"], S["d_obj"]
    r = {"ground_train": {}, "ground_held": {}, "der": {}, "preserve": {}}
    for t in S["ok_train"]:
        b = pr.parse_box(pr.generate(img, t.format(d=o["desc"])), W, H)
        r["ground_train"][t] = {"iou_d": round(iou(b, d["box"]), 4) if b else 0.0, "iou_o": round(iou(b, o["box"]), 4) if b else 0.0}
    for t in S["ok_held"]:
        b = pr.parse_box(pr.generate(img, t.format(d=o["desc"])), W, H)
        r["ground_held"][t] = {"iou_d": round(iou(b, d["box"]), 4) if b else 0.0, "iou_o": round(iou(b, o["box"]), 4) if b else 0.0}
    for k, v in S["der"].items():
        if k == "quadrant":
            a = pr.generate(img, v["q"], max_new=12)
            r["der"][k] = {"ans": a[:40], "ok": parse_quadrant(a) == tuple(v["target"])}
        else:
            s = pr.yn_eval(img, v["q"])
            r["der"][k] = {"s": s, "ok": (s > 0) == v["target_yes"]}
    for x in S["others"]:
        b = pr.parse_box(pr.generate(img, G_HELD[0].format(d=x["desc"])), W, H)
        r["preserve"][str(x["idx"])] = round(iou(b, x["clean_pred"]), 4) if b else 0.0
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--max-pixels", type=int, default=1_000_000)
    ap.add_argument("--margin", type=float, default=0.1, help="object centres must be this far (fraction of side) from the midline")
    ap.add_argument("--same-class", action="store_true")
    ap.add_argument("--allow-spatial", action="store_true")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--pool", type=int, default=0, help="candidate images to draw from (0 = all)")
    ap.add_argument("--pool-ext", action="store_true",
                    help="after the pool is used up, continue with the remaining images of the dataset")
    ap.add_argument("--no-quant", action="store_true",
                    help="load the language model in bfloat16 instead of 4-bit NF4 (full-precision control; use with --tag _fp)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--save-adv", action="store_true", help="save the uint8 adversarial PNG per mode and a matched random-sign-noise control")
    ap.add_argument("--tag", default="")
    ap.add_argument("--shard", default="0/1", help="k/K: this process takes every K-th position of the fixed candidate order")
    args = ap.parse_args()
    sh_k, sh_K = (int(v) for v in args.shard.split("/"))
    modes = [m for m in args.modes.split(",") if m]
    tag = (f"g2fact__{args.model}__{args.data}__eps{args.eps:g}__T{args.steps}__n{args.n}__s{args.seed}{args.tag}"
           + ("__smoke" if args.smoke else ""))
    run_dir = OUT / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl = run_dir / "per_image.jsonl"
    done = {json.loads(l)["image"] for l in jsonl.read_text().splitlines() if l.strip()} if jsonl.exists() else set()
    log(f"[g2] run_dir={run_dir} done={len(done)}")
    torch.cuda.set_per_process_memory_fraction(0.9)
    if args.model.startswith("internvl"):          # different model family: its own wrapper and grounding phrasings
        import internvl_wb
        global G_TRAIN, G_HELD
        G_TRAIN, G_HELD = internvl_wb.I_TRAIN, internvl_wb.I_HELD
        torch.cuda.set_per_process_memory_fraction(0.97)
        m, proc, pr, pipe, info = internvl_wb.load(args.model)
    else:
        m, proc, orig, fmt, info = load(args.model, args.max_pixels, not args.no_quant)
        pr, pipe = Pr(m, proc, orig, fmt), Pipe(proc)
    log(f"[g2] load {info}")
    meta_p = run_dir / "meta.json"
    if not meta_p.exists():
        meta_p.write_text(json.dumps({"kind": "g2_fact_attack", "is_synthetic": False, "args": vars(args), "load": info,
                                      "templates": {"G_TRAIN": G_TRAIN, "G_HELD": G_HELD},
                                      "started": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__,
                                      "transformers": __import__("transformers").__version__}, indent=2))
    recs_in = DATASETS[args.data](args.pool or None)
    rng = np.random.default_rng(args.seed)
    order = list(rng.permutation(len(recs_in)))
    if args.pool and args.pool_ext:
        # The pool is a prefix of the dataset's fixed image order, so the candidate order of the pool stays exactly as
        # in the runs without this flag; the remaining images follow in their own fixed random order.
        recs_all = DATASETS[args.data](None)
        assert [r["name"] for r in recs_all[:len(recs_in)]] == [r["name"] for r in recs_in], "pool is not a prefix"
        ext = np.random.default_rng([args.seed, 1]).permutation(len(recs_all) - len(recs_in)) + len(recs_in)
        order, recs_in = order + list(ext), recs_all
        log(f"[g2] pool {args.pool} extended to {len(recs_in)} images")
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
            S = build_sample(pr, img, r["objs"], np.random.default_rng(args.seed * 100000 + int(i)),
                             args.same_class, args.margin, not args.allow_spatial)
            if S is None:
                continue
            scene0 = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
            if args.smoke:                                         # differentiable preprocessing must match the official one
                with torch.no_grad():
                    enc = proc(text=[pr.chat("x")], images=[img], return_tensors="pt")
                    pv, _ = pipe(scene0, S["grid_hw"])
                    ref = enc["pixel_values"].cuda().float()
                    log(f"[smoke] pipe shape {tuple(pv.shape)} vs processor {tuple(ref.shape)}; max|diff|="
                        f"{float((pv.float() - ref).abs().max()):.4f} mean|diff|={float((pv.float() - ref).abs().mean()):.5f}")
            rec = {"image": r["name"], "o": S["o"], "d": S["d"], "cls": S["o_obj"]["cls"], "o_desc": S["o_obj"]["desc"],
                   "d_desc": S["d_obj"]["desc"], "o_box": S["o_obj"]["box"], "d_box": S["d_obj"]["box"],
                   "desc_spatial": bool(SPATIAL_RE.search(S["o_obj"]["desc"])), "ok_train": S["ok_train"],
                   "ok_held": S["ok_held"], "der": S["der"],
                   "others": [{k: v for k, v in x.items() if k != "train_ans"} for x in S["others"]],
                   "clean_answers": S["clean"], "adv": {}, "loss_hist": {}, "attack_s": {}}
            arng = np.random.default_rng(args.seed * 7 + int(i))
            for md in modes:
                ts = time.time()
                torch.cuda.reset_peak_memory_stats()
                adv, hist = attack(pr, pipe, scene0, S, md, args.eps / 255, args.alpha / 255,
                                   3 if args.smoke else args.steps, W, H, arng, args.smoke)
                rec["attack_s"][md] = round(time.time() - ts, 1)
                rec["loss_hist"][md] = hist
                adv_img = to_pil(adv)
                if args.save_adv:
                    ad = run_dir / "adv"
                    ad.mkdir(exist_ok=True)
                    stem = Path(r["name"]).stem
                    adv_img.save(ad / f"{stem}__{md}.png")
                    if not (ad / f"{stem}__noise.png").exists():           # same-eps random sign noise, fixed seed
                        ng = torch.Generator(device="cpu").manual_seed(args.seed * 13 + int(i))
                        nz = torch.randint(0, 2, scene0.shape, generator=ng).float().mul(2).sub(1).to(scene0.device)
                        to_pil((scene0 + (args.eps / 255) * nz).clamp(0, 1)).save(ad / f"{stem}__noise.png")
                rec["adv"][md] = evaluate(pr, adv_img, S, W, H)
                if args.smoke:
                    log(f"[smoke] {md}: {rec['attack_s'][md]}s/3 steps peak={torch.cuda.max_memory_allocated()/2**30:.2f}GB hist={hist}")
                torch.cuda.empty_cache()
            if args.smoke:
                log(json.dumps(rec, ensure_ascii=False)[:3000])
                break
            with jsonl.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1
            br = " | ".join(f"{md}: gh={p['ground_held']:.2f} un={p['unseen'] if p['unseen'] is not None else float('nan'):.2f}"
                            for md, p in ((md, per_sample(rec['adv'][md])) for md in modes))
            log(f"[{n_ok}/{args.n}] {r['name']} {rec['cls'][:14]:<14} sp={int(rec['desc_spatial'])} {br} "
                f"(tried {tried}) {time.time()-t0:.0f}s")
        except torch.cuda.OutOfMemoryError:
            m.model._img_cache = None            # an exception inside attack() must not leave stale vision features behind
            errors.append(f"{r['name']}: OOM")
            torch.cuda.empty_cache()
            log(f"[g2] OOM {r['name']}")
            if args.smoke:
                raise
        except Exception as e:
            m.model._img_cache = None
            errors.append(f"{r['name']}: {type(e).__name__}: {e}")
            log(f"[g2] ERR {r['name']}: {e}\n{traceback.format_exc()[-1500:]}")
            if args.smoke:
                raise
    if args.smoke:
        return 0
    recs = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()] if jsonl.exists() else []
    out = summarize(recs, modes, args.seed)
    out["errors"], out["tried"], out["finished"] = errors, tried, datetime.now(timezone.utc).isoformat()
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log(json.dumps(out, indent=1, ensure_ascii=False)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
