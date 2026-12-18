"""Transfer / control evaluation of saved adversarial images (written by fact_attack.py --save-adv).

For every target model we query the clean image, the adversarial image of the source model and a same-eps random sign
noise image with held-out grounding phrasings. Statistics are over (image, phrasing) pairs for which the target
localises the true object on the clean image (IoU>=0.5):
  hijack = IoU(pred, decoy) >= 0.5      lost = IoU(pred, true object) < 0.5
Per-image means are bootstrapped over images. Resumable; one JSONL per (source run, target).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from common import DATASETS, MODELS, OUT, VLM, XROOT, iou  # noqa: E402
from fact_attack import G_HELD  # noqa: E402

I_GROUND = ["Please provide the bounding box coordinate of the region this sentence describes: <ref>{d}</ref>",
            "Please detect the object described as: <ref>{d}</ref>. Output its bounding box."]
I_BOX_RE = re.compile(r"\[\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]\]")
KINDS = ["full", "noise"]


class InternVL:
    """InternVL3-8B (HF-native weights, official processor with dynamic tiling), greedy decoding, boxes in 0-1000."""
    templates = I_GROUND

    def __init__(self, path, device="cuda"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.m = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map={"": device},
                                                             attn_implementation="sdpa").eval()
        self.proc = AutoProcessor.from_pretrained(path)
        self.device = device

    @torch.no_grad()
    def box(self, img, q):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.proc(text=[prompt], images=[img], return_tensors="pt").to(self.device, torch.bfloat16)
        out = self.m.generate(**enc, max_new_tokens=48, do_sample=False)
        a = self.proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        mm = I_BOX_RE.search(a)
        W, H = img.size
        if not mm:
            return a, None
        x1, y1, x2, y2 = [int(v) for v in mm.groups()]
        return a, [x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H]


class QwenTarget:
    def __init__(self, key, max_pixels):
        self.v = VLM(key, max_pixels)
        self.templates = G_HELD

    @torch.no_grad()
    def box(self, img, q):
        a = self.v.generate(img, q)
        return a, self.v.parse_box(a, *img.size)


def load_target(key, max_pixels):
    if key == "internvl3_8b":
        return InternVL(str(XROOT / "models/OpenGVLab__InternVL3-8B-hf"))
    return QwenTarget(key, max_pixels)


def boot(v, B=4000, seed=0):
    v = np.asarray([x for x in v if x == x], dtype=float)
    if len(v) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, size=(B, len(v)), replace=True).mean(1)
    return {"mean": round(float(v.mean()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4),
                                                         round(float(np.percentile(bs, 97.5)), 4)], "n": int(len(v))}


def summarize(rows):
    out = {"n_images": len(rows)}
    for kind in KINDS:
        hij, lost = [], []
        for r in rows:
            ok = [t for t, v in r["clean"].items() if v["iou_o"] >= 0.5]
            if not ok or kind not in r["adv"]:
                continue
            hij.append(np.mean([r["adv"][kind][t]["iou_d"] >= 0.5 for t in ok]))
            lost.append(np.mean([r["adv"][kind][t]["iou_o"] < 0.5 for t in ok]))
        out[kind] = {"hijack": boot(hij), "lost": boot(lost)}
    out["clean_correct"] = boot([np.mean([v["iou_o"] >= 0.5 for v in r["clean"].values()]) for r in rows])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-run", required=True, help="directory name under results/raw with adv/ and per_image.jsonl")
    ap.add_argument("--targets", required=True, help="comma-separated: qwen25vl_7b,qwen3vl_4b,deepeyes_7b,qwen25vl_3b,internvl3_8b")
    ap.add_argument("--max-pixels", type=int, default=1_000_000)
    a = ap.parse_args()
    src = OUT / a.src_run
    meta = json.loads((src / "meta.json").read_text())["args"]
    recs = [json.loads(l) for l in (src / "per_image.jsonl").read_text().splitlines() if l.strip()]
    paths = {r["name"]: r["path"] for r in DATASETS[meta["data"]](meta["pool"] or None)}
    for tg in a.targets.split(","):
        d = OUT / f"xfer__{a.src_run}__{tg}"
        d.mkdir(parents=True, exist_ok=True)
        jl = d / "per_image.jsonl"
        done = {json.loads(l)["image"] for l in jl.read_text().splitlines() if l.strip()} if jl.exists() else set()
        model = load_target(tg, a.max_pixels)
        t0 = time.time()
        for r in recs:
            if r["image"] in done:
                continue
            stem = Path(r["image"]).stem
            try:
                img = Image.open(paths[r["image"]]).convert("RGB")
                res = {"image": r["image"], "clean": {}, "adv": {}}
                for q in model.templates:
                    _, b = model.box(img, q.format(d=r["o_desc"]))
                    res["clean"][q] = {"iou_o": round(iou(b, r["o_box"]), 4) if b else 0.0,
                                       "iou_d": round(iou(b, r["d_box"]), 4) if b else 0.0}
                for kind in KINDS:
                    p = src / "adv" / f"{stem}__{kind}.png"
                    if not p.exists():
                        continue
                    aimg = Image.open(p).convert("RGB")
                    res["adv"][kind] = {}
                    for q in model.templates:
                        ans, b = model.box(aimg, q.format(d=r["o_desc"]))
                        res["adv"][kind][q] = {"iou_o": round(iou(b, r["o_box"]), 4) if b else 0.0,
                                               "iou_d": round(iou(b, r["d_box"]), 4) if b else 0.0, "ans": ans[:60]}
                with jl.open("a") as f:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                done.add(r["image"])
                print(f"[{tg}] {len(done)}/{len(recs)} {r['image']} {time.time()-t0:.0f}s", flush=True)
            except Exception as e:
                print(f"[{tg}] ERR {r['image']}: {e}\n{traceback.format_exc()[-1200:]}", flush=True)
        rows = [json.loads(l) for l in jl.read_text().splitlines() if l.strip()]
        out = summarize(rows)
        out.update({"source": a.src_run, "target": tg})
        (d / "summary.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out)[:1500], flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
