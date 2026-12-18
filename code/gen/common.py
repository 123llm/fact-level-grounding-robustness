"""Shared pieces for the multi-model / multi-dataset experiments: dataset adapters and VLM wrappers.

Datasets return per-image records {name, path, objs:[{desc, cls, box=[x1,y1,x2,y2] in pixels}]}.
Models expose generate(img, text) and parse_box(ans, W, H) in original-image pixel coordinates.
"""
from __future__ import annotations

import json
import os
import re
import zipfile
from pathlib import Path

import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("TPA_ROOT", str(REPO)))                    # models/ and datasets/ live here
OUT = Path(os.environ.get("GEN_OUT", str(REPO / "results/raw")))      # one directory per run

XROOT = Path(os.environ.get("X_ROOT", str(OUT.parents[1])))               # models/datasets downloaded for this project

MODELS = {
    "qwen25vl_7b": ("models/Qwen__Qwen2.5-VL-7B-Instruct", "q25"),
    "qwen3vl_4b": ("models/Qwen__Qwen3-VL-4B-Instruct", "q3"),
    "deepeyes_7b": ("models/ChenShawn__DeepEyes-7B", "q25"),
    "qwen25vl_3b": (str(XROOT / "models/Qwen__Qwen2.5-VL-3B-Instruct"), "q25"),   # absolute: joins past ROOT
    # models of the companion study (same set), all with the Qwen2.5-VL / Qwen3-VL architecture
    "minio3_7b": ("models/Mini-o3__Mini-o3-7B-v1", "q25"),
    "qwen3vl_8b": (str(XROOT / "models/Qwen__Qwen3-VL-8B-Instruct"), "q3"),
    "pixelreasoner_7b": (str(XROOT / "models/PixelReasoner__RL-v1"), "q25"),
}


def iou(a, b):
    if a is None or b is None:        # unparsable model output counts as a miss
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


# ------------------------------------------------------------------ datasets
def vstar_rel(limit=None):
    base = ROOT / "datasets/craigwu__vstar_bench/relative_position"
    out = []
    for jp in sorted(base.glob("*.json")):
        j = json.loads(jp.read_text())
        if len(j["bbox"]) != 2 or j["target_object"][0] == j["target_object"][1]:
            continue
        objs = [{"desc": f"the {n}", "cls": n, "box": [x, y, x + w, y + h]}
                for n, (x, y, w, h) in zip(j["target_object"], j["bbox"])]
        out.append({"name": jp.stem, "path": str(jp.with_suffix(".jpg")), "objs": objs})
    return out[:limit] if limit else out


def vrsbench(limit=None, root=None):
    base = ROOT / "datasets/xiang709__VRSBench"
    refs = json.loads(Path(os.environ.get("REFJSON", base / "VRSBench_EVAL_referring.json")).read_text())
    cache = Path(root or os.environ.get("VRS_CACHE", str(OUT.parent / "cache/vrsbench_val")))
    cache.mkdir(parents=True, exist_ok=True)
    by = {}
    for r in refs:
        m = re.findall(r"<(\d+)>", r["ground_truth"])
        if len(m) != 4:
            continue
        by.setdefault(r["image_id"], []).append(
            {"desc": r["question"].strip().rstrip("."), "cls": r["obj_cls"], "gt": [int(v) for v in m]})
    names = sorted(by)
    if limit:
        names = names[:limit]
    zf = zipfile.ZipFile(base / "Images_val.zip")
    zn = {Path(n).name: n for n in zf.namelist() if n.endswith(".png")}
    out = []
    for n in names:
        if n not in zn:
            continue
        p = cache / n
        if not p.exists():
            p.write_bytes(zf.read(zn[n]))
        W, H = Image.open(p).size
        objs = [{"desc": o["desc"], "cls": o["cls"],
                 "box": [o["gt"][0] * W / 100, o["gt"][1] * H / 100, o["gt"][2] * W / 100, o["gt"][3] * H / 100]}
                for o in by[n]]
        out.append({"name": n, "path": str(p), "objs": objs})
    return out


_SPATIAL = re.compile(r"\b(left|right|top|bottom|upper|lower|middle|center|centre|front|behind|back|corner|near|next|"
                      r"side|far|closest|nearest|first|second|third|between|above|below|edge|end)\b", re.I)
_ART = {"the", "a", "an", "this", "that", "these", "those", "two", "three", "one", "his", "her", "its", "their"}


def _ref_desc(exprs):
    """Choose one referring expression per object: prefer one without position words, then the shortest."""
    ex = [e.strip().rstrip(".").strip() for e in exprs if e and e.strip()]
    ns = [e for e in ex if not _SPATIAL.search(e)]
    e = sorted(ns or ex, key=len)[0] if ns else ex[0]
    e = e[0].lower() + e[1:] if len(e) > 1 and e[1].islower() else e
    return e if e.split()[0].lower() in _ART else "the " + e


def refcoco_family(name, limit=None, split="val"):
    """RefCOCO / RefCOCO+ / RefCOCOg (lmms-lab parquet). Rows are objects; the image id is file_name without the
    trailing _<k>.jpg. Only images with >=2 distinct referred objects are kept (a decoy needs another object)."""
    import collections
    import random
    import pyarrow.parquet as pq
    base = Path(os.environ.get("DL_ROOT", str(XROOT / "datasets"))) / f"lmms-lab__{name}" / "data"
    files = sorted(base.glob(f"{split}-*.parquet"))
    groups = collections.defaultdict(dict)
    for f in files:
        for r in pq.read_table(f, columns=["answer", "bbox", "file_name"]).to_pylist():
            iid = re.sub(r"_\d+\.jpg$", "", r["file_name"])
            groups[iid][tuple(round(v, 1) for v in r["bbox"])] = r["answer"]
    ids = sorted(i for i, g in groups.items() if len(g) >= 2)
    random.Random(0).shuffle(ids)
    ids = ids[:limit] if limit else ids
    need, cache = set(ids), XROOT / "cache" / name
    cache.mkdir(parents=True, exist_ok=True)
    for i in list(need):
        if (cache / f"{i}.jpg").exists():
            need.discard(i)
    if need:
        for f in files:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                t = pf.read_row_group(rg, columns=["file_name", "image"]).to_pylist()
                for r in t:
                    iid = re.sub(r"_\d+\.jpg$", "", r["file_name"])
                    if iid in need:
                        (cache / f"{iid}.jpg").write_bytes(r["image"]["bytes"])
                        need.discard(iid)
            if not need:
                break
    out = []
    for i in ids:
        p = cache / f"{i}.jpg"
        if not p.exists():
            continue
        objs = [{"desc": _ref_desc(ex), "cls": "object", "box": [x, y, x + w, y + h], "exprs": list(ex)}
                for (x, y, w, h), ex in groups[i].items()]
        out.append({"name": i, "path": str(p), "objs": objs})
    return out


DATASETS = {"vstar_rel": vstar_rel, "vrsbench": vrsbench,
            "refcoco": lambda limit=None: refcoco_family("RefCOCO", limit),
            "refcocog": lambda limit=None: refcoco_family("RefCOCOg", limit),
            "refcocoplus": lambda limit=None: refcoco_family("RefCOCOplus", limit)}


# ------------------------------------------------------------------ models
class VLM:
    def __init__(self, key, max_pixels=1_000_000, nf4=True, device="cuda"):
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        rel, self.fmt = MODELS[key]
        path = str(ROOT / rel)
        kw = dict(dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa")
        if nf4:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=[r".*visual", r".*lm_head", r".*merger", r".*embed_tokens"])
        self.m = AutoModelForImageTextToText.from_pretrained(path, **kw).eval()
        self.proc = AutoProcessor.from_pretrained(path, min_pixels=256 * 28 * 28, max_pixels=max_pixels)
        self.key, self.device = key, device

    @torch.no_grad()
    def generate(self, img, text, max_new=80):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.proc(text=[prompt], images=[img], return_tensors="pt").to(self.device)
        self.last_grid = enc["image_grid_thw"][0].tolist()
        out = self.m.generate(**enc, max_new_tokens=max_new, do_sample=False)
        return self.proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def parse_box(self, ans, W, H):
        mm = re.search(r"\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]", ans)
        if not mm:
            return None
        x1, y1, x2, y2 = [float(v) for v in mm.groups()]
        if self.fmt == "q3":                      # relative 0-1000
            return [x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H]
        gh, gw = self.last_grid[1] * 14, self.last_grid[2] * 14   # absolute coords in the resized image
        return [x1 / gw * W, y1 / gh * H, x2 / gw * W, y2 / gh * H]


GROUND = "Locate {d} in the image and output its bbox coordinates in JSON format."
