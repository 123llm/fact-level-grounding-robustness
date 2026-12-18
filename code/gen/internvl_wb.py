"""White-box wrapper of InternVL3-8B (HF-native weights) with the interface fact_attack.py expects from its Qwen wrapper.

The language model is loaded in 4-bit NF4 and the vision tower and projector in bfloat16, as for the other white-box
models. The official processor resizes the image to a grid of 448-pixel tiles whose aspect ratio is closest to the
image's (at most MAX_TILES tiles), cuts the tiles and appends a 448-pixel thumbnail of the whole image; `Pipe` repeats these
steps with differentiable operations. Boxes are written as [[x1, y1, x2, y2]] in coordinates relative to 1000.
Every evaluation goes through the official processor on the uint8 image.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import XROOT  # noqa: E402
from f1_fact_probe import wrap_checkpoint  # noqa: E402

PATHS = {"internvl3_8b": "models/OpenGVLab__InternVL3-8B-hf"}
# At most 6 tiles of 448 pixels (plus the thumbnail) instead of the processor's default 12: with 12, a 4:3 image is cut
# into 13 tiles (about 3300 image tokens) and one attack step does not fit in 16 GB. The cap holds for every query.
MAX_TILES = 6
# Grounding phrasings. I_HELD[0] and I_HELD[1] are the two phrasings of the transfer evaluation (transfer_eval.py).
I_TRAIN = ["Locate <ref>{d}</ref> in the image and output its bounding box coordinates.",
           "Detect <ref>{d}</ref> and provide its bounding box.",
           "Find <ref>{d}</ref> and give the bounding box coordinates of the region."]
I_HELD = ["Please provide the bounding box coordinate of the region this sentence describes: <ref>{d}</ref>",
          "Please detect the object described as: <ref>{d}</ref>. Output its bounding box.",
          "Where is <ref>{d}</ref>? Answer with its bounding box."]
BOX_RE = re.compile(r"\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]")
END = "<|im_end|>"


def load(key):
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    path = str(XROOT / PATHS[key])
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                           bnb_4bit_use_double_quant=True,
                           llm_int8_skip_modules=[r".*vision_tower", r".*multi_modal_projector", r".*lm_head"])
    t0 = time.time()
    m = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, quantization_config=q,
                                                    attn_implementation="sdpa", device_map={"": 0}).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    n = wrap_checkpoint(list(m.model.vision_tower.encoder.layer) + list(m.model.language_model.layers))
    orig = m.model.get_image_features
    m.model._img_cache = None

    def gif(pixel_values=None, **kw):                 # one vision pass per attack step, shared by all questions
        if m.model._img_cache is not None:
            return m.model._img_cache
        return orig(pixel_values=pixel_values, **kw)
    m.model.get_image_features = gif
    proc = AutoProcessor.from_pretrained(path)
    proc.image_processor.max_patches = MAX_TILES      # attack (Pipe, grid_of) and evaluation (official processor) alike
    info = {"load_s": round(time.time() - t0, 1), "ckpt_layers": n, "fmt": "internvl", "max_tiles": MAX_TILES,
            "visual_dtypes": sorted({str(p.dtype) for p in m.model.vision_tower.parameters()}),
            "projector_dtypes": sorted({str(p.dtype) for p in m.model.multi_modal_projector.parameters()}),
            "lm_dtypes": sorted({str(p.dtype) for p in m.model.language_model.parameters()}),
            "mem_GB": round(torch.cuda.memory_allocated() / 2**30, 2)}
    return m, proc, Pr(m, proc, orig), Pipe(proc), info


class Pipe:
    """Differentiable counterpart of the official image processor (tile grid, bicubic resize, thumbnail, normalise)."""

    def __init__(self, proc, device="cuda"):
        ip = proc.image_processor
        self.th, self.tw = ip.size["height"], ip.size["width"]
        self.mean = torch.tensor(ip.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=device).view(1, 3, 1, 1)

    def __call__(self, x, grid_hw):
        rows, cols = grid_hw
        r = F.interpolate(x, size=(rows * self.th, cols * self.tw), mode="bicubic", antialias=True,
                          align_corners=False).clamp(0, 1)
        tiles = [r[..., i * self.th:(i + 1) * self.th, j * self.tw:(j + 1) * self.tw]
                 for i in range(rows) for j in range(cols)]                      # row-major, as the processor
        if len(tiles) != 1:
            tiles.append(F.interpolate(x, size=(self.th, self.tw), mode="bicubic", antialias=True,
                                       align_corners=False).clamp(0, 1))
        p = (torch.cat(tiles, 0) - self.mean) / self.std
        return p, p.shape[0]


class Pr:
    def __init__(self, m, proc, orig):
        self.m, self.proc = m, proc
        self.orig = lambda pix, n: orig(pixel_values=pix, return_dict=True)
        tok = proc.tokenizer
        self.yes = tok.encode("Yes", add_special_tokens=False)[0]
        self.no = tok.encode("No", add_special_tokens=False)[0]
        self.cache, self.checked = {}, False

    # The image is cut into up to 13 tiles (about 3300 image tokens), so the attack back-propagates one question at a
    # time to the image features instead of holding all language-model passes of a step in memory (same gradient).
    seq_grad = True

    @staticmethod
    def leaf_cache(feats):
        import types
        leaf = feats.pooler_output.detach().requires_grad_(True)
        return leaf, types.SimpleNamespace(pooler_output=leaf)

    @staticmethod
    def feat_tensor(feats):
        return feats.pooler_output

    def chat(self, q):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def grid_of(self, img):
        from transformers.models.got_ocr2.image_processing_got_ocr2 import get_optimal_tiled_canvas
        ip = self.proc.image_processor
        W, H = img.size
        cols, rows = get_optimal_tiled_canvas((H, W), (ip.size["height"], ip.size["width"]), ip.min_patches, ip.max_patches)
        if not self.checked:                       # the prompt built here must be the processor's, token for token
            enc = self.proc(text=[self.chat("x")], images=[img], return_tensors="pt")
            n = enc["pixel_values"].shape[0]
            assert n == rows * cols + (rows * cols != 1), (n, rows, cols)
            mine = self.ids("x", n)[0].cpu()
            assert mine.shape == enc["input_ids"].shape and bool((mine == enc["input_ids"]).all()), "prompt mismatch"
            self.checked = True
        return rows, cols

    def ids(self, q, n, target=None):
        key = (q, target, int(n))
        if key not in self.cache:
            p = self.proc
            img = f"{p.start_image_token}{p.image_token * p.image_seq_length * int(n)}{p.end_image_token}"
            text = self.chat(q).replace(p.image_token, img, 1)
            ids = p.tokenizer(text, return_tensors="pt")["input_ids"]
            nt = 0
            if target is not None:
                t = p.tokenizer(target, return_tensors="pt", add_special_tokens=False)["input_ids"]
                ids, nt = torch.cat([ids, t], 1), t.shape[1]
            self.cache[key] = (ids.cuda(), nt)
        return self.cache[key]

    def _fwd(self, ids, pix, keep):
        return self.m(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pix, logits_to_keep=keep,
                      use_cache=False)

    def ce(self, pix, n, q, target):
        ids, nt = self.ids(q, n, target)
        lg = self._fwd(ids, pix, nt + 1).logits[0, :-1].float()
        return F.cross_entropy(lg, ids[0, -nt:])

    def yn_logit(self, pix, n, q):
        ids, _ = self.ids(q, n)
        lp = torch.log_softmax(self._fwd(ids, pix, 1).logits[0, -1].float(), -1)
        return lp[self.yes] - lp[self.no]

    def _enc(self, img, q):
        return self.proc(text=[self.chat(q)], images=[img], return_tensors="pt").to("cuda", torch.bfloat16)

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

    # box <-> text, coordinates relative to 1000
    def parse_box(self, text, W, H):
        mm = BOX_RE.search(text)
        if not mm:
            return None
        x1, y1, x2, y2 = (float(v) for v in mm.groups())
        return [x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H]

    def box_text(self, b, W, H, grid_hw=None):
        v = [b[0] / W * 1000, b[1] / H * 1000, b[2] / W * 1000, b[3] / H * 1000]
        return "[" + ", ".join(str(int(round(min(max(t, 0), 1000)))) for t in v) + "]"

    def swap_box(self, ans, b, W, H, grid_hw=None):
        s = BOX_RE.sub(self.box_text(b, W, H), ans, count=1)
        if END not in s:
            s += END
        return s[: s.index(END) + len(END)]
