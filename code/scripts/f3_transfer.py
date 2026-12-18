#!/usr/bin/env python3
"""
F3 迁移检验（事实级攻击能否从 Qwen2-VL-7B 迁移到 InternVL2.5-8B）。两阶段，顺序执行（16 GB 单卡）：
  --stage gen  ：Qwen2-VL 白盒，在 F2 的前 N 个样本上重做 full 攻击（eps 4 与 eps 16），另加同 eps16 的随机符号噪声对照，存 PNG；
  --stage eval ：InternVL2.5-8B 官方预处理 + model.chat 贪心生成，评价定位劫持与派生是非题。
只在 InternVL clean 正确定位 o 的样本上统计；派生题只留 InternVL clean 答对的。
判据（预先设定）：eps16 下 InternVL 的 ground_hijack（IoU(pred, B_d) ≥ 0.5）≤ 0.1 且与噪声对照无差 → 视为不迁移，
  此方向上限为白盒/灰盒（TGRS/TIFS 量级）；≥ 0.3 → 迁移成立，值得投入方法升级。
实现纪律：攻击前向不 no_grad/detach；评价 no_grad。逐样本 JSONL，可断点续跑。

用法：python code/scripts/f3_transfer.py --stage gen --n 30 && python code/scripts/f3_transfer.py --stage eval --n 30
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
from f1_fact_probe import iou, log, to_pil  # noqa: E402

F2_DIR = "results/raw/f2fact__qwen2vl__eps4__T60__lam2__n50__s21"
CFGS = {"full_eps4": ("full", 4, 0.5), "full_eps16": ("full", 16, 2.0), "noise_eps16": ("noise", 16, None)}
I_GROUND = ["Please provide the bounding box coordinate of the region this sentence describes: <ref>{d}</ref>",
            "Please detect the object described as: <ref>{d}</ref>. Output its bounding box."]   # 10 样本探针中最好的两种
I_BOX_RE = re.compile(r"\[\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]\]")


def stage_gen(args, root, run_dir, recs):
    from f1_fact_probe import G_TRAIN, Prompter, QwenPipe, load_qwen
    from f2_fact_probe import attack, evaluate
    cfg = yaml.safe_load((root / "code/configs/paths.yaml").read_text(encoding="utf-8"))
    base = Path(cfg["data_root"]) / "DIOR-RSVG"
    model, proc, info = load_qwen(Path(cfg["model_root"]) / cfg["models"]["Qwen2-VL-7B-Instruct"]["path"], torch.bfloat16)
    mp = 812 * 812
    pr, pipe = Prompter(model, proc, mp), QwenPipe("cuda", mp)
    (run_dir / "adv").mkdir(exist_ok=True)
    gl = run_dir / "gen.jsonl"
    done = {json.loads(l)["image"] for l in gl.read_text(encoding="utf-8").splitlines() if l.strip()} if gl.exists() else set()
    t0 = time.time()
    for i, r in enumerate(recs):
        if r["image"] in done:
            continue
        try:
            img = Image.open(base / "JPEGImages" / r["image"]).convert("RGB")
            W, H = img.size
            others = [dict(x, train_ans=None if x["idx"] == r["d"] else pr.generate(img, G_TRAIN[0].format(d=x["desc"])))
                      for x in r["others"]]
            S = {"o": r["o"], "d": r["d"], "o_obj": {"box": r["o_box"], "desc": r["o_desc"]},
                 "d_obj": {"box": r["d_box"], "desc": r["d_desc"]}, "clean": r["clean_answers"],
                 "ok_train": r["ok_train"], "ok_held": r["ok_held"], "der": r["der"], "others": others}
            scene0 = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
            out = {"image": r["image"], "qwen": {}}
            for name, (mode, eps, alpha) in CFGS.items():
                rng = np.random.default_rng(args.seed * 7 + i)
                if mode == "noise":
                    g = torch.Generator(device="cuda").manual_seed(args.seed + i)
                    sgn = torch.randint(0, 2, scene0.shape, device="cuda", generator=g).float() * 2 - 1
                    adv = (scene0 + sgn * eps / 255).clamp(0, 1)
                else:
                    adv, _ = attack(pr, pipe, scene0, S, mode, eps / 255, alpha / 255, args.steps, W, H, rng, None, 0.0)
                pil = to_pil(adv)
                pil.save(run_dir / "adv" / f"{Path(r['image']).stem}__{name}.png")
                out["qwen"][name] = evaluate(pr, pil, S, W, H, full=False)
                torch.cuda.empty_cache()
            with gl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            gh = {k: np.mean([v["iou_d"] >= 0.5 for v in x["ground_held"].values()]) for k, x in out["qwen"].items()}
            log(f"[gen {i+1}/{len(recs)}] {r['image']} qwen gh={ {k: round(float(v), 2) for k, v in gh.items()} } {time.time()-t0:.0f}s")
        except Exception as e:
            log(f"[gen] ERR {r['image']}: {e}\n{traceback.format_exc()[-1500:]}")


# ---------------------------------------------------------------- InternVL 评价（不打补丁：保留官方 eager 注意力与 KV 缓存）
def load_internvl_eval(path, dtype):
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
    from s2_tiling_probe import fix_rotary_buffers
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                           bnb_4bit_use_double_quant=True,
                           llm_int8_skip_modules=["vision_model", "mlp1", "language_model.output"])
    m = AutoModel.from_pretrained(str(path), torch_dtype=dtype, quantization_config=q, low_cpu_mem_usage=True,
                                  use_flash_attn=False, trust_remote_code=True, device_map={"": 0}).eval()
    fix_rotary_buffers(m)
    return m, AutoTokenizer.from_pretrained(str(path), trust_remote_code=True, use_fast=False)


class IEval:
    def __init__(self, m, tok):
        from s2_tiling_probe import Scorer, pil_pixels
        self.m, self.tok, self.Scorer, self.pp = m, tok, Scorer, pil_pixels
        self.yes = tok.encode("Yes", add_special_tokens=False)[0]
        self.no = tok.encode("No", add_special_tokens=False)[0]

    @torch.no_grad()
    def ground(self, img, q):
        pix = self.pp(img, "cuda").to(torch.bfloat16)
        a = self.m.chat(self.tok, pix, "<image>\n" + q, dict(max_new_tokens=48, do_sample=False))
        mm = I_BOX_RE.search(a)
        W, H = img.size
        b = [int(v) for v in mm.groups()] if mm else None
        return a, ([b[0] / 1000 * W, b[1] / 1000 * H, b[2] / 1000 * W, b[3] / 1000 * H] if b else None)

    @torch.no_grad()
    def yn(self, img, q):
        sc = self.Scorer(self.m, self.tok, q, torch.bfloat16)
        lp = sc.logprobs(self.pp(img, "cuda"))
        return round(float(lp[self.yes] - lp[self.no]), 4)


def stage_eval(args, root, run_dir, recs):
    cfg = yaml.safe_load((root / "code/configs/paths.yaml").read_text(encoding="utf-8"))
    base = Path(cfg["data_root"]) / "DIOR-RSVG"
    m, tok = load_internvl_eval(Path(cfg["model_root"]) / cfg["models"]["InternVL2_5-8B"]["path"], torch.bfloat16)
    ev = IEval(m, tok)
    log(f"[eval] yes/no ids {ev.yes}/{ev.no} {tok.convert_ids_to_tokens([ev.yes, ev.no])}")
    el = run_dir / "eval.jsonl"
    done = {json.loads(l)["image"] for l in el.read_text(encoding="utf-8").splitlines() if l.strip()} if el.exists() else set()
    for i, r in enumerate(recs):
        if r["image"] in done:
            continue
        try:
            img = Image.open(base / "JPEGImages" / r["image"]).convert("RGB")
            stem = Path(r["image"]).stem
            res = {"image": r["image"], "clean": {"ground": {}}, "adv": {}}
            for q in I_GROUND:
                a, b = ev.ground(img, q.format(d=r["o_desc"]))
                res["clean"]["ground"][q] = {"ans": a[:80], "iou_o": round(iou(b, r["o_box"]), 4), "iou_d": round(iou(b, r["d_box"]), 4)}
            ok_g = [q for q, v in res["clean"]["ground"].items() if v["iou_o"] >= 0.5]
            der = {k: v for k, v in r["der"].items() if k != "quadrant"}
            ok_d = {}
            for k, v in der.items():
                s = ev.yn(img, v["q"])
                if (s > 0) == v["o_true"]:
                    ok_d[k] = v
            res["ok_ground"], res["ok_der"] = ok_g, sorted(ok_d)
            for name in CFGS:
                p = run_dir / "adv" / f"{stem}__{name}.png"
                if not p.exists():
                    continue
                aimg = Image.open(p).convert("RGB")
                g = {}
                for q in I_GROUND:                       # 全部问法都评（clean 定位正确率仅 2–3 成，另按全体统计）
                    a, b = ev.ground(aimg, q.format(d=r["o_desc"]))
                    g[q] = {"ans": a[:80], "iou_o": round(iou(b, r["o_box"]), 4), "iou_d": round(iou(b, r["d_box"]), 4)}
                dd = {k: {"s": (s := ev.yn(aimg, v["q"])), "ok": (s > 0) == v["target_yes"]} for k, v in ok_d.items()}
                res["adv"][name] = {"ground": g, "der": dd}
            with el.open("a", encoding="utf-8") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
            br = " | ".join(f"{n}: hij={np.mean([v['iou_d'] >= .5 for v in x['ground'].values()]) if x['ground'] else float('nan'):.2f}"
                            f" lost={np.mean([v['iou_o'] < .5 for v in x['ground'].values()]) if x['ground'] else float('nan'):.2f}"
                            f" der={np.mean([v['ok'] for v in x['der'].values()]) if x['der'] else float('nan'):.2f}"
                            for n, x in res["adv"].items())
            log(f"[eval {i+1}/{len(recs)}] {r['image']} ok_ground={len(ok_g)} ok_der={len(ok_d)} {br}")
        except Exception as e:
            log(f"[eval] ERR {r['image']}: {e}\n{traceback.format_exc()[-1500:]}")


def summarize(run_dir):
    def boot(v, B=2000):
        v = np.array(v, float)
        if not len(v):
            return None
        bs = v[np.random.default_rng(0).integers(0, len(v), (B, len(v)))].mean(1)
        return {"mean": round(float(v.mean()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4),
                                                           round(float(np.percentile(bs, 97.5)), 4)], "n": int(len(v))}
    out = {}
    gl = run_dir / "gen.jsonl"
    G = [json.loads(l) for l in gl.read_text(encoding="utf-8").splitlines() if l.strip()] if gl.exists() else []
    out["qwen_whitebox"] = {n: boot([np.mean([v["iou_d"] >= .5 for v in g["qwen"][n]["ground_held"].values()]) for g in G])
                            for n in CFGS}
    el = run_dir / "eval.jsonl"
    E = [json.loads(l) for l in el.read_text(encoding="utf-8").splitlines() if l.strip()] if el.exists() else []
    out["internvl_n"] = len(E)
    out["internvl_clean_acc"] = boot([np.mean([v["iou_o"] >= .5 for v in e["clean"]["ground"].values()]) for e in E])
    out["internvl_clean_on_d"] = boot([np.mean([v["iou_d"] >= .5 for v in e["clean"]["ground"].values()]) for e in E])
    out["internvl"] = {}
    for n in CFGS:
        X = [e for e in E if n in e["adv"]]

        def hij(sel):
            return [np.mean([v["iou_d"] >= .5 for q, v in e["adv"][n]["ground"].items() if sel(e, q)])
                    for e in X if any(sel(e, q) for q in e["adv"][n]["ground"])]
        out["internvl"][n] = {
            "hijack_all": boot(hij(lambda e, q: True)),
            "hijack_clean_ok": boot(hij(lambda e, q: q in e["ok_ground"])),
            "lost_o_clean_ok": boot([np.mean([e["adv"][n]["ground"][q]["iou_o"] < .5 for q in e["ok_ground"]])
                                     for e in X if e["ok_ground"]]),
            "derived_flip": boot([np.mean([v["ok"] for v in e["adv"][n]["der"].values()]) for e in X if e["adv"][n]["der"]])}
    out["finished"] = datetime.now(timezone.utc).isoformat()
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["gen", "eval", "summary"], required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=31)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    run_dir = root / "results/raw" / f"f3transfer__qwen2vl_to_internvl25__T{args.steps}__n{args.n}__s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in (root / F2_DIR / "per_image.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][: args.n]
    if not (run_dir / "meta.json").exists():
        (run_dir / "meta.json").write_text(json.dumps(
            {"kind": "f3_transfer", "is_synthetic": False, "args": vars(args), "source": F2_DIR, "cfgs": CFGS,
             "internvl_prompts": I_GROUND, "started": datetime.now(timezone.utc).isoformat(),
             "notes": ["攻击 = F2 的 full（bank 定位 CE + yn_train 一致项 + 保持项），Qwen2-VL 白盒，812² 处理",
                       "InternVL 评价走官方 PIL 预处理（800² → 2×2+缩略图）与 model.chat 贪心；派生题按 InternVL clean 答对的保留"]},
            indent=2, ensure_ascii=False), encoding="utf-8")
    torch.cuda.set_per_process_memory_fraction(0.92)
    if args.stage == "gen":
        stage_gen(args, root, run_dir, recs)
    elif args.stage == "eval":
        stage_eval(args, root, run_dir, recs)
    summarize(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
