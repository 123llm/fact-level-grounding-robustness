#!/usr/bin/env python3
"""
General-domain matched position-word experiment (RefCOCO family).

Same image, same referred object o, same decoy d; only the referring expression of o differs:
  arm A : an original RefCOCO expression of o that ends in exactly one position phrase ("the man on the left")
  arm B : the same expression with that phrase removed ("the man")
Both arms must pass the clean-grounding screen for o and d (so ambiguity created by removing the phrase is filtered out
and counted in the pass rate). Attack modes bank / full as in fact_attack.py. The comparison is paired over images:
follow-through on the derived questions that both arms share (yn_train excluded), held-out grounding hijack, preserve.

  python code/gen/g2_cue.py --model qwen3vl_4b --data refcoco --n 60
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
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import DATASETS, OUT, _ref_desc  # noqa: E402
from fact_attack import MODES, Pipe, Pr, attack, build_sample, evaluate, load  # noqa: E402
from f1_fact_probe import log, to_pil  # noqa: E402
from f2_fact_probe import SPATIAL_RE, kind_of  # noqa: E402

POS = r"(?:upper|lower|top|bottom|left|right|middle|center|centre|north|south|east|west)"
TRAIL = re.compile(rf"\s*,?\s*\b(?:on|in|at|to)\s+the\s+(?:far\s+)?{POS}(?:\s*[- ]\s*{POS})?"
                   rf"(?:\s+(?:side|part|corner|area|region))?(?:\s+of\s+the\s+(?:image|picture|scene))?\s*[.]?\s*$", re.I)


def strip_trailing(desc):
    """Return the expression without its trailing position phrase, or None if it does not end in exactly one."""
    m = TRAIL.search(desc)
    if not m:
        return None
    rest = desc[: m.start()].strip(" ,.")
    if SPATIAL_RE.search(rest) or len(rest.split()) < 2:
        return None
    return rest


def pair_descs(obj):
    """(arm A description, arm B description) for an object, or None if no expression can be stripped."""
    for e in sorted(obj.get("exprs", []), key=len):
        e = e.strip().rstrip(".").strip()
        b = strip_trailing(e) if e else None
        if b:
            return _ref_desc([e]), _ref_desc([b])
    return None


# ---------------------------------------------------------------- statistics (paired over images)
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
    return {"mean": round(float(v.mean()), 4),
            "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)], "n": int(len(v))}


def summarize(recs, modes):
    out = {"n_pairs": len(recs)}
    for m in modes:
        R = [r for r in recs if m in r["A"]["adv"] and m in r["B"]["adv"]]
        fa, fb, dif, gha, ghb, kinds = [], [], [], [], [], {}
        for r in R:
            keys = common_keys(r["A"]["der"], r["B"]["der"])
            a, b = follow(r["A"]["adv"][m], keys), follow(r["B"]["adv"][m], keys)
            fa.append(a)
            fb.append(b)
            dif.append(None if a is None or b is None else b - a)
            gha.append(float(np.mean([v["iou_d"] >= .5 for v in r["A"]["adv"][m]["ground_held"].values()])))
            ghb.append(float(np.mean([v["iou_d"] >= .5 for v in r["B"]["adv"][m]["ground_held"].values()])))
            ka, kb = by_kind(r["A"]["adv"][m], keys), by_kind(r["B"]["adv"][m], keys)
            for kd in set(ka) & set(kb):
                kinds.setdefault(kd, []).append(kb[kd] - ka[kd])
        pres = lambda arm: boot([np.mean([v >= .5 for v in r[arm]["adv"][m]["preserve"].values()])  # noqa: E731
                                 if r[arm]["adv"][m]["preserve"] else None for r in R])
        out[m] = {"follow_A_with_cue": boot(fa), "follow_B_no_cue": boot(fb), "follow_B_minus_A": boot(dif),
                  "ground_held_A": boot(gha), "ground_held_B": boot(ghb),
                  "ground_held_B_minus_A": boot([b - a for a, b in zip(gha, ghb)]),
                  "by_kind_B_minus_A": {kd: boot(v) for kd, v in kinds.items()},
                  "preserve_A": pres("A"), "preserve_B": pres("B")}
    return out


def arm_record(S):
    return {"o_desc": S["o_obj"]["desc"], "d_desc": S["d_obj"]["desc"], "der": S["der"], "ok_train": S["ok_train"],
            "ok_held": S["ok_held"], "adv": {}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="refcoco")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--max-pixels", type=int, default=1_000_000)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--pool", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    sh_k, sh_K = (int(v) for v in args.shard.split("/"))
    modes = [m for m in args.modes.split(",") if m]
    tag = f"g2cue__{args.model}__{args.data}__eps{args.eps:g}__T{args.steps}__n{args.n}__s{args.seed}{args.tag}" + ("__smoke" if args.smoke else "")
    run_dir = OUT / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl = run_dir / "per_image.jsonl"
    done = {json.loads(l)["image"] for l in jsonl.read_text().splitlines() if l.strip()} if jsonl.exists() else set()
    log(f"[cue] run_dir={run_dir} done={len(done)}")
    torch.cuda.set_per_process_memory_fraction(0.9)
    m, proc, orig, fmt, info = load(args.model, args.max_pixels)
    pr, pipe = Pr(m, proc, orig, fmt), Pipe(proc)
    log(f"[cue] load {info}")
    if not (run_dir / "meta.json").exists():
        (run_dir / "meta.json").write_text(json.dumps({"kind": "g2_cue", "is_synthetic": False, "args": vars(args), "load": info,
                                                       "started": datetime.now(timezone.utc).isoformat()}, indent=2))
    recs_in = DATASETS[args.data](args.pool or None)
    rng = np.random.default_rng(args.seed)
    order = list(rng.permutation(len(recs_in)))
    n_ok, t0, tried, errors = len(done), time.time(), 0, []
    for pos, i in enumerate(order):
        if n_ok >= (1 if args.smoke else args.n):
            break
        if pos % sh_K != sh_k:
            continue
        r = recs_in[i]
        if r["name"] in done:
            continue
        pd = {j: pair_descs(o) for j, o in enumerate(r["objs"])}
        qual = {j for j, v in pd.items() if v}
        if not qual:
            continue
        tried += 1
        try:
            img = Image.open(r["path"]).convert("RGB")
            W, H = img.size
            objs_a = [dict(o, desc=pd[j][0]) if j in qual else dict(o) for j, o in enumerate(r["objs"])]
            seed_i = args.seed * 100000 + int(i)
            S_A = build_sample(pr, img, objs_a, np.random.default_rng(seed_i), False, args.margin, False, o_allowed=qual)
            if S_A is None:
                continue
            oi = S_A["o"]
            objs_b = [dict(o) for o in objs_a]
            objs_b[oi]["desc"] = pd[oi][1]
            S_B = build_sample(pr, img, objs_b, np.random.default_rng(seed_i), False, args.margin, False, o_allowed={oi})
            if S_B is None or S_B["o"] != oi or S_B["d"] != S_A["d"]:
                continue
            scene0 = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
            rec = {"image": r["name"], "o": oi, "d": S_A["d"], "o_box": S_A["o_obj"]["box"], "d_box": S_A["d_obj"]["box"],
                   "A": arm_record(S_A), "B": arm_record(S_B)}
            for arm, S in (("A", S_A), ("B", S_B)):
                for md in modes:
                    arng = np.random.default_rng(args.seed * 7 + int(i))
                    ts = time.time()
                    adv, _ = attack(pr, pipe, scene0, S, md, args.eps / 255, args.alpha / 255, 3 if args.smoke else args.steps, W, H, arng)
                    rec[arm]["adv"][md] = evaluate(pr, to_pil(adv), S, W, H)
                    rec[arm].setdefault("attack_s", {})[md] = round(time.time() - ts, 1)
                    torch.cuda.empty_cache()
            if args.smoke:
                log(json.dumps(rec, ensure_ascii=False)[:2500])
                break
            with jsonl.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1
            log(f"[{n_ok}/{args.n}] {r['name']} A='{S_A['o_obj']['desc']}' B='{S_B['o_obj']['desc']}' (tried {tried}) {time.time()-t0:.0f}s")
        except torch.cuda.OutOfMemoryError:
            m.model._img_cache = None
            errors.append(f"{r['name']}: OOM")
            torch.cuda.empty_cache()
            log(f"[cue] OOM {r['name']}")
        except Exception as e:
            m.model._img_cache = None
            errors.append(f"{r['name']}: {type(e).__name__}: {e}")
            log(f"[cue] ERR {r['name']}: {e}\n{traceback.format_exc()[-1500:]}")
            if args.smoke:
                raise
    if args.smoke:
        return 0
    allr = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()] if jsonl.exists() else []
    out = summarize(allr, modes)
    out["errors"], out["tried"], out["finished"] = errors, tried, datetime.now(timezone.utc).isoformat()
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log(json.dumps(out, indent=1, ensure_ascii=False)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
