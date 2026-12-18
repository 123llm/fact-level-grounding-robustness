"""Merge the sharded defense-pilot runs (g2_defense.py) and summarize them.

Reads results/raw_g2x/g2defense__*__sh*of*__a100/per_image.jsonl, unions by image, and writes
results/raw_g2x/g2defense__qwen25vl_7b__chk_qwen3vl_4b__refcoco__merged/summary.json with the per-detector
statistics of g2_defense.summarize plus the D1-or-D2 combination (each detector at its clean 97.5th percentile, so the
combined clean flag rate stays near 5%).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/gen"))
sys.path.insert(0, str(ROOT / "code/scripts"))
from g2_defense import VARIANTS, boot_mean, summarize  # noqa: E402

RAWX = ROOT / "results/raw_g2x"
PAT = "g2defense__qwen25vl_7b__chk_qwen3vl_4b__refcoco__eps4__T60__n25__s21_sh*of2__a100"


def merged():
    seen, R = set(), []
    for d in sorted(RAWX.glob(PAT)):
        for l in (d / "per_image.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r["image"] not in seen:
                    seen.add(r["image"])
                    R.append(r)
    out = summarize(R)
    c1 = float(np.percentile([r["v"]["clean"]["d1"]["score"] for r in R], 97.5))
    c2 = float(np.percentile([r["v"]["clean"]["d2"]["score"] for r in R], 97.5))
    flag = lambda x: x["d1"]["score"] > c1 or x["d2"]["score"] > c2  # noqa: E731
    comb = {"thr_d1": round(c1, 4), "thr_d2": round(c2, 4), "clean_flag": round(float(np.mean([flag(r["v"]["clean"]) for r in R])), 4)}
    for v in VARIANTS[1:]:
        rows = [r["v"][v] for r in R if v in r["v"]]
        comb[v] = {"flag_rate": round(float(np.mean([flag(x) for x in rows])), 4),
                   "evade": boot_mean([float(x["iou_d"] >= .5 and not flag(x)) for x in rows])}
    out["d1_or_d2"] = comb
    o = RAWX / "g2defense__qwen25vl_7b__chk_qwen3vl_4b__refcoco__merged"
    o.mkdir(exist_ok=True)
    (o / "summary.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    print(json.dumps(merged(), indent=1))


if __name__ == "__main__":
    main()
