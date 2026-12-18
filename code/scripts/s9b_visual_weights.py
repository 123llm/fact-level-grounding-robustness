#!/usr/bin/env python3
"""Compare the vision-tower tensors of two checkpoints (all tensors whose name contains 'visual.').

For every tensor present in both with the same shape we report the maximum absolute difference divided by the
maximum absolute value of the first tensor (relative difference). Tensors with different shapes are listed.

  python s9b_visual_weights.py --a DIR_A --b DIR_B --out results/release/r2/visual_weights_<name>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open


def index(d):
    p = d / "model.safetensors.index.json"
    if p.exists():
        return json.loads(p.read_text())["weight_map"]
    f = next(d.glob("*.safetensors"))
    with safe_open(str(f), "pt") as s:
        return {k: f.name for k in s.keys()}


def get(d, wm, k):
    with safe_open(str(d / wm[k]), "pt") as s:
        return s.get_tensor(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A, B = Path(a.a), Path(a.b)
    wa, wb = index(A), index(B)
    na = {k.split("visual.", 1)[1]: k for k in wa if "visual." in k}
    nb = {k.split("visual.", 1)[1]: k for k in wb if "visual." in k}
    common = sorted(set(na) & set(nb))
    rel, ident, shape_diff = [], 0, []
    for k in common:
        x = get(A, wa, na[k]).float()
        y = get(B, wb, nb[k]).float()
        if x.shape != y.shape:
            shape_diff.append(k)
            continue
        r = float((x - y).abs().max() / (x.abs().max() + 1e-12))
        rel.append(r)
        ident += r == 0
    out = {"a": a.a, "b": a.b, "tensors_a": len(na), "tensors_b": len(nb), "common": len(common),
           "compared": len(rel), "identical": int(ident), "shape_mismatch": shape_diff,
           "rel_diff_median": float(np.median(rel)), "rel_diff_max": float(np.max(rel)),
           "rel_diff_p90": float(np.percentile(rel, 90))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
