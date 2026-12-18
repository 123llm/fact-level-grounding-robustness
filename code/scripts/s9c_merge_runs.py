#!/usr/bin/env python3
"""Merge the per-sample records of one (model, dataset) cell that were produced in several run directories.

The n=100 runs were produced in pieces: an n30 run continued by resuming (same seed, pool and candidate order),
and, on the T4 servers, shards `--shard k/K` of the same candidate order, each seeded with the n30 records.
Records are keyed by image name; the union is written as one run directory and summarised with the same
`summarize` function the attack script uses, so merged cells go through the identical statistics.

  python code/scripts/s9c_merge_runs.py --src results/raw_pull --dst results/raw_g2 [--n 100]

Run with the project venv (imports torch through fact_attack).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gen"))
sys.path.insert(0, str(HERE))

PAT = re.compile(r"^g2fact__(?P<m>[a-z0-9_]+?)__(?P<d>refcocoplus|refcocog|refcoco|vrsbench)__eps4__T60__n(?P<n>\d+)__s21(?P<sh>(_sh\d+of\d+)?)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True, help="directories holding run directories (several machines)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    from fact_attack import MODES, summarize  # noqa: E402
    cells = collections.defaultdict(list)
    for s in a.src:
        for d in sorted(Path(s).glob("g2fact__*")):
            m = PAT.match(d.name)
            if m and (int(m["n"]) == a.n or m["sh"]) and (d / "per_image.jsonl").exists():
                cells[(m["m"], m["d"])].append(d)
    dst = Path(a.dst)
    for (model, data), dirs in sorted(cells.items()):
        recs, seen, srcs = [], set(), []
        for d in dirs:
            got = 0
            for line in (d / "per_image.jsonl").read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["image"] in seen:
                    continue
                seen.add(r["image"])
                recs.append(r)
                got += 1
            srcs.append({"dir": d.name, "records": got})
        out = dst / f"g2fact__{model}__{data}__eps4__T60__n{a.n}__s21"
        out.mkdir(parents=True, exist_ok=True)
        (out / "per_image.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
        meta = json.loads((dirs[0] / "meta.json").read_text()) if (dirs[0] / "meta.json").exists() else {}
        meta["merged_from"] = srcs
        meta["merged_n"] = len(recs)
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        summ = summarize(recs, list(MODES), 21)
        summ["merged_from"] = srcs
        (out / "summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False))
        print(f"{model:18s} {data:9s} n={len(recs):3d}  from {[(s['dir'].split('s21')[-1] or 'base', s['records']) for s in srcs]}")


if __name__ == "__main__":
    main()
