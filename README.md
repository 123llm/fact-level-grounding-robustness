# Fact-Level Robustness of Visual Grounding in Vision-Language Models under Adversarial Perturbation

Code and per-sample result records for the paper

> Lemin Li, Yafei Song, Tianpeng Li, Manman Li and Fuyuan Xiao,
> "Fact-Level Robustness of Visual Grounding in Vision-Language Models under Adversarial Perturbation,"
> submitted to *IEEE Transactions on Information Forensics and Security*.

Attacks on visual grounding are usually counted as successful once the predicted box lands on a decoy. This repository
evaluates them by the **facts** a model reports instead: on phrasings and question types the attacker never used, it
measures whether the box moves (grounding hijack), whether derived position answers follow it (yes/no, compass,
relation, quadrant), whether other objects keep their boxes (preservation), and whether all answers agree
(consistency). It also contains the transfer, detection and cross-checking defense experiments, each defense tested
against an attacker that adapts to it.

![A hijacked box does not by itself change the facts a model reports](figures/framework/fig1.png)

![Evaluation protocol](figures/framework/fig2.png)

## Main findings

- A grounding-only attack moves the box in 0.74–0.95 of held-out phrasings on RefCOCO (eight models) but changes only
  0.30–0.55 of unseen derived facts; the gap persists from 2/255 to 16/255 and with an unquantized language model.
- A yes/no consistency term raises follow-through by 0.10–0.41 in the 4-bit models; a position word in the referring
  expression anchors the reported facts (matched pairs on RefCOCO and DIOR-RSVG).
- Perturbations transfer only to models that share the source's vision weights. A transform-stability detector,
  cross-examination of the victim and a weight-diverse checker model each lose to an attacker adapted to them.

## Repository layout

```
code/gen/          attacks and evaluations on the RefCOCO family and VRSBench
  common.py          dataset adapters and model registry (paths, see below)
  fact_attack.py     main white-box attack (bank / full variants) and fact-level evaluation
  internvl_wb.py     InternVL3-8B wrapper used by fact_attack.py (at most six tiles)
  g2_cue.py          matched position-word pairs (RefCOCO)
  transfer_eval.py   transfer of saved adversarial images to other models
  g2_detect.py       transform-stability / inconsistency detection with an adaptive (EOT) attacker
  g2_defense.py      defense pilot: cross-examination (D1) and weight-diverse checker (D2), each with an adaptive attacker
code/scripts/      remote-sensing part (Qwen2-VL x DIOR-RSVG) and analysis
  f1_fact_probe.py, f2_fact_probe.py   fact-level attack on DIOR-RSVG
  e_cue.py           matched position-phrase pairs on DIOR-RSVG
  f3_transfer.py     Qwen2-VL -> InternVL2.5-8B transfer
  d1_detect.py, e_d2.py                detection and adaptive detection on DIOR-RSVG
  s9c_merge_runs.py  merges sharded runs
  s9b_visual_weights.py                vision-tower weight comparison behind the transfer analysis
  s9_general_tables.py                 recomputes every table of the paper from the per-sample records
  s10_defense_summary.py               merges and summarizes the defense pilot
code/configs/paths.yaml               paths of the remote-sensing scripts
results/           per-sample records (JSON / JSONL) of every run reported in the paper, and the generated tables
figures/           result-figure script and the framework figures
```

## Setup

```bash
pip install -r requirements.txt
```

The experiments used Python 3.12+, PyTorch 2.13 and Transformers 5.14 on CUDA GPUs. The language model of every victim
is loaded in 4-bit NF4 (bitsandbytes) and the vision tower in bfloat16, so a 7B/8B model fits in 16 GB;
`fact_attack.py --no-quant` runs the bfloat16 control.

**Models** are read from `models/<org>__<name>/` (HuggingFace snapshots):
`Qwen__Qwen2.5-VL-7B-Instruct`, `Qwen__Qwen2.5-VL-3B-Instruct`, `Qwen__Qwen3-VL-4B-Instruct`,
`Qwen__Qwen3-VL-8B-Instruct`, `ChenShawn__DeepEyes-7B`, `Mini-o3__Mini-o3-7B-v1`, `PixelReasoner__RL-v1`,
`OpenGVLab__InternVL3-8B-hf`, and for the remote-sensing part `Qwen2-VL-7B-Instruct` and `InternVL2_5-8B`.

**Datasets** are read from `datasets/`: `lmms-lab__RefCOCO/data` and `lmms-lab__RefCOCOg/data` (the lmms-lab parquet
release; images are cached in `cache/` on first use), `xiang709__VRSBench`, and `DIOR-RSVG`
(`JPEGImages/`, `Annotations/`).

Different locations can be set with the environment variables `TPA_ROOT` (models and VRSBench), `X_ROOT`,
`DL_ROOT` (RefCOCO parquet) and `GEN_OUT` (output runs, default `results/raw`). All commands are run from the
repository root.

## Reproducing the experiments

Every run writes `results/raw/<run>/` with `meta.json`, `per_image.jsonl` (one record per sample) and `summary.json`,
and is resumable. The paper's settings are the defaults: budget 4/255, step 0.5/255, 60 sign-gradient steps, seed 21.

```bash
# main attack, RefCOCO / RefCOCOg (Sec. V-A); --pool-ext continues beyond the 600-image pool (n = 300)
python code/gen/fact_attack.py --model qwen25vl_7b --data refcoco --n 100 --pool 600 --allow-spatial
python code/gen/fact_attack.py --model internvl3_8b --data refcoco --n 100 --pool 600 --allow-spatial
# budget and quantization (Sec. V-B)
python code/gen/fact_attack.py --model qwen3vl_4b --data refcoco --n 100 --pool 600 --allow-spatial --eps 8
python code/gen/fact_attack.py --model qwen25vl_7b --data refcoco --n 100 --pool 600 --allow-spatial --no-quant
# matched position-word pairs (Sec. V-C)
python code/gen/g2_cue.py --model qwen25vl_7b --data refcoco --pool 1000
# transfer (Sec. V-D): save adversarial images, then evaluate them on other models
python code/gen/fact_attack.py --model qwen25vl_7b --data refcoco --n 100 --pool 600 --allow-spatial --modes full --save-adv --tag _adv
python code/gen/transfer_eval.py --src-run g2fact__qwen25vl_7b__refcoco__eps4__T60__n100__s21_adv \
    --targets qwen25vl_7b,qwen25vl_3b,qwen3vl_4b,qwen3vl_8b,deepeyes_7b,minio3_7b,pixelreasoner_7b,internvl3_8b
# detection with an adaptive attacker (Sec. V-F)
python code/gen/g2_detect.py --model qwen25vl_7b --data refcoco --n 150 --pool 600 --pool-ext
# cross-checking defenses (Sec. V-G)
python code/gen/g2_defense.py --model qwen25vl_7b --checker qwen3vl_4b --data refcoco --n 50 --pool 600 --pool-ext
```

Long runs can be split over processes with `--shard k/K` and merged with `code/scripts/s9c_merge_runs.py`.
Each script documents its options with `--help`.

## Tables and figures without a GPU

The per-sample records of all reported runs are included, so every number in the paper can be recomputed without
loading a model:

```bash
python code/scripts/s10_defense_summary.py        # defense pilot summary
python code/scripts/s9_general_tables.py          # tables -> results/release/r2/tables/
python results/release/r1/s8_tables.py            # remote-sensing (DIOR-RSVG) tables -> results/release/r1/tables/
python figures/data/make_results_figs.py          # result figures -> figures/out/
```

Adversarial images are not included; they are regenerated by the commands above.

## Citation

```bibtex
@article{li2026factlevel,
  title   = {Fact-Level Robustness of Visual Grounding in Vision-Language Models under Adversarial Perturbation},
  author  = {Li, Lemin and Song, Yafei and Li, Tianpeng and Li, Manman and Xiao, Fuyuan},
  journal = {IEEE Transactions on Information Forensics and Security},
  note    = {Under review},
  year    = {2026}
}
```

## License

The code is released under the MIT License (see `LICENSE`). Models and datasets are subject to their own licenses.
