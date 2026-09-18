# DFlash Qwen3-4B Transformers preflight

Date: 2026-09-05

## Purpose

Verify the canonical DFlash local Transformers path on node12 before any
benchmark or larger replication run.

## Method

- Canonical DFlash package: `dflash==0.1.0` (PyPI wheel SHA-256
  `b3fe38d9413efc30a952c8b38b34f1dcc696ba6d7b865acbf540a34cc53afaa2`),
  installed under the scratch-only source tree.
- Target: local `Qwen/Qwen3-4B` checkpoint.
- Draft: local `z-lab/Qwen3-4B-DFlash-b16` checkpoint.
- Backend: DFlash `transformers`; target and draft were loaded in BF16 on one
  NVIDIA L40S GPU. The shared opsd virtual environment was used read-only,
  with Python 3.12.13, Torch 2.13.0+cu129, and Transformers 5.16.1.
- Deliberate baseline deviation: the upstream DFlash wheel declares
  `transformers==5.15.0`; the approved shared environment provides 5.16.1.
  The preflight establishes that this adjacent version works for this model
  pair. This is not an exact-version reproduction.

## Inference loop

The upstream `dflash generate transformers` command loaded the target and
parallel draft, applied the Qwen chat template with reasoning disabled, and
ran DFlash verification for a single greedy prompt (`temperature=0`) capped
at eight generated tokens.

## Result

Prompt: `What is 2 + 2? Answer with only the number.`

Output: `4`

The target and draft loaded successfully and the output is correct. This
clears the model/runtime preflight for a small DFlash Qwen3-4B replication on
one L40S. It does not validate benchmark accuracy, throughput, or SGLang.

## Provenance and artifacts

- Slurm job: `27410` (`COMPLETED`; 163 seconds; 1 GPU).
- Remote experiment directory:
  `/tmp/yashas.kotre/spec_decode/experiments/dflash_qwen3_4b_transformers_preflight_20260905`
- Scratch model root:
  `/tmp/yashas.kotre/spec_decode/model_staging/dflash_qwen3_4b`
- Scratch DFlash package root:
  `/tmp/yashas.kotre/spec_decode/sources/dflash-0.1.0`
- GPU accounting: 3 charged GPU-minutes (0.05 GPU-hours).
