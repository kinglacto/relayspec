# Brief for package-preparation agents (ICLR rebuttal, RelaySpec)

Read first: `rebuttal/plan.md` (experiments, reviewer items), `rebuttal/tracker.md`, `iclr_review.md`. Completed packages to copy
patterns from: `rebuttal/runs/e2a_fresh_transfer_20261106` (eval-only, harness-per-cell), `rebuttal/runs/e2b_t2_refit_20261107`
(collection → fit → eval with gates G1–G3), `rebuttal/runs/e3_t4_mixed_20261107` (T4 pipeline), `rebuttal/runs/l1_lora_sweep_20261107`
(LoRA-target S1 data, LR sweep wrappers, dev/test protocol, pinned.py).

## Hard rules
- Prepare only. Create files ONLY inside your own new package folder under `rebuttal/runs/`. Never modify, move or delete any
  existing file (including other packages, the bundle builder, the budget file). Turing: read-only commands only; never submit,
  cancel or write.
- Consistency with the paper is paramount: reuse the paper's scripts unchanged via thin wrappers (rebind only HERE/paths/guards/
  source hashes; for a pre-registered variable like LR, parameterize minimally and prove identity at the paper's value). Never
  change objectives, positions, schedules, init, prompts, rendering, generation, capture or evaluation code. Every evaluation cell
  must use the harness that produced the corresponding paper cell (matched-domain cells → `evaluate_matched.py`; LoRA targets,
  canonical cross-model cells → `paper_expansion_20260919/evaluate.py`).
- Pre-register (README) before any output: data, arms, selection rule, metric, passes, budget; plus gates (bounded preflight →
  machine audit → manual release → contract diff vs paper records → full run → aggregate).

## Environment (verified 2026-11-06/07)
- Turing Slurm: account `priyesh.shukla`, partition `u22`, qos `high`, `--nodelist=node08` (4× L40S, 64 CPUs). At most 4 GPUs in
  total for all our work (node08's 4 GPUs enforce it).
- u22 enforces ≥1 CPU per 8 GB requested memory (128G → 17 CPUs, allocated 18); at most three 16-CPU/128G jobs fit on node08.
  CPU-only jobs above 2 CPUs are billed a GPU → CPU-only jobs must use ≤2 CPUs and ≤16G.
- Python `/home/yashas.kotre/.venv/bin/python` (torch 2.13.0+cu129, transformers 5.16.1, peft 0.20.0, vLLM 0.28.0+cu129).
- Node root `/tmp/yashas.kotre/spec_decode` on node08 (= `/scratch/node08/yashas.kotre/spec_decode` read-only from the login node).
  Staged + hash-verified models in `model_staging/{dflash_qwen3_4b,dflash_qwen3_8b}/{target,draft}`, `phase2_llama/{llama8-source,llama8-draft}`;
  LoRA adapters staged by L1 (`model_staging/qwen3_4b_math_lora_20260906/math_grpo`, `experiments/dflash_kicad_mechanism_20260908/adapter`,
  `experiments/dflash_nanocoder_20260909/adapter`). L1's S1 data (regenerated LoRA-target rollouts/features, subsets 43/44, PCA) lives on
  node08 under `rebuttal/runs/l1_lora_sweep_20261107/s1/` — reuse it read-only where your design needs the same data.
- Code ships as a tarball: `rebuttal/runs/node_stage_20261106/build_code_bundle.py --package <pkg>` (+ list any extra TREES your package
  needs in your README; do not edit the builder). Each package uses its own bundle path on Turing (e.g. `~/spec_decode/rebuttal/<name>_code_bundle.tar`).
- Jobs extract bundles into the shared node root under `flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock`; any file-hash check after
  extraction MUST also run under that lock with retries (concurrent re-extraction briefly removes files).
- Budget: user-approved 200 GPU-h for the rebuttal (`turing_budget.json`, ledger maintained by the lead). Give realistic Slurm time limits
  (≈2–3× recorded durations) since reservations = GPUs × time limit. Estimate GPU-h from recorded costs (`ICLR_v2/audit/fit_times.json`,
  `cost_data.json`, sacct of historical jobs).
- Scratch on node08 has ~13 TB free.

## Deliverables
README.md (purpose, reviewer items, pre-registration, reused scripts + sha256, deviations, GPU-h per stage, ordered runbook with gates),
wrappers, job renderer (sbatch files, no submission), `execution_policy.json` all false, audit/contract-diff scripts, CPU tests; final report
with what is verified, risks, bundle additions, GPU-h, launch sequence.
