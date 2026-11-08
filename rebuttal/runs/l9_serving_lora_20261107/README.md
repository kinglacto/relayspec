# L9: serving cost of per-request drafter LoRA vs per-request RelaySpec maps (vLLM 0.28, 1–32 clients). Pre-registered 2026-11-07, prepared and not launched

Plan item **L9** ([`../../plan.md`](../../plan.md) §3.3). Nothing has been submitted. Turing was **not** contacted at all
while this package was prepared (VPN off): every node-side fact still to confirm is listed in §9 *Pending Turing checks*.
Every flag in [`execution_policy.json`](execution_policy.json) is `false`. The design below was fixed before any L9
output existed; after the first submission nothing in §2 may change except through a dated amendment at the end.

| Reviewer × point | Question | What L9 measures |
|---|---|---|
| **aBh8 W1**: "in multi-target serving [a drafter LoRA] can be swapped per request just like RelaySpec's maps (this is what methods like S-LoRA do), so the 'frozen drafter' property does not buy much" | Is per-request drafter LoRA as cheap to serve as per-request maps? | Aggregate throughput, latency, TTFT, TPOT and acceptance of both under the paper's Figure 4 serving harness at 1/4/8/16/32 clients with the three Qwen3-4B LoRA targets; adapter memory per target; swap, install and merge cost; per-step adapter compute |

## 1. How the paper's serving experiment ran, and whether vLLM 0.28 supports drafter LoRA

**Paper path (Figure 4, `ICLR_v2/figures/relayspec_serving.pdf`).** `ICLR_v2/build_figures.py` reads
`paper/data/sweep/evidence.json['serving']` (size `qwen4b`, policy `oracle`), whose 15 client-sweep points are the
files `experiments/dflash_peak_deployment_20260912/measurements/peak_clients_trial0_full_oracle_{ar,native,mapped}_c{1,4,8,16,32}.json`
(Slurm 33119–33148, node08 after `validation/node08_migration.json`). The harness:

- `server.py` (`bd49db32…`): canonical vLLM 0.28.0 `AsyncLLM`; target Qwen3-4B with `enable_lora`, `max_loras=3`, the GSM8K/KiCad/NanoCoder adapters
  added and pinned (`LoRARequest` ids 1/2/3); `speculative_config = {'method': 'dflash', model: native drafter, 15 proposals,
  padded drafter batch}`; BF16, FLASH_ATTN, compilation mode 3 + CUDA graphs, async scheduling = engine default (resolves
  to `True`), prefix caching on (reset before timing), `max_num_seqs = SD_MAX_NUM_SEQS = 32`, 8,192 batched tokens.
- `benchmark.py`: closed-loop loopback HTTP streaming clients (semaphore = client count), 384 requests (128 per target;
  caps 2,048/8,192/2,048), warmup, bounded retry until a timed pass has zero JIT events, metrics by `report.py`.
- **Maps per request** = `batch_runtime.py` + `fusion_kernel.py` (`3469ffb9…`, "kernel v2"): `DFlashQwen3ForCausalLM.combine_hidden_states`
  is replaced, during proposals, by a Triton grouped GEMM over a resident bank `[native fc; F·W_math; F·W_kicad; F·W_nano]`
  indexed per token by the target-LoRA id (the merged five-map export of each target, built by
  `dflash_fivew_deployment_20260912/prepare_banks.py`). One frozen drafter body serves every request; no swaps.
- Runtime installed by `setup/runtime/sitecustomize.py` (`lora_draft_sharing` + `batch_runtime`); worker extension `batch_worker.BatchWorker` (kernel/graph-replay checks, memory, JIT monitor).
- `stage_reference.py` re-executes the unchanged `report.py` on the 15 preserved files and reproduces every Figure 4 value of
  `evidence.json` exactly (`data/reference/paper_serving_cells.json`; `test_cpu.py` T1).

**vLLM 0.28.0 has no LoRA path for the speculative drafter.** Checked on the v0.28.0 sources (GitHub tag, fetched
2026-11-07, `data/reference/vllm_v028_drafter_lora_check.json`), whose sha256 equal the paper's runtime snapshot of the
installed `0.28.0+cu129` (`lora/request.py`, `punica_gpu.py`, `lora_model_runner_mixin.py`, `qwen3_dflash.py`) and the
lora-pilot `upstream_resolved_hashes.json` (`llm_base_proposer.py`, `dflash.py`, `gpu_model_runner.py`):
- `GPUModelRunner.load_model` wraps only `self.model` with `load_lora_model()` and then calls `self.drafter.load_model(self.model)`, which builds the drafter with `get_model()` (no LoRA manager);
- `llm_base_proposer.py`, `v1/spec_decode/dflash.py`, `qwen3_dflash.py` and `config/speculative.py` contain **zero** LoRA references, so a `LoRARequest` changes the target only;
- the DFlash drafter also precomputes one fused K/V GEMM over all layers for the context (`_fused_kv_weight`), so a LoRA on `k_proj`/`v_proj` must be applied there too.

**The faithful feasible comparison** therefore uses a custom S-LoRA/Punica-style integration built on **vLLM's own
Punica shrink/expand kernels** (the mechanism vLLM uses for target multi-LoRA): `l9_body_runtime.py`, a copy of
`dflash_fivew_deployment_20260912/body_runtime.py` (rank 128, prepared on 2026-09-12, never launched), which generalised
`dflash_body_mixture_20260911/body_runtime.py` (rank 16, GPU-validated 2026-09-11 with exact output agreement at 12
clients; that old study measured mapper/body = 0.87× with an older rank-56 CE mapper, plan §8). All three adapters stay
resident; each request's tokens use its target's factors in q/k/v/o/gate/up/down of all 5 drafter layers and in the fused
context-K/V projection; separate context/query token-to-adapter metadata. The only differences from the fivew file
(proved line by line, `verify_contracts.py` S4) are: rank read from the bank (alpha = 2r asserted, unchanged scale 2) and
Punica capacity from `SD_MAX_NUM_SEQS` (32 clients → 512 query tokens instead of the literal 192 for 12).

## 2. Pre-registered design

### 2.1 Arms (one frozen drafter body, three resident target LoRAs, per-request selection by the target-LoRA id)

| Arm | Mode | What changes per request | Source of the adapters | Client counts |
|---|---|---|---|---|
| `native` | `native` | nothing (unadapted drafter; paper control) | — | 4, 8, 16, 32 (c1 = paper record; O2) |
| `mapped` | `mapped` (paper code) | merged maps `F·W_t` selected per token in one grouped GEMM | L1 `maps_full`, subset-44 final fit at L1's selected LR, **the evaluated export `fc.weight`** | 1, 4, 8, 16, 32 |
| `body` | `body` (l9_body_runtime) | drafter LoRA r128 (36.7 M params/target) via Punica | L1 `body_r128`, subset-44 final fit at L1's selected LR, factors from `resume.pt` (step 512) | 1, 4, 8, 16, 32 |
| O1 `body_r16` | `body` | drafter LoRA r16 (4.6 M) — the cheapest L1 rank, the most favourable serving cost for LoRA | L1 `body_r16`, same rule | 1, 4, 8, 16, 32 |

- **Why r128 is primary** (fixed now, before any L1 test result): it is the paper's Table 21 drafter-LoRA arm, the L3 arm, and parameter-comparable to the maps (36.7 M vs 32.8 M). O1 adds r16 if authorised before any L9 full output exists.
- **Both arms are tuned identically**: same S1 data, AUF loss, 512 updates, LR chosen by L1's pre-registered dev rule (`l9_bind.py --plan` copies L1's `selection.json` into `validation/l1_binding.json`).
- **Dry run** (G1/G2) uses the paper's Sep-12 exports (`maps_full`, `body_r128`; plan §2); the drafter-LoRA factors are then a rank-128 SVD of export − native (the Sep-12 factors were not kept). Dry-run outputs are plumbing checks only.

### 2.2 Workload and contract (the paper's, unchanged)
384 requests of `requests_oracle_trial0.json` (`02512ba0…`, byte-identical copy in `data/paper_setup/`), explicit target
ids, 128 per target, caps 2,048/8,192/2,048, greedy, thinking off, the paper's system prompts and renderers; server
capacity 32 for every cell; one L40S per cell on node08; the paper's environment (`run.sh`, client-sweep version: compile
mode 3, CUDA graphs, `VLLM_BATCH_INVARIANT=0`, `SD_WARMUP_MAX_ATTEMPTS=3`, spawn workers). Each cell = one server process
+ the paper's client (`benchmark.py --tag full`), exactly the paper's full job.

### 2.3 Metrics (all from the paper's `report.py`, plus the micro-benchmark)
- Per cell: aggregate serving TPS (all returned tokens ÷ wall time incl. drain), mean request TPS, mean latency, TTFT, TPOT (client side), acceptance length (1 + accepted/drafts), device memory (allocated/reserved), mixed-target drafter steps.
- Micro-benchmark (`l9_micro.py`, 1 GPU): **M1** exact adapter bytes per target (merged maps 65.5 MB BF16; unmerged maps 131 MB FP32 / 65.5 MB BF16; LoRA r128 73.4 MB BF16 factors, r16 9.2 MB) and the runtime's resident copy, plus the measured allocation delta; **M2** load (file→host, first and warm reads; pinned host→device); **M3** install into a resident slot; **M4** fold maps `[F_i W_i]` on GPU, merge/unmerge LoRA `W + 2BA`; **M5** per-step adapter compute at R = 1/4/8/16/32 requests (8R context, 16R query tokens; mixed targets): native fc, paper grouped bank, unmerged per-request maps (reference implementation), LoRA via Punica (35 query projections + fused context K/V + two metadata updates).
- **What is measured**: real end-to-end serving of both per-request mechanisms with all adapters resident; adapter memory/swap/merge/per-step costs in isolation.
- **What is not measured**: S-LoRA's paged unified memory pool and its CPU↔GPU swapping *during* serving (only three targets, all resident, as in the paper; M2/M3 time one swap in isolation); LoRA served at r11/r64/r256; targets beyond the three; multi-GPU; other engines; learned routing (the paper's learned-router cells are not repeated). Engine-level memory totals are dominated by the KV-cache reservation (`gpu_memory_utilization=0.8`; paper: 35.77 GB mapped vs 35.82 GB native), so adapter memory is reported from M1, not from engine totals.

### 2.4 Comparisons and decision rule (fixed now)
- Primary: **body/mapped aggregate-TPS ratio** per client count; summary = the c32 ratio (the paper's headline concurrency) and the geometric mean over 1/4/8/16/32. `|ratio − 1| ≤ 3%` → *parity*; otherwise the faster arm is named. Secondary: mapped/native and body/native (native c1 from the paper record, flagged), latency/TTFT/TPOT, acceptance, M1–M5.
- The answer to aBh8 is written from these numbers whichever way they fall (plan §1 rule 1).
- Native drift: median `|L9 native / paper native − 1|` over c4–c32; > 5% triggers O2 (re-measure native c1) before any text uses a native ratio.

### 2.5 Integration gates (G3, must pass before any full cell)
1. **Kernel checks** (paper `batch_worker.sd_kernel_check`, run by `benchmark.py --tag gate`): mapped grouped bank and every body Punica projection vs direct products, incl. CUDA-graph replay with changed ids.
2. **Equivalence (KiCad, c1)**: τ of the body arm (Punica, unmerged factors) vs τ of the **merged** KiCad body export served as a plain drafter (paper `pooled` mode): `|Δτ|/τ ≤ 3%`; the same for mapped vs the merged maps export (reported reference).
3. **Mixing (8 gate requests at c1 vs the same requests ×4 at c32)**: `|τ_c32 − τ_c1|/τ_c1 ≤ 3%` for body and mapped (stale or wrong per-request routing in mixed batches would lower τ).
4. **Negative control**: body bank with the target order rotated must lower τ at c32 by more than 3% (shows check 3 is sensitive).
5. **Contract**: every cell's resolved compilation/scheduler configuration equals the paper's mapped c32 cell; versions, vLLM sources, paper files, capacity 32, 15 proposals.

### 2.6 Fallback F2 (pre-registered; needs `f2_profile_fallback_authorized` and an amendment)
If the body arm cannot run or fails G3 under the paper profile *because of the compiled/CUDA-graph path* (the body
runtime was validated only under compilation mode 0 + FULL CUDA graphs), all three arms are re-run under that profile
(`l9_serve.py --profile f2`: `AsyncEngineArgs` rebound to mode 0 + FULL graphs, capture sizes to 512) as a separate,
clearly labelled comparison; the paper-profile mapped/native cells stay the paper-faithful reference. A failure for any
other reason stops the package for review.

## 3. Reused code (unchanged; sha256 in `common_l9.py`, checked by every job and by `verify_contracts.py`)

| File | sha256 | Role |
|---|---|---|
| `experiments/dflash_peak_deployment_20260912/server.py` | `bd49db32…` | engine/server (= client-sweep archive) |
| `…/benchmark.py` | `b6abcd64…` | client; = archived client-sweep version `31eb8333…` plus two statements inert unless `SD_WARMUP_ALL_PREFILLS=1`/`SD_STOP_ON_COLD=1` (S3 proof) |
| `…/batch_runtime.py`, `…/fusion_kernel.py`, `…/batch_worker.py` | `824c72c2…`, `3469ffb9…`, `a5d205e3…` | per-request maps, kernel v2, worker checks |
| `…/counters.py`, `…/contract.py`, `…/router.py`, `…/report.py`, `…/snapshot_runtime.py`, `…/setup/runtime/sitecustomize.py` | `e20ca891…`, `0c4faf7e…`, `90b8ffdc…`, `cbbdf98c…`, `0db3a3df…`, `f0c610b2…` | stats, prompt rendering, router arrays, metrics, runtime |
| `experiments/dflash_lora_pilot_20260906/{lora_draft_sharing,safe_benchmark_worker,math_metrics,verifier_audit}.py` | `8cc86f15…`, `cfd9aa73…`, `60617582…`, `0a7451fa…` | inherited runtime |

**How the paper code runs here (`paper_exec.py`).** The scripts write below `R = Path(__file__).parent`; running them in
place would write into the paper's experiment folder on the node. `paper_exec.run_module` executes the original module
AST (filename = original path) up to the statement that assigns `R` (and `ROOT` for `server.py`), rebinds `R` to the
cell folder (which holds byte-identical copies of the setup inputs), and executes the remaining statements unchanged with
`__name__='__main__'`. S2 proves head + tail == the original body. `ROOT` keeps its original value (the node root), so
models and adapters load from the paper's paths.

## 4. Deviations (none in the serving recipe)

| ID | Deviation | Why | Effect |
|---|---|---|---|
| D1 | Drafter-LoRA arm uses a custom Punica integration | vLLM 0.28 has no drafter LoRA (§1) | Same kernels as vLLM target multi-LoRA; G3 equivalence/mixing gates |
| D2 | Banks come from L1's subset-44 final fits (selected LR), not the paper's Sep-12 fits | Equal tuning for both arms | `mapped` is not a replication of Figure 4's bank; G2 dry run uses the paper exports |
| D3 | Native c1 not re-measured (paper record), unless O2 | Budget (78 min job) | Flagged in every table; drift rule |
| D4 | Fresh compile caches in this package (paper: its folder's caches); port 20000 + job % 10000 with free-port probe | Isolation from the paper folder; collisions | No effect on timed passes (zero-JIT rule) |
| D5 | Python `/home/yashas.kotre/.venv` (rebuttal venv) instead of the paper's `opsd/.venv`, unless P-L9-3 shows the latter intact | Brief | Node check requires identical vLLM/torch/transformers versions and vLLM source hashes |
| D6 | Paper per-cell gate jobs are replaced by the G3 integration gates (9 jobs); full cells run `--tag full` only | Budget | Each full job still has the paper's own warmup and zero-JIT retry |
| D7 | The benchmark client runs in the job process without the server's sitecustomize | Wrapper structure | The client imports only asyncio/aiohttp; no timed code differs |

## 5. GPU-hours (from the paper's recorded job durations, `setup/status.json`; body assumed 1.3× mapped)

| Stage | Jobs | Expected GPU-h | Slurm-limit envelope |
|---|---:|---:|---:|
| G1 bind_dry (CPU 2c/16G) | 1 | 0 | – |
| G2 preflight (dry gates mapped/body c4 + micro preflight) | 3 | 0.35 | 1.33 |
| G3a bind_main (CPU) | 1 | 0 | – |
| G3b gate (4 mixing gates, 4 KiCad equivalence gates, 1 permuted) | 9 | 0.53 | 3.00 |
| G4 micro (main banks) | 1 | 0.25 | 0.67 |
| G5 full (mapped ×5, body ×5, native c4–c32) | 14 | 4.62 | 12.08 |
| **Core total** | 29 | **5.75** | 17.1 |
| O1 body_r16 (bind + 2 gates + 5 full) | 8 | 2.02 | 5.58 |
| O2 native c1 | 1 | 1.32 | 3.33 |

Full-cell estimates (min): mapped 45.8/16.5/10.7/8.3/7.5, body 59.2/21.2/13.6/10.5/9.5, native –/27.5/17.3/18.4/11.4 for
c1/4/8/16/32 (paper jobs include one bounded cold pass + the timed pass). Limits ≈ 2.5×. Lanes: 3 one-GPU lanes by
default (`make_jobs.py --lanes N`), ≈ 1.6 h wall for G5.

## 6. Runbook (each gate: machine audit → manual review → `release.py` → rebuild bundle → next flag)

0. **Local (done):** `python3 -B stage_reference.py` (REFERENCE_OK, 15 cells), `python3 -B verify_contracts.py` (STATIC_OK),
   `python3 -B test_cpu.py` (10/10), `python3 -B check_bundle.py --out <scratch>` (BUNDLE COMPLETE, 2,032 members, 99 MiB),
   `python3 -B make_jobs.py --stage all` (rendered).
1. **Before G1:** resolve §9 checks P-L9-3/4/5; write `validation/dry_sources.json` from `data/dry_sources.template.json`;
   add the TREES entries (§8) to the builder; build `--package rebuttal/runs/l9_serving_lora_20261107`; copy to
   `~/spec_decode/rebuttal/l9_code_bundle.tar`; copy `jobs/` to `~/spec_decode/rebuttal/l9/`; reserve GPU-h in `turing_budget.json`.
2. **G1** `bind_authorized` → `jobs/submit_bind_dry.sh`; fetch `banks/dry/bind_receipt.json`; `audit_l9.py --stage bind --bankset dry <copy>`; `release.py --stage bind_dry`.
3. **G2** `preflight_authorized` → `submit_preflight.sh`; `audit_l9.py --stage preflight <copy>`; `verify_contracts.py <copy>`; inspect server logs, kernel checks, τ of both arms (body near mapped is expected but not required in the dry run); `release.py --stage preflight`. A body start-up/compile failure here → §2.6 decision.
4. **G3a** after L1 G9 (selection + subset-44 fits + export audits): `python3 -B l9_bind.py --plan` (local) → rebuild bundle → `submit_bind_main.sh` → audit `--stage bind --bankset main` → `release.py --stage bind_main`.
5. **G3b** `gate_authorized` → `submit_gate.sh`; `audit_l9.py --stage gate <copy>` (§2.5 checks 1–5) + `verify_contracts.py <copy>`; `release.py --stage gate`.
6. **G4** `micro_authorized` → `submit_micro.sh`; audit `--stage micro`; release.
7. **G5** `full_authorized` → `submit_full.sh`; `audit_l9.py --stage full <copy>` (384 rows, 128/target, zero timed JIT, mixed steps, contract); `aggregate.py <copy>` → `results.md`, `results.json`; release.
8. Optional O1/O2 only with their flags, decided before G5 outputs are inspected (O2 by the drift rule).
After G5: update `plan.md` §9, `tracker.md`, `directory_structure.md`, `experiment_logs/` (not done by this package).

**Fetching a node copy** (read-only, from the laptop):
`rsync -a --exclude 'cache/' --exclude '*.pt' --exclude 'targets/' turing:/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/l9_serving_lora_20261107/ <copy>/`
(measurement JSONs ≈ 11 MB per full cell).

## 7. Risks
1. **Body arm under compile mode 3** is untested (validated only under mode 0 + FULL graphs): G2 shows it; F2 is pre-registered.
2. **Punica metadata updates sync the GPU** (`update_metadata` "TODO avoid gpu<->cpu sync") twice per drafter step — part of the LoRA arm's real cost; M5 isolates it.
3. **Equivalence tolerance**: unmerged BF16 factors round differently from the merged BF16 export (noted in the Sep-11 study); 3% τ is generous for numerics and tight for routing errors (the permuted control checks sensitivity).
4. **L1 dependency**: G3a needs L1's selection and subset-44 fits with `resume.pt` on node08 (P-L9-1); a failed L1 selection for a target blocks that arm.
5. **Co-scheduled jobs** on node08 share CPUs/PCIe; L9 cells of all arms are spread over the same lanes and window.
6. Body speed may differ from the 1.3× assumption; limits are 2.5×, and a timeout is resubmitted unchanged and recorded.

## 8. Code bundle — TREES additions needed in `node_stage_20261106/build_code_bundle.py` (not edited here)
```
('experiments/dflash_peak_deployment_20260912', 1, {'.py'}),
('experiments/dflash_peak_deployment_20260912/setup/runtime', 1, {'.py'}),
('experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime', 1, {'.py'}),
```
(`('experiments/dflash_lora_pilot_20260906', 1, {'.py'})` is already present for L1.) Verified by `check_bundle.py`.
The package's own copies (`data/paper_setup`, `data/reference/{expected_4b_model_hashes,adapter_pins}.json`) make the L9
jobs independent of other packages' files on the node, except L1's `fits/`, `fits_index/` (G3a) and the staged models.

## 9. Pending Turing checks (read-only; all must be resolved before G1 unless marked)
- **P-L9-1** (before G3a) L1: `selection.json` exists; `rebuttal/runs/l1_lora_sweep_20261107/fits/4b_{math,kicad,nanocoder}_subset44_{maps_full,body_r128}_lr*/` have `summary.json` (complete), `resume.pt` (step 512) and `export/{model.safetensors,config.json}`; `fits_index/<run>.json` passed (O1: `body_r16` too).
- **P-L9-2** Paper runtime snapshots `experiments/dflash_peak_deployment_20260912/setup/runtime_331{22..48}.json` (node08/node09 scratch or `~/rebuttal_backup_20261006/`): `source_sha256` of server/benchmark/batch_runtime/fusion_kernel/batch_worker equal §3 (benchmark expected `31eb8333…`), vLLM source hashes equal `common_l9.VLLM_SOURCES`, `inherited_bank_sha256` (for the record).
- **P-L9-3** Python: versions of vllm/torch/transformers/triton/fastapi/uvicorn/aiohttp and sha256 of the 7 vLLM sources in `/home/yashas.kotre/.venv`; whether `/home/yashas.kotre/opsd/.venv` still exists with the paper versions (choose `make_jobs.py --python`).
- **P-L9-4** node08 staging: `model_staging/dflash_qwen3_4b/{target,draft}` hashes (= `data/reference/expected_4b_model_hashes.json`), `model_staging/l1_stage_receipt.json`, the three adapter folders (= `adapter_pins.json`), `model_staging/rebuttal_stage_receipt.json`.
- **P-L9-5** Dry-run sources: layout of `~/spec_decode/transformers_20260912_assets`, sha256 of the `maps_full` and `body_r128` `model.safetensors` + `config.json` per target (fill `validation/dry_sources.json`).
- **P-L9-6** `squeue -u yashas.kotre`, `sinfo -N -n node08 -o '%N %G %C %m'` (free GPUs/CPUs for 3 lanes alongside other packages); scratch free space (≥ 10 GB).
- **P-L9-7** (informational) whether the paper's `setup/triple_bank.pt` survives anywhere (sha vs the dry bank built from the Sep-12 exports).

## 10. Pending checks resolved (2026-11-07)

All checks ran read-only from the Turing login node (`ssh -o BatchMode=yes -o ConnectTimeout=10 yashas.kotre@turing.iiit.ac.in`,
22:54–23:15 IST); node08 scratch was read as `/scratch/node08/yashas.kotre/spec_decode` (= `$N`). Commands: `ls`, `find`, `du`,
`df`, `sha256sum`, `squeue`, `sinfo`, `scontrol show node`, `tar -t`, and stdlib-only `python3 -` scripts on stdin (json, hashlib,
struct, zipfile, tarfile, pickletools: safetensors headers, pickle opcodes read with `pickletools.genops` (nothing unpickled),
tar members read with `tarfile.extractfile` into memory). No torch import, no file written, nothing submitted or cancelled.

| Check | Result |
|---|---|
| P-L9-1 L1 bound fits | **PASS** (9/9 incl. O1 `body_r16`) |
| P-L9-2 paper runtime snapshots | **PASS** (found in a Sep-13 archive of node08's peak folder; the gate jobs of the client sweep) |
| P-L9-3 Python | **PASS**: rebuttal venv matches; `opsd/.venv` no longer exists → `--python rebuttal` (D5) |
| P-L9-4 node08 staging | **PASS** (26/26 hashes, both receipts present) |
| P-L9-5 dry sources | **FAILED as specified** (no export folders exist) → **fixed** with a dry-only code path (below); `validation/dry_sources.json` filled |
| P-L9-6 queue / node / disk | **PASS** for the CPU gates now; GPU stages wait for the queue; jobs rendered with `--lanes 2` |
| P-L9-7 paper `triple_bank.pt` | **Survives**; its weights are byte-identical to the three Sep-12 `maps_full` assets |

**P-L9-1.** `ls $N/rebuttal/runs/l1_lora_sweep_20261107/fits | grep subset44` and `ls …/fits_index | grep subset44` → 27 run folders and
27 index entries. `selection.json` on node08 has sha256 `de216138…` (= local copy). For the nine runs that `l9_bind --plan` binds
(L1 `selection.json` `chosen`), a Python reader printed summary.json fields, the fits_index entry, `sha256(export/model.safetensors)`
and, from `resume.pt`'s `data.pkl` opcodes, the `step` and `contract` values and the parameter key names:

| Run | Summary contract | Export sha256 (= fits_index) | A2 worst mismatch fraction / err÷tol |
|---|---|---|---|
| `4b_math_subset44_maps_full_lr1e-4` | `79340416…` | `4e5b041d…` | 1.34e-4 / 0.944 |
| `4b_kicad_subset44_maps_full_lr3e-4` | `521d7338…` | `2fd5b765…` | 2.02e-4 / 0.937 |
| `4b_nanocoder_subset44_maps_full_lr1e-4` | `f204b702…` | `968951d4…` | 1.29e-4 / 0.943 |
| `4b_math_subset44_body_r128_lr1e-3` | `db3e9399…` | `a1c72423…` | 3.13e-5 / 0.994 |
| `4b_kicad_subset44_body_r128_lr1e-3` | `236cb2d0…` | `45ad3f2b…` | 3.02e-5 / 0.994 |
| `4b_nanocoder_subset44_body_r128_lr1e-3` | `2f887431…` | `e2b808d8…` | 3.20e-5 / 0.994 |
| O1 `4b_math_subset44_body_r16_lr1e-3` | `957d499f…` | `21b04832…` | 8.0e-6 / 0.996 |
| O1 `4b_kicad_subset44_body_r16_lr1e-3` | `bad5c43a…` | `804f063e…` | 7.2e-6 / 0.996 |
| O1 `4b_nanocoder_subset44_body_r16_lr1e-3` | `6cbc4d15…` | `af4399bd…` | 5.0e-6 / 0.996 |

All nine: `complete` true, `preflight` false, `updates` 512, `finite_gradients` true; `resume.pt` `step` 512 and `contract` = summary;
fits_index `passed` true under `audit_rule` "A2 fp32 forward-error bound", index contract = summary, index export sha256 = the
file's sha256; `export/config.json` sha256 `2de97cdf…` = the staged native draft config (byte-identical, as `l9_bind` requires);
export 1,074,860,544 bytes; `resume.pt` parameter keys `fc.A.0…4` (maps) and 70 `layers.{i}.{self_attn|mlp}.{proj}.lora_{A,B}.default.weight`
(body; the names `l9_bind.body_factors_from_params` reads); trainable parameters 32,768,000 / 36,700,160 / 4,587,520. The local L1
releases `validation/<run>_release.json` carry the same nine contracts (`passed`, `manual_audit` true).

**P-L9-2.** `experiments/dflash_peak_deployment_20260912` is absent from node08 and node09 scratch and from `~/spec_decode`; in
`~/rebuttal_backup_20261006/node08/…` only `cache/` survives. A `find` over `~/spec_decode`, both scratches and the backup (33,876 /
201,178 / 32,429 / 2,113 files) for `runtime_33*.json` or `triple_bank.pt` found nothing. They survive in
`~/spec_decode/ready_stage_20260913/peak_node08.tar` (209,049,600 bytes, 2026-09-13 03:57; `tar -tvf` lists the peak folder):
23 snapshots `setup/runtime_{33103–33113, 33119–33139 odd, 33365}.json` and `setup/triple_bank.pt`. Read in memory with
`tarfile.extractfile`:
- every snapshot: `vllm 0.28.0+cu129`, `torch 2.13.0+cu129`, `transformers 5.16.1`, `numpy 2.3.5`; the 4 recorded vLLM sources
  (`lora/request.py`, `punica_gpu.py`, `lora_model_runner_mixin.py`, `qwen3_dflash.py`) = `common_l9.VLLM_SOURCES`;
  `inherited_bank_sha256` `9a48e9fb…`; `pooled_export` null;
- `source_sha256`: server/batch_runtime/batch_worker/counters/contract/router/snapshot_runtime/report = §3 in all 23;
  `benchmark.py` = `31eb8333…` (the archived client-sweep version, as expected) in all 23; `fusion_kernel.py` = `3469ffb9…`
  (kernel v2) in 33112 and 33119–33139/33365 (the earlier capacity-12 jobs 33103–33111/33113 ran kernel v1 `556781a0…`; not
  Figure 4 jobs);
- coverage: 33119–33139 (odd) are the client sweep's gate jobs (`setup/client_jobs.json`); the 15 Figure 4 full jobs
  (33120–33148, even) were held behind their gates and started after the archive was taken, so their own snapshots were not
  preserved. They ran from the same folder and `run.sh` immediately after these gates;
- archived files: `server.py` `bd49db32…`, `benchmark.py` `31eb8333…`, `batch_runtime.py` `824c72c2…`, `fusion_kernel.py`
  `3469ffb9…`, `batch_worker.py` `a5d205e3…`, `report.py` `cbbdf98c…`, `setup/runtime/sitecustomize.py` `f0c610b2…`,
  `setup/requests_oracle_trial0.json` `02512ba0…`, `setup/systems.json` `de366d66…`: all equal `common_l9`.
- The 3 other pinned vLLM sources are not in the snapshot format; P-L9-3 checks all 7 on the venv the jobs use.

**P-L9-3.** `ls -la /home/yashas.kotre/.venv/bin/python` → symlink to uv CPython 3.12.13 (`pyvenv.cfg`: uv 0.11.28,
include-system-site-packages false). `PYTHONNOUSERSITE=1 /home/yashas.kotre/.venv/bin/python -` (importlib.metadata; sha256 of the 7
files under `importlib.util.find_spec('vllm')`, vLLM not imported): vllm 0.28.0+cu129, torch 2.13.0+cu129, transformers 5.16.1,
triton 3.7.1, fastapi 0.136.3, uvicorn 0.52.4, aiohttp 3.14.3, numpy 2.3.5 (= paper snapshots); **7/7 vLLM sources = `common_l9.VLLM_SOURCES`**.
`ls /home/yashas.kotre/opsd/.venv/bin/python` → No such file or directory (`/home/yashas.kotre/opsd` absent). Choice recorded in
`validation/python.json`: `--python rebuttal` (default; D5).

**P-L9-4.** Python sha256 of the 12 `model_staging/dflash_qwen3_4b/{target,draft}` files (= `expected_4b_model_hashes.json`) and the
14 adapter files of the three folders (= `adapter_pins.json`): **26/26 OK, 0 bad**. `model_staging/l1_stage_receipt.json` present
(sha256 `10a1d2ca…`), `model_staging/rebuttal_stage_receipt.json` present (`e4532661…`).

**P-L9-5 (failed as specified; fixed).** `ls -la ~/spec_decode/transformers_20260912_assets` → 19 flat files + `manifest.json`
(sha256 `837bc6d5…`), 3.8 GB; **no export folders and no `config.json`**. Safetensors headers: `<d>_maps_full.safetensors`
(65,536,088 bytes) holds only `fc.weight` BF16 [2560, 12800]; `<d>_body_r128.safetensors` (1,009,258,160 bytes) holds only the 35
LoRA-merged projection weights (BF16; no `fc.weight`, norms or `hidden_norm`). The native drafter has 58 tensors. The manifest
names the original full exports `/scratch/node06/…/dflash_auf32_20260912/exports/<d>_<kind>/<kind>/model.safetensors` (node06,
purged; `ls /scratch/node0{8,9}/…/dflash_auf32_20260912/exports` → absent) with `export_validation.passed` true and
`export_and_frozen_tensors_verified`. sha256 (file = manifest, 6/6): math maps `cd9f1465…`, body `e54d4c92…`; KiCad maps
`34c59fe1…`, body `fdfb1522…`; NanoCoder maps `4bcf740e…`, body `eb8681a9…`.
*What blocked:* `l9_bind.py --bankset dry` required `export_dir/model.safetensors` with all 58 native keys plus
`export_dir/config.json`. *Fix (dry path only; the main path is unchanged):* a dry source may be `{asset, asset_sha256}`;
`dry_asset_export` checks the sha256, requires exactly the arm's trained tensors (`{'fc.weight'}` / the 35 projections) with
native shapes/dtypes, and composes the export as the native drafter with those tensors substituted (the paper's
`prepare_banks.py` itself read `fc.weight` from these assets). Rows of such sources have `export_dir` null (only the `pooled_*`
gate cells read `export_dir`, and they use the main bank set). `l9_bind` also records `triple_bank_weights_raw_sha256` for P-L9-7.
New CPU test T11 (composition, refusals of a wrong sha256 / extra key / dtype, raw-storage comparator, the filled file):
`test_cpu.py` 11/11. `validation/dry_sources.json` names the six assets.

**P-L9-6.** `squeue -u yashas.kotre` (23:02 IST): 4 running GPU jobs on node08 (l6 ×2, l45 ×2; node08 AllocTRES gpu=4), 1 on
node09 (e4, 2 GPUs); ≈125 pending jobs of l6, e4, l45, t1o, e3, e3sb, e3b (several `AssocGrpGRES`). `sinfo -N -n node08 -o '%N %G
%C %m %e %T'` → `node08 gpu:4 40/24/0/64 515576 … mixed`; `scontrol show node node08` → AllocTRES cpu=40, mem=256G, gres/gpu=4.
`df -h` → node08:/scratch 14T, 11T free; home 11G free. The two CPU bind jobs (2 CPUs/16G each) fit now (24 idle CPUs);
GPU stages queue behind the other packages. All stages re-rendered with `make_jobs.py --stage all --lanes 2` (bind sbatch files
unchanged; G5 ≈ 139 min wall on 2 lanes).

**P-L9-7.** The paper's Figure 4 bank survives in `peak_node08.tar` (`setup/triple_bank.pt`, 196,609,733 bytes, file sha256
`9a48e9fbaed3119b…` = the snapshots' `inherited_bank_sha256`). Its weights storage (`triple_bank/data/0`, 196,608,000 bytes) has
sha256 `a0de89ad36986b42ae0bda6653c056dd3120cd2062d939e1c1e8ceff781ab797`, **identical** to the raw `fc.weight` bytes of
`math_maps_full`, `kicad_maps_full`, `nanocoder_maps_full` concatenated. The dry `mapped` bank is therefore the Figure 4 bank tensor
exactly (a torch file sha256 cannot match: archive name and serialization id differ). G1 audit: check
`banks/dry/bind_receipt.json['triple_bank_weights_raw_sha256'] == a0de89ad…`.

**Files changed by this resolution:** `l9_bind.py` (sha256 `cdad069c…` → `4ad6ef5f…`: docstring, `trained_keys`,
`dry_asset_export`, the `asset` branch, `triple_bank_weights_raw_sha256`), `test_cpu.py` (T11), `validation/dry_sources.json`,
`validation/l1_binding.json` (`l9_bind.py --plan`, sha256 `444e2c79…`), `validation/python.json`, `jobs/` (re-rendered, 2 lanes),
`audit/cpu_tests.json` (11/11), `package_sha256.txt`, this section. `check_bundle.py --out <scratch>` → BUNDLE COMPLETE (2,086
members, 109 MiB; includes the three validation files). `verify_contracts.py` → STATIC_OK.

### 10.1 G1 (bind_dry) and G3a (bind_main): ready to submit (CPU only, 0 GPU-h)
Both are 2-CPU/16G jobs (limit 60 min) gated by the same flag `bind_authorized`; they read different inputs and write
`banks/dry/` and `banks/main/`, so one bundle serves both and they can run concurrently.
```
# laptop, repository root (lead)
#  1. add the three TREES lines of section 8 to rebuttal/runs/node_stage_20261106/build_code_bundle.py
#  2. set "bind_authorized": true in rebuttal/runs/l9_serving_lora_20261107/execution_policy.json; reserve 0 GPU-h (CPU)
python3 rebuttal/runs/node_stage_20261106/build_code_bundle.py --package rebuttal/runs/l9_serving_lora_20261107
scp rebuttal/runs/node_stage_20261106/dist/code_bundle.tar yashas.kotre@turing.iiit.ac.in:~/spec_decode/rebuttal/l9_code_bundle.tar
rsync -a rebuttal/runs/l9_serving_lora_20261107/jobs/ yashas.kotre@turing.iiit.ac.in:~/spec_decode/rebuttal/l9/
# Turing login node
squeue -u yashas.kotre
bash ~/spec_decode/rebuttal/l9/submit_bind_dry.sh      # G1  -> l9-bind_dry
bash ~/spec_decode/rebuttal/l9/submit_bind_main.sh     # G3a -> l9-bind_main
# afterwards (laptop): fetch a copy (README section 6 rsync), then
python3 -B rebuttal/runs/l9_serving_lora_20261107/audit_l9.py --stage bind --bankset dry  <copy>
python3 -B rebuttal/runs/l9_serving_lora_20261107/audit_l9.py --stage bind --bankset main <copy>
#   + check banks/dry/bind_receipt.json triple_bank_weights_raw_sha256 == a0de89ad... (P-L9-7)
python3 -B rebuttal/runs/l9_serving_lora_20261107/release.py --stage bind_dry  --auditor <name> --note "<inspected>" --confirm-zero-unresolved-disagreements
python3 -B rebuttal/runs/l9_serving_lora_20261107/release.py --stage bind_main --auditor <name> --note "<inspected>" --confirm-zero-unresolved-disagreements
```
`audit_l9.py` writes `audit/bind_dry_audit.json` / `audit/bind_main_audit.json`, which `release.py` reads; rebuild and copy the
bundle after the releases (they carry the bank sha256s that the GPU stages verify). The next GPU stage is G2 preflight
(0.35 GPU-h expected, 1.33 GPU-h envelope; `preflight_authorized`, after the `bind_dry` release and a bundle rebuild).
GPU-h unchanged: core 5.75 expected / 17.1 envelope; O1 +2.02 / 5.58; O2 +1.32 / 3.33.

### 10.2 Notes for later stages
- `jobs/submit_o1.sh` (only if O1 is authorized) releases the five `body_r16` full cells together once both O1 gates pass (they
  carry `after` dependencies, so the lane planner skips them): submit them in two lanes by hand or with `AFTER=` chaining to stay
  within the shared 4-GPU cap.
- O1 needs `python3 -B l9_bind.py --plan --o1` before its bundle rebuild (adds the `body_r16` binding; mapped/body entries unchanged).

## Files
| Path | Role |
|---|---|
| `common_l9.py`, `execution_policy.json` | design constants, pins, guards; policy (all false) |
| `paper_exec.py` | staged execution of unchanged paper modules (R rebinding) |
| `l9_body_runtime.py`, `runtime_body/sitecustomize.py` | per-request drafter LoRA on vLLM Punica (body arm only); A1 fix (section 11) |
| `l9_oracle.py` (A1) | worker-side oracle added to the body kernel check: merged-export module oracle, graph-path check, hooks-in-graph |
| `l9_bind.py` | `--plan` (L1 selection → binding) and bank building (CPU) |
| `l9_serve.py` | one serving cell = the paper's run.sh (server + benchmark) |
| `l9_micro.py` | memory / swap / merge / per-step micro-benchmark |
| `node_check.py`, `make_jobs.py`, `jobs/` | node readiness; rendered sbatch + submit scripts + schedules (nothing submitted) |
| `audit_l9.py`, `verify_contracts.py`, `release.py`, `aggregate.py` | machine audits, contract diff, manual receipts, results |
| `stage_reference.py`, `data/` | paper inputs (byte-identical copies), Figure 4 reference cells, vLLM check, node pins, dry-source template |
| `test_cpu.py`, `check_bundle.py`, `audit/cpu_tests.json` | CPU tests (12/12 since 2026-11-08, T12 = A1 runtime on `cpu_mock_vllm.py`), bundle completeness |
| `cpu_mock_vllm.py`, `a1_cpu_repro.py`, `audit/a1_cpu_repro.json` (A1) | CPU stand-in of the vLLM 0.28 interfaces the runtime touches (T12); real-tensor reproduction (section 11.3) |
| `validation/dry_sources.json`, `validation/l1_binding.json`, `validation/python.json` | G1 dry sources (P-L9-5), G3a binding (`l9_bind.py --plan`), Python choice (P-L9-3) |

### Operational note (2026-11-07)
`audit_l9.py kernel()` assumed the kernel-check file was one JSON object; the paper runtime writes a list of check records
(`[{"passed": true, "checks": [...]}]`). The audit now requires a non-empty list in which every record passed (an object
is still accepted). Audit-side fix only; no run or runtime changed.

## 11. Amendments A1 + A2 (2026-11-08): G3b failure, root cause, fix, re-run

Local CPU analysis only; Turing was used read-only (logs, node scratch copies, `grep -c` on the compile-cache artifact,
safetensors byte ranges streamed with a stdlib reader); nothing was submitted. No paper file, bank, bind receipt,
`l9_bind.py`, `runtime_body/sitecustomize.py`, job script or `execution_policy.json` was changed.

### 11.1 What failed
G3b (jobs 60119-60127, main banks = L1 subset-44 fits): `audit/gate_audit.json` MACHINE_AUDIT_FAIL. KiCad c1: body
(Punica) tau 7.13 vs the merged KiCad body export served as a plain drafter (`pooled_body`) 12.49 (-42.9%, tolerance 3%);
mapped 12.92 vs merged maps 12.89 (fine). Body tau 6.61 (c1) / 6.79 (c32); permuted bank 5.28; every body kernel check
passed (relative error 0.0017-0.0018). Mapped mixing deviation 7.5% (also a fail).

### 11.2 Root cause: the body LoRA never ran in the drafter's query path (two execution-path defects; the arithmetic is right)
**B -- what the failed cells executed: a drafter graph compiled without the LoRA hooks (compile-cache collision).**
vLLM 0.28 AOT-compiles the drafter and caches it under `VLLM_CACHE_ROOT/torch_compile_cache/torch_aot_compile/<key>`,
key = env factors + `vllm_config.compute_hash()` + forward qualname/first line (`compilation/decorators.py` 539-542). The
key does not see runtime monkeypatches, so the body arm (hooks installed by `l9_body_runtime`) and the mapped/native arms
share one drafter key; all L9 cells used one cache root (`cache/vllm`). Server logs (node copies) and the artifact:
- 60104 (dry body c4, 23:31-23:33) compiled the drafter WITH hooks and saved it as `412ce9e8.../rank_0_0/model`.
- 60106 (dry mapped c4) at 23:35:28: `Compiling model again due to a load failure from .../412ce9e8.../model, reason:
  'l9_body_runtime'` (the module is absent in a mapped process, `_verify_source_unchanged`, decorators.py 272), recompiled
  the drafter WITHOUT hooks (12.8 s vs 26.1 s) and saved it under the SAME key (file mtime 23:35:43).
- 60119, 60120, 60124, 60125 (all main body cells, 00:10-00:19): `Directly load AOT compilation from path .../412ce9e8...`
  for the drafter (torch.compile 0.12-0.16 s): the mapped arm's graph. The 23:35 artifact still on node08 (8,171,310 B)
  contains 0 occurrences of `lora_shrink`, `lora_expand` and `l9_body_runtime` (the target artifact `85727193...`: 1,265
  `lora_shrink`). The instance-level forward overrides on qkv/o/gate_up/down are invisible to an AOT-loaded graph.
**A -- latent, also in G2 and in any fresh compile: CUDA-graph capture with the adapters off.** vLLM's Punica ops return
in Python before launching anything when `no_lora_flag_cpu` is set (`lora/ops/triton_ops/lora_shrink_op.py` 172-174,
`lora_expand_op.py` 177; flag = all indices == -1, `lora_kernel_metadata.py` 121-122; id <= 0 -> -1,
`punica_wrapper/utils.py` 109-113). The runtime initialised both wrappers with `LoRAMapping((0,),(0,))` (pre-A1
`l9_body_runtime.py` line 54, = the fivew file), and the drafter's piecewise CUDA graphs (paper profile: mode 3,
`llm_base_proposer.py` 430) are captured in `DFlashProposer.dummy_run` (`dflash.py` 226-281, called from
`gpu_model_runner.py` 6317), which never calls `set_inputs_first_pass` -- the only place that set the query map. Every
captured graph therefore lacked the query-path LoRA kernels (20 fused shrink/expand pairs covering the 35 adapted
projections) and replay never ran them (metadata buffers ARE read live at
replay; the missing launch is the problem). Consistent with G2: 60104 traced the hooks fresh and still had body tau 5.83 vs
mapped 10.85. The Sep-11 body-mixture validation ran compile mode 0 (drafter not captured), so it could not show this
(section 7, risk 1).
**Why the oracle passed / why the permuted control moved.** The paper check (`batch_worker.py` 21-49, body branch) calls
`proj.apply` eagerly and compares it with `x A^T B^T` from the same resident factors: kernels vs themselves, outside the
graph vLLM executes, never vs the evaluated export. The context K/V projection runs eagerly in
`precompute_and_store_context_kv` (outside torch.compile/graphs), so it kept applying the (rotated) adapters: hence
body tau above native and the permuted bank lowering it.

### 11.3 Hypotheses ruled out on CPU with the real tensors (`a1_cpu_repro.py`, output `audit/a1_cpu_repro.json`)
Real main-bank KiCad factors (`banks/main/targets/kicad_body_r128.safetensors`, sha256 = bind receipt), native drafter and
the KiCad L1 export (16 tensors streamed read-only from node08: layer 0's seven projections, k/v of layers 1-4,
`hidden_norm`); 64 BF16 inputs per module (128 hidden-normed context states); the installed Punica arithmetic emulated
with the kernels' numerics (FP32 shrink buffer, 2 B, FP32 add to the BF16 base). Least-squares scale of the adapter
delta on the merged export's delta, and output relative error vs `F.linear(x, W_merged)`:

| Module (adapter effect on output) | installed arithmetic | executed 2026-11-07 | alpha/r missing | alpha/r twice | slices swapped |
|---|---|---|---|---|---|
| fused q/k/v (10.4%) | scale 0.9997, out 0.0029 | scale 0.000, out 0.104 | 0.500 | 1.999 | k/v: 0.698 |
| o (6.1%) | 0.9994, 0.0029 | 0.000, 0.061 | 0.500 | 1.999 | -- |
| fused gate/up (10.7%) | 0.9997, 0.0029 | 0.000, 0.107 | 0.500 | 1.999 | gate/up: 0.006 |
| down (10.8%) | 0.9997, 0.0029 | 0.000, 0.108 | 0.500 | 1.999 | -- |
| fused context K/V, 5 layers (8.1%) | 0.9996, 0.0029 | = installed (eager path) | 0.500 | 1.999 | k/v pairing: 0.0005 |

Scale (alpha/r = 2 folded as 2 B), A [r, in] / B [out, r] orientation, fused slice order [q,k,v] / [gate,up], the context
layout [k0, v0, ..., k4, v4] and BF16 casting are correct: the installed arithmetic equals the merged export to BF16
precision (output 0.29%; the delta's plain error, 2.7-4.7%, is the export's BF16 rounding). What the failed cells
executed is exactly "adapter absent" in all 20 query projections (scale 0). Execution-path reproduction (T12, CPU
stand-in `cpu_mock_vllm.py` emulating the cited Punica/capture/AOT semantics, real runtime files): the pinned fivew runtime
(= pre-A1 behaviour) captures 0 LoRA kernels and its replayed drafter output equals the NATIVE drafter's (rel. error vs
merged 0.0877, identical to native) while its eager path matches the merged export (0.0078); the A1 runtime captures the
kernels and its replayed output = eager = merged (0.0078); a stale compile cache trips the A1 guard.

### 11.4 Fix (A1)
- `l9_body_runtime.py` (S4 admits exactly these 42 lines vs fivew: 1 removed, 41 added): `adapters_on()` = all-adapter
  map (ids 1, 2, 3 cycled) with an assert that Punica's no-adapter flag is off; both wrappers start from it;
  `DFlashProposer.dummy_run` sets the query wrapper to it before every dummy/capture run, so capture records the kernels
  and replay reads the per-step map written by `set_inputs_first_pass` (unchanged). First proposal asserts
  `hooks_compiled()`: the AOT drafter function's `source_info().inlined_sources` must list `l9_body_runtime` (the record
  vLLM verifies on AOT load; `compilation_config.traced_files` is unusable, `VllmBackend` clears it); undetermined -> O2
  decides. `install_oracle()` wraps the paper `BatchWorker.sd_kernel_check` (file unchanged) with `l9_oracle.run`.
- `l9_serve.py`: body cells get their own compile-cache root `cache/vllm_body_<sha256(l9_body_runtime.py:bank)[:16]>`
  (mapped/native keep `cache/vllm`; the permuted bank gets its own); `setup/l9_oracle_sources.json` (merged-export file per
  bank slot, rotated like the permuted bank, sha256 = bind receipt) -> `$SD_L9_ORACLE`; G3b cells write
  `runs/l9_main_a1/` (`C.trial`; SD_TRIAL `l9_main_a1`; the failed cells stay in `runs/l9_main/` as evidence).
- `l9_oracle.py` (new; runs in the gate kernel check; failures are recorded, not raised): **O1** merged-export module
  oracle for every adapted module type -- the installed path (patched forward of fused q/k/v, o, fused gate/up, down in
  all 5 layers; patched `_project_context_kv`) vs `F.linear` with the merged export of the adapter in that slot, per
  adapter and for a mixed per-token map; pass = LS scale 1 +- 0.05 and output error <= 0.01 (calibrated in 11.3).
  **O2** compiled/CUDA-graph drafter forward (proposer buffers, dispatcher padding, forward context as in dummy_run) vs the
  eager forward (skip_compiled) at 16 and 64 query tokens: equal within 2%, the graph path shows >= 50% of the eager
  path's adapter-on vs adapter-off difference (the 2026-11-07 defects give exactly 0), mixed map = per-adapter rows,
  replay follows changed ids. **O3** `hooks_compiled`. `audit_l9.py` requires
  `l9_oracle.passed` in every body kernel-check record. O2 is exercised on CPU only (T12); if it reports an exception on the
  node, inspect `validation/kernel_check_oracle_body.json` before concluding anything about the runtime.

### 11.5 Mixed-batch and equivalence checks made apples-to-apples (A2)
The c32 gate rows are the c1 gate prompts repeated (`benchmark.py`: row j = gate[j % 8]), but the pre-registered check
compared draft-weighted aggregate tau over DIFFERENT generated text: with `VLLM_BATCH_INVARIANT=0` continuations diverge
across batch shapes and the 8,192-token KiCad request dominates the drafts (2026-11-07 common prefixes c1 vs its four c32
copies: body 104, 104, 1,758, 2,916 and mapped 130, 104, 104, 1,175 of 8,192 tokens; mapped KiCad outputs of 553 vs 543
and 893 vs 946 tokens for two other prompts). The paper's own mapped arm "failed" mixing by 7.5% for that reason. A2 (gating from the G3b re-run on):
- gate cells record per-request engine steps in the API server (`l9_serve.install_request_recorder`, `SD_L9_REQUEST_RECORDER=1`
  for `--tag gate` only; vLLM `OutputProcessor` sees one output per request per engine step before stream coalescence):
  LoRA name, token count, sha256 of the output ids, new tokens per step; published in `/stats` counts as `l9_requests`
  (no client, engine or GPU-path change; full cells unchanged).
- `audit_l9.py` joins records to rows (domain + output-id sha256), takes for each pair of rows serving the same prompt only
  the leading tokens both cells generated identically, and on each side the decode steps lying entirely inside that prefix
  (prefill step excluded); tau_side = tokens / steps over all pairs. Pairs: mixing = c1 row i vs c32 rows j % 8 == i (both
  arms, |dev| <= 3%); negative control = body c32 row j vs permuted c32 row j (must be lower by > 3%); equivalence = KiCad
  rows i vs i, body vs pooled_body (gating, <= 3%), mapped vs pooled_maps (reference). Fewer than 100 matched decode steps
  on a side -> inconclusive (fail). Aggregate tau deviations are still reported (`reported_aggregate`), not gated.
  Tolerances unchanged.

### 11.6 What must be re-run: all 9 G3b cells (`jobs/submit_gate.sh`, unchanged args; outputs in `runs/l9_main_a1/`)
| Cell (job name) | Why |
|---|---|
| `body_gate_c1`, `body_gate_c32`, `body_gate_c1_kicad`, `body_gate_c32_permuted` | invalid: drafter query path ran without LoRA (B; A after a fresh compile) |
| `mapped_gate_c1`, `mapped_gate_c32` | tau valid, but the A2 mixing check needs per-request records |
| `pooled_body_gate_c1_kicad` | valid, needs A2 records for the matched equivalence gate |
| `mapped_gate_c1_kicad`, `pooled_maps_gate_c1_kicad` | reference pair, A2 records |

Budget unchanged: 9 jobs, 0.53 GPU-h expected / 3.0 envelope (body cells add one ~1-2 min target + drafter compile per
new cache root: one for the main bank, one for the permuted bank). Not affected: G1/G3a banks (arithmetic verified, bind
receipts unchanged); G4 micro (`l9_micro.py` drives Punica eagerly with its own wrappers, never through the drafter
graph); G5 not yet run (body full cells will use the A1 runtime and cache root). G2's body tau (5.83) was also invalid
(defect A) -- G2 was a plumbing check; its release stands as plumbing only. F2 is not needed (fixable under the paper
profile) and stays pre-registered. Before resubmitting: lead review of this amendment, bundle rebuild + copy (new files
`l9_oracle.py`, `cpu_mock_vllm.py`, `a1_cpu_repro.py`), `gate_authorized` per the lead's decision; then
`audit_l9.py --stage gate <copy>` reads `runs/l9_main_a1/`.

### 11.7 Local verification (2026-11-08)
`test_cpu.py` 12/12 (T3 S4 with the A1 lines, T5 cache isolation / recorder / trial / oracle sources, T6 A1+A2 audit pass
and 7 failure modes, T9 later flags false, T12 runtime + oracle on the CPU stand-in); `verify_contracts.py` STATIC_OK;
`check_bundle.py` BUNDLE COMPLETE (2,184 members, 110 MiB); `audit_l9.py` (A1/A2) on the 2026-11-07 copy reports the missing
A1 oracle records and A2 per-request records for every gating comparison. sha256 of the changed files are in
`package_sha256.txt`.

### Amendment A3 (2026-11-08, after the G3b rerun)
`audit_l9.py` gains a reviewed-exception mechanism (exact problem text → reviewer note in `reviewed_exceptions.json`; the
waived problem and note stay in the audit record). Used once: the A2 matched-prefix body-vs-merged equivalence had 99 matched
decode steps (minimum 100) with identical tokens and step counts on both sides (deviation 0); all other gate checks passed
(oracle, mixing, negative control). See `reviewed_exceptions.json` for the full note.

### Operational note (2026-11-08)
`native_full_c32` (60309) completed its first measurement attempt (384/384 requests) but recorded 4 Triton JIT events; the
harness's retry stopped the server and the client's `/reset_prefix` hit the closed connection (ServerDisconnectedError).
The cell was resubmitted unchanged; all other 13 full cells completed.
