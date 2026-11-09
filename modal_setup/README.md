# RelaySpec on Modal

Set up and smoke-tested on 2026-11-09 for single-GPU evaluations (L40S) and 2-GPU fits (H100 or A100-80GB).
Everything is in this folder. No existing repository file was changed. Nothing was committed.

| File | Purpose |
|---|---|
| `relayspec_modal.py` | Modal app `relayspec-modal`: image, volumes, model staging, GPU runners, entry points |
| `requirements_turing.txt` | The 211 non-torch pins from the Turing freeze. Local-file wheels are replaced by the same public builds. |
| `turing_pip_freeze.txt` | Copy of Turing `/scratch/node08/yashas.kotre/shared/opsd_venv_pip_freeze.txt` (taken 2026-11-08) |
| `turing_rebuttal_stage_receipt.json` | Copy of Turing `model_staging/rebuttal_stage_receipt.json` (HF repo, revision and sha256 for each file) |
| `turing_stage_receipts_merged.json` | Model entries from the rebuttal receipt, plus the `model_staging` adapters from the `l1` and `e9` receipts |
| `smoke_dflash.py` | Greedy DFlash smoke check that follows `evaluate.py`'s code path |
| `ddp_hello.py` | 2-GPU NCCL / DDP smoke test (torchrun) |
| `smoke_results/` | Outputs of the smoke tests listed below |
| `.build/code.tar` | Rebuilt at each launch (git-ignored, about 110 MB). This is the code subset shipped to the container. |

All commands run from the repository root (`/home/yashas/spec_decode`) with the local Modal CLI (v1.3.5, profile `gated-deltanet`).
The workspace is shared with other users. To isolate our spend, filter the billing report by the app name `relayspec-modal`.

## Image (matches the Turing environment)

- Base image is `debian_slim`. Python is **3.12.10**; Turing has 3.12.13. Modal does not offer a 3.12.13 base image.
- Layer 1 installs `torch==2.13.0+cu129`, `torchvision==0.28.0+cu129`, `torchaudio==2.11.0+cu129` and `torchcodec==0.16.0+cu129` from the PyTorch cu129 index.
- Layer 2 installs the other 211 frozen pins with `uv pip install --no-deps`, so the closure is exactly the frozen one.
  - `vllm 0.28.0+cu129` comes from the GitHub release wheel.
  - `flashinfer-jit-cache 0.6.16.post3+cu129` comes from flashinfer.ai/whl/cu129.
  - `flashinfer-cubin 0.6.16.post3` comes from flashinfer.ai/whl/flashinfer-cubin. It is not on PyPI.
- **All 215 pins installed. None failed.** Inside the container, `import vllm` (0.28.0), `import flashinfer` (0.6.16.post3) and `import peft` (0.20.0) all succeed.
- The first build took about 2 minutes. After that the image is cached, so a run starts in about 10 seconds.
- Not reproduced:
  - Local source patches. `ENVIRONMENT.md` notes that pip versions do not capture them.
  - The separate EAGLE environment (`experiments/dflash_ready_20260913/*.sh`).
- The host NVIDIA driver on Modal is 610.57.04. Turing recorded 575.57.08.

## Volumes

| Volume | Mount | Layout |
|---|---|---|
| `relayspec-models` | `/models` | `model_staging/<pair>/<role>/` uses the same names as Turing `model_staging/`. Each staged directory also has a `modal_stage_receipt.json`. `hf_home/` is the HF cache. |
| `relayspec-work` | `/work` | `results/<run name>/` holds `log.txt` and `run_meta.json` (command, code sha, return code, seconds) plus `repo/<path>` for every repo file the command created or modified. `code/<sha256>.tar` holds the exact code tarball each run used. |

Already staged, with each file's sha256 checked against the Turing receipts. These downloads used HF without a token, because all of these repos are public, ungated mirrors:
- `dflash_qwen3_4b/{target,draft}`: Qwen/Qwen3-4B @1cfa9a72, z-lab/Qwen3-4B-DFlash-b16 @b74e3a32
- `dflash_qwen3_8b/{target,draft}`: Qwen/Qwen3-8B @b968826d, z-lab/Qwen3-8B-DFlash-b16 @9b41424b
- `phase2_llama/{llama8-source,llama8-draft}`: unsloth/Llama-3.1-8B-Instruct @4699cc75, z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat @d3af30de
- `qwen3_4b_math_lora_20260906/math_grpo`: witcheer/qwen3-4b-gsm8k-grpo @f52e1ed1
- No HF token was needed for any of these. Gated repos (for example meta-llama originals) would need a Modal secret holding `HF_TOKEN`.

To stage more models, use any key from a receipt JSON with the format `{name: {repo, revision, files: {file: sha256}}}`:
```bash
timeout 3600 modal run modal_setup/relayspec_modal.py::stage \
  --receipt modal_setup/turing_stage_receipts_merged.json \
  --names dflash_qwen3_8b/target,dflash_qwen3_8b/draft
```
Some receipt files were created on Turing and do not exist on HF, for example `download_manifest.json`, `source_info.json` and `validation.json`. The function reports these as `download failed` and keeps going. The weights, configs and tokenizers are the files that matter.

## How code reaches the container

At launch, `relayspec_modal.py` builds `.build/code.tar` from `build_code_bundle.members()`. This is the same source-tree list that the node bundle uses. It also adds `modal_setup/*.py` and the following:
- `RELAYSPEC_PACKAGES=rebuttal/runs/<pkg>[,...]` adds rebuttal packages, using the same rule as `build_code_bundle.py --package`.
- `RELAYSPEC_EXTRA=<file-or-dir>[,...]` adds any other repo files, such as setup data, adapters, `execution_policy.json` or a release JSON.

The container unpacks the tar to **`/tmp/yashas.kotre/spec_decode`**, which is the project root on the Turing compute nodes. `model_staging` there is a symlink to `/models/model_staging`. `evaluate.py` builds its contract key from absolute asset paths (`artifact_sha256`), so using the same root keeps contract keys the same as on Turing.
The tar is uploaded again only when its content changes.

## Run an evaluation (single L40S)

Smoke test (16 math prompts, cap 256, AR then DFlash):
```bash
timeout 1800 modal run modal_setup/relayspec_modal.py::smoke
```

Any command, run detached so it survives a closed terminal. Put a `timeout` inside `--cmd` to cap spend:
```bash
RELAYSPEC_EXTRA=experiments/paper_expansion_20260919/execution_policy.json,experiments/dflash_auf32_20260912/setup \
modal run --detach modal_setup/relayspec_modal.py::run --gpu L40S --name eval_math_native_pf \
  --cmd "timeout 2h python experiments/paper_expansion_20260919/evaluate.py --domain math --method native --preflight --timing-smoke"
```
- `--gpu` takes one of `L40S`, `A100-80GB`, `H100`, `A100-80GB:2` or `H100:2`. Each runner allows at most 24 hours per call.
- **The canonical `evaluate.py` will refuse to run on Modal as it stands.** Its `execution_guard` requires `SLURM_JOB_ID` ("GPU work requires a recorded Slurm allocation"). It also reads `execution_policy.json`, which is not part of the bundle members, so add it with `RELAYSPEC_EXTRA`. I did not bypass the guard.
  - If you approve recording the Modal task id as the allocation id, prefix the command with ``SLURM_JOB_ID=modal-$MODAL_TASK_ID``.
  - Full (non-preflight) runs also need the matching `validation/eval_<key>_release.json` in `RELAYSPEC_EXTRA`. The whole `validation/` directory is 852 MB, which is too large to ship.
- `--domain math` also needs the adapter staged: `stage --names qwen3_4b_math_lora_20260906/math_grpo`.
  - The kicad and nanocoder adapters are stored in the repo. Add `experiments/dflash_kicad_mechanism_20260908/adapter` or `experiments/dflash_nanocoder_20260909/adapter` to `RELAYSPEC_EXTRA`.
- Results land in `relayspec-work:/results/<name>/repo/experiments/paper_expansion_20260919/{evaluations,preflight_eval}/<key>/part0.json`.

To fetch results:
```bash
modal volume ls relayspec-work results/
modal volume get relayspec-work results/<name> ./modal_results/<name>
```
To run several cells in parallel, launch several detached runs. Each one gets its own container and GPU.

## Run a 2-GPU fit (H100 or A100-80GB, one container)

```bash
RELAYSPEC_PACKAGES=rebuttal/runs/<pkg> \
modal run --detach modal_setup/relayspec_modal.py::run --gpu H100:2 --name fit_<cell> \
  --cmd "timeout 6h torchrun --standalone --nproc_per_node 2 <repo-relative fit script> <args>"
```
- The fit script must support torchrun/DDP. `ddp_hello.py` is a minimal working example: NCCL init, all-reduce, then DDP steps.
- Large inputs such as feature caches and rollouts are too big for the code tar. Upload them once with `modal volume put relayspec-work <local dir> /data/<name>` (or `relayspec-models`), then pass `/work/data/...` paths.
- Write large outputs and checkpoints directly under `/work/results/<name>/`.
  - Modal GPU containers can be preempted. Only files under `/work` survive a preemption.
  - Repo-tree outputs are copied to the volume only when the command finishes.
- Use `--gpu A100-80GB:2` for the cheaper option. It measured about 0.56x the H100 all-reduce bandwidth. Compute speed was not measured.

## Smoke-test results (2026-11-09)

| Test | Hardware | Result | Wall time (incl. startup) | Billed |
|---|---|---|---|---|
| Model staging, 4B pair (8.6 GB, sha256 verified) | CPU (4 cores) | all 12 files ok | about 2.5 min | $0.018 |
| Model staging, 8B pair + Llama-8B pair + math adapter (about 35 GB) | CPU | all weights ok. The receipt-only files are missing on HF, as expected. | about 4 min | $0.026 (partial at report time) |
| DFlash smoke: Qwen3-4B + z-lab DFlash-b16, 16 math prompts, cap 256, greedy | 1x L40S | see below | 227 s | $0.125 |
| NCCL/DDP hello world | 2x H100 80GB HBM3 | all-reduce correct, 286 GB/s bus bandwidth (128 MiB), 20 DDP steps, params identical across ranks | 17 s | $0.031 |
| NCCL/DDP hello world | 2x A100-SXM4-80GB | all-reduce correct, 160 GB/s, DDP ok | 42 s | $0.050 |
| First DDP attempt (failed because `nvidia-smi topo -m` is unsupported in the sandbox; fixed) | 2x H100 | n/a | 14 s | $0.009 |

**Total billed to app `relayspec-modal`: about $0.26** (`modal billing report --for today -r h --json`). Image builds did not appear as a separate charge.

DFlash smoke details are in `smoke_results/smoke_l40s_result.json`. Settings follow the evaluator: bf16, SDPA, TF32 off, `enable_thinking=False` and 2 warmup prompts.
- AR: **28.7 tok/s**.
- DFlash (block 16): **130.9 tok/s**, a **4.56x** speedup. Mean acceptance length 6.58.
- Model load took 7 s. Peak memory was 8.7 GiB.
- AR and DFlash greedy outputs were token-identical on only **5 of 16** prompts. On average they share the first 54% of tokens, and one prompt diverges at token 2.
  - This fits bf16 near-ties under different verify shapes (block 1 vs 16), but I have **not** checked it against a Turing run on the same prompts.
  - Before trusting Modal numbers next to Turing numbers, run one Turing-vs-Modal parity cell: same case, compare output_ids and acceptance.

## Prices observed (modal.com/pricing, 2026-11-09)

| Resource | $/hour |
|---|---|
| L40S | 1.95 |
| A100 40GB | 2.10 |
| A100 80GB | 2.50 (2x = 5.00) |
| H100 | 3.95 (2x = 7.90) |
| H200 | 4.54 |
| B200 | 6.25 |
| CPU | 0.047 per physical core |
| Memory | 0.008 per GiB |

- Pinning a region costs 1.15-1.75x. Non-preemptible capacity costs 3x.
- Rough cost of one 128-prompt cell at cap 2048 on L40S (an estimate from the smoke rates, not a measurement): about 33 min (about $1.1) for DFlash and about 2.5 h (about $5) for AR in the worst case where every prompt hits the cap.

## Limits and blockers

1. **`evaluate.py` execution guard.** It needs `SLURM_JOB_ID` plus `execution_policy.json`, and full runs also need an audited release file. The user has to decide whether a Modal task id counts as a "recorded allocation". The setup does not fake it.
2. **Numerical parity with Turing is unverified.** The packages match exactly. Python (3.12.10 vs 3.12.13) and the driver (610 vs 575) differ.
3. The sandbox does not support `nvidia-smi topo -m`. GPU containers can be preempted, so checkpoint long fits into `/work`. Each call is capped at 24 hours.
4. Feature caches and rollouts for fits are not staged. They must be uploaded to a volume first. Turing is read-only for this setup, so copy them through this machine with `scp` and then `modal volume put`.
5. The Modal workspace (`gated-deltanet`) is shared. Billing reports cover the whole workspace, so filter them by app `relayspec-modal`.

