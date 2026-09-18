## Scope update

User approved Qwen3-8B GSM8K + CodeAlpaca only. Two-domain configs/runtime and219-cell candidate manifest updated;8B mapper/data/router preparation still pending. No new target-LoRA training or KiCad/NanoCoder search is needed. No jobs launched.

# Points 5, 7, 8 — preparation, 2026-09-13

**No jobs, model forward passes, probes or training launched by this preparation.** Existing running jobs are untouched. Downloads, CPU import/shape/algebra checks, and code preparation are complete. GPU gates, missing 8B assets and A100/Spark access prevent claiming the whole matrix is executable today.

## Assets

`setup/artifacts.json` lists checksums and pinned revisions. Downloaded locally:

- AngelSlim/Qwen3-4B_eagle3 (`fd331e59626c8e95c392381a16ee59d518727fbb`), and Qwen3-8B_eagle3 (`9629dfce7a4a10564dd48d3e5485c3976095653c`). Canonical EAGLE architecture with publisher checkpoints; their compressed draft vocabulary includes t2d/d2t mappings. Preserve these, do not substitute DFlash vocabulary logic.
- manavgoel4/Qwen3-8B-gsm8k (`13fac2b32b1ad2886582dc6eed61fa3a8d2005c8`), rank10/alpha20 q/v LoRA, base Qwen/Qwen3-8B. Card does not identify the dataset beyond the model name or report quality; no claimed gain.
- lovepon/Qwen3-8B-code_alpaca-lora (`c0b5f6ed334666be14a09faf1d1363029ae13a76`), rank8/alpha16 q/v LoRA. Card names Qwen3-8B; config has author's local base path. Pass our base model explicitly. Training dataset revision/quality not established. **This is not NanoCoder.**
- Three existing selected AUF32 five-W raw checkpoints pulled from node09, at original paths. No substitute fitted matrices or new selection.

Qwen3-8B base and DFlash-b16 already exist on node12. Reuse `/scratch/node12/yashas.kotre/spec_decode/model_staging/dflash_qwen3_8b`, using original transfer-cost-pilot provenance (same current pinned HF revisions). All five target-weight headers and the draft header were readable on2026-09-13 (`setup/node12_8b_headers.json`). Full file checksum verification is required before relying on transfers, particularly given previous node12 filesystem trouble. Do not copy entire feature stores or redownload models blindly.

No published Qwen3-8B KiCad or NanoCoder adapter was found via HF model search, author/model metadata and web searches. This is not proof none exists. **User choice resolved**: GSM8K + CodeAlpaca two-domain study. No target-LoRA training is authorized by this preparation. 8B mapper fits, matching hidden caches and possibly router/data contracts will then be needed. Never load a 4B adapter/mapper into an8B target or relabel CodeAlpaca as NanoCoder.

## Point 5 — five-W probes

`prepare_probes.py` writes81 staged calibration/geometry/intervention entries (not81 automatic full runs). Reuses existing `dflash_fivew_probes_20260912/probes.py` mathematics. Static interventions fold weights; `dflash_benchmark.py` uses unchanged pinned DFlash generation. Its custom fusion hook supports native/full/radial/perpendicular endpoints before RMSNorm, and its overhead is included in timing. No vLLM runtime is needed for standalone probes under the current Transformers policy.

`capture_pairs.py` uses cached training response token IDs, bounded64examples ×16response positions, and target teacher-forced prefill with LoRA on/off. No decoding. Base target is a diagnostic reference only. It uses upstream `extract_context_feature` indexing. `capture_gradient.py` obtains a real AUF effective-fusion gradient on one canonical microbatch, with loss/seed/checkpoint metadata, for existing `optimization.py`; it is a zero-moment coordinate diagnostic, not a trained control or speedup result.

Rank1/2 whole-W/change are initial experiments. Adaptive rank expansion and fixed fusion/shift projector ranks require geometry review. Shift interventions depend on paired calibration. Extra training controls remain conditional. Full-grid rank sweep is not automatically queued. Geometry is not a latency claim. Final probe reporting must join original per-domain fit times/provenance, acceptance, mean rollout TPS and paired latency-retention intervals; the earlier paired-bootstrap report remains the statistical reference. No assertion of98% retention before timings.

## Point 7 — EAGLE-3

Upstream SafeAILab/EAGLE revision `cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b` is preserved under `upstream/EAGLE`. A separate `compat/EAGLE` copy has a three-line head_dim compatibility patch recorded in `setup/eagle_qwen3_head_dim.patch`. Upstream's draft attention inferred80-dimensional heads for4B; publisher weights require128. The patch reads explicit head_dim, permits the different attention width, and reshapes attention outputs accordingly. **This is documented modified upstream, not an unmodified official replication.** Tree drafting and target verification are unchanged. Both checkpoints pass complete parameter shape checks against the patched loader; target embeddings are the sole expected omitted tensor.

The current Transformers5.x import is incompatible with upstream `LossKwargs`; isolated `.venv-eagle` uses Transformers4.53.3, PEFT0.15.2, Accelerate1.9.0 and inherits installed PyTorch. `setup_eagle_env.sh` reproduces it per platform without changing shared environments. Local CPU import/shape checks passed. This is not GPU runtime validation. Spark needs a platform-native Torch/CUDA installation, not an x86 wheel copy.

`eagle_benchmark.py` loads the active target LoRA via PEFT merge, uses the same128prompt messages/nonthinking template, existing domain caps, temperature0, upstream tree defaults60tokens/depth7/top-k10, two64-token training-prompt warmups, CUDA-synchronized end-to-end generation. Includes an `eagle_ar` companion using upstream's own KV target/naive generator to expose target-kernel differences; it does not replace the DFlash/Transformers AR row. Upstream may produce a final block past the requested cap; raw outputs and actual counts are preserved, with the user's output-length-check waiver. No claim of identical stopping contracts without documenting upstream semantics. Acceptance is upstream new_tokens/(last_step_index+1), including corrective tokens; compare definitions explicitly.

## Point 8 — portable execution

`setup/qwen4b.json`, `setup/qwen8b.json`, `setup/platforms.json` separate models, adapters, banks and interpreters. `plan_launches.py` writes219 candidate cells across two sizes × three platforms, including companion EAGLE-AR rows. This is an execution manifest, not a new budget approval or launched experiment count. Unresolved8B and hardware entries are explicit.

Standalone uses Transformers. `dflash_portable_deployment_20260913` is a separate configuration-driven copy of peak-vLLM serving: active target LoRAs, explicit mixture clients1/4/8/16/32 with capacity32, router12clients, AR/native/five-W/EAGLE3. It preserves the existing4B workload. Size-specific mapper-bank shape checks prevent4B/8B mixing. EAGLE3 uses vLLM's own speculative method with3 speculative tokens as an explicit initial setting; DFlash uses15. EAGLE3 plus live target LoRA is **not yet GPU-validated**, and is marked unresolved. Do not use DFlash's custom bank patch for EAGLE3. Tensor/route/CUDA-graph checks and resolved performance configuration must pass before scale. Actual A100/Spark kernels/performance remain unknown.

`prepare_deployment_assets.py` stages the existing small router/request/bank assets only when explicitly executed. `run_task.py TASK` prints a command by default. `--execute` requires resolved platform/assets and a Slurm allocation where applicable; full phase additionally requires a matching audited gate JSON. `emit_slurm.py` writes scripts only, never sbatch. Reserve budget via the existing controller and keep total assistant GPU use≤8 before any later launch. A100/Spark host, allocation, interpreter and GPU details await user access instructions. `check_hardware.py` captures actual platform/precision/library/accelerator metadata.

## Checks and records

CPU five-W algebra tests passed; EAGLE4B/8B tensor shape audits passed; EAGLE isolated import passed; all prepared Python/shell files compile/parse. No GPU contract is certified yet. Record future gate evidence under validation, raw per-request outputs/timings under measurements, aggregate tables under results, and complete narrative experiment reports only after actual runs. No fabricated result or preflight-only experiment log.

Sources: https://github.com/SafeAILab/EAGLE ; https://huggingface.co/AngelSlim/Qwen3-4B_eagle3 ; https://huggingface.co/AngelSlim/Qwen3-8B_eagle3 ; https://docs.vllm.ai/en/latest/features/speculative_decoding/eagle/ ; pinned local DFlash/SpecForge provenance.
