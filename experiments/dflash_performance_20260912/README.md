# Optimized inference comparison

Priority: six standalone AR/native DFlash benchmarks on node09 L40S, the unchanged 128 held-out prompts per active target LoRA (GSM8K, KiCad, NanoCoder). One request at a time per GPU; separate jobs do not batch requests together. No training or rollout generation.

Pinned environment is the existing shared `/home/yashas.kotre/opsd/.venv`: PyTorch 2.13.0+cu129, vLLM 0.28.0. Assets copied from node06 with SHA-256 checks, provenance in `node_inventory/node09_performance_20260912`. Runtime code preserves the frozen draft embedding/head sharing correction used in the existing benchmark. This correction is custom and is not described as upstream vLLM.

New settings: `VLLM_BATCH_INVARIANT=0`, vLLM compilation mode3, backend-selected CUDA graphs and asynchronous scheduling. Preserve BF16, FlashAttention, no prefix caching, greedy temperature0/seed0, original non-thinking prompt template, target LoRA and response caps (2048/8192/2048). Record resolved compilation/scheduling configuration rather than assuming defaults. These are optimized settings tested, not proof of a global maximum. Further settings comparisons must use equal tuning budgets and disjoint warmup prompts.

Timing reuses `benchmark_safe_r3.bench`: two training-prompt warmups, one synchronous generate call per request, host elapsed time until complete output, initialization excluded, detected JIT-warmed repeats recorded. Report total generated output tokens divided by summed request times, alongside output-token totals, elapsed time and old/new ratios. Compilation setup cost is separate. Never infer fixed-work latency gain if output lengths change. AR/native comparisons must separately audit exact output IDs and finish reasons; changed-settings numerical disagreements are retained and investigated before scale.

`launch_jobs.py gate` launches six small existing representative gates. The full128 benchmark explicitly requires an audited per-domain approval JSON in `validation/DOMAIN_approved.json`. No automatic conversion of a job exit code into scientific validation. All raw outputs are retained, including disagreements. Old metrics are immutable and kept outside this study.

Downstream deployment uses the same active three target LoRAs and unchanged explicit/learned request manifests (12 clients), with fresh AR/native/five-W controls. Mechanistic probes require new matched performance controls. Full deployment/probe releases depend on validated integration, not merely setting compilation to mode3.
