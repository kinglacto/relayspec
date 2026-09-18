# Multi-LoRA mixture and learned target-router deployment

Updated 2026-09-13 10:25 UTC. **Current optimized-vLLM Qwen3-4B results on one L40S per benchmark.** Pending means no completed validated measurement is available; it does not imply that the job is running.

The workload is the same 384 requests: 128 each from GSM8K, KiCad and NanoCoder, with fixed order and response caps. Every request uses its target LoRA. The mapper is the selected **five full W, AUF, 4096 training examples/domain, 32 anchors, one epoch**; the three fitted banks are reused. No body-LoRA comparator or MoE drafter is used here.

**Explicit mixture:** the request supplies its adapter ID. **Learned target router (“MoE”):** a frozen prompt classifier selects a target LoRA and its matching frozen mapper bank. This is request-level routing, not token-level mixing of target weights. Both use one shared target backbone and one shared native DFlash backbone.

## Explicit-ID mixture: client-count ablation

Engine capacity is fixed at 32 sequences while concurrent clients vary. TPS below is **mean per-request tokens/s**, not aggregate server throughput. Under concurrency, requests share the GPU: per-request TPS can fall while total server TPS rises. For example, the completed12-client learned-router mapper run serves about3196 aggregate tokens/s while averaging about202 tokens/s per request. The fit-time column is inherited per-domain cost in GSM8K / KiCad / NanoCoder order; no mapper retraining occurred for different client counts.

| Clients | AR TPS | Native DFlash TPS | Five-W TPS | EAGLE-3 TPS | Five-W gain vs native | Five-W × AR | Five-W acceptance | Mapper fit min (G / K / N) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 64.39 | 270.21 | 390.71 | 135.14 | 44.60% | 6.067× | 10.46 | 2.66 / 5.32 / 2.76 |
| 4 | 55.44 | 192.75 | 283.22 | 111.32 | 46.93% | 5.109× | 10.51 | 2.66 / 5.32 / 2.76 |
| 8 | 49.44 | 171.82 | 246.99 | 92.52 | 43.75% | 4.996× | 10.46 | 2.66 / 5.32 / 2.76 |
| 16 | 40.91 | 124.67 | 175.93 | 73.87 | 41.12% | 4.300× | 10.50 | 2.66 / 5.32 / 2.76 |
| 32 | 31.01 | 75.22 | 108.14 | 58.31 | 43.77% | 3.488× | 10.58 | 2.66 / 5.32 / 2.76 |

## Twelve-client reference: explicit mixture versus learned routing

These runs use capacity 12 and are separate from the fixed-capacity 32 ablation above. All methods within a routing policy receive the same selected targets. AR and native require no mapper fitting; the router is trained once and reused by all learned-routing methods.

| Routing | Method | Mean TPS | Gain vs native | × AR | Acceptance | Mapper fit min (G / K / N) | Router fit CPU s |
|---|---|---:|---:|---:|---:|---|---:|
| Explicit ID | AR | 43.81 | -68.48% | 1.000× | — | 0 / 0 / 0 | 0.000 |
| Explicit ID | Native DFlash | 138.99 | 0.00% | 3.173× | 5.87 | 0 / 0 / 0 | 0.000 |
| Explicit ID | Five-W AUF | 202.42 | 45.64% | 4.621× | 10.50 | 2.66 / 5.32 / 2.76 | 0.000 |
| Explicit ID | EAGLE-3 | 78.53 | -43.50% | 1.793× | 2.56 | 0 / 0 / 0 | 0.000 |
| Learned router | AR | 43.80 | -68.81% | 1.000× | — | 0 / 0 / 0 | 0.889 |
| Learned router | Native DFlash | 140.44 | 0.00% | 3.206× | 5.83 | 0 / 0 / 0 | 0.889 |
| Learned router | Five-W AUF | 201.98 | 43.82% | 4.611× | 10.46 | 2.66 / 5.32 / 2.76 | 0.889 |
| Learned router | EAGLE-3 | 78.71 | -43.96% | 1.797× | 2.56 | 0 / 0 / 0 | 0.889 |

**Router held-out accuracy: 99.74% (383/384).** It trained on 12,288 prompt-only labeled examples in 0.889 CPU seconds, with 98,307 parameters. Confusion matrix (rows=true, columns=selected, order GSM8K/KiCad/NanoCoder): `[[128, 0, 0], [0, 128, 0], [1, 0, 127]]`. This is domain-routing accuracy, not answer accuracy.

## Inherited mapper fitting costs

| Domain | Examples | Anchors | Epochs | Trainable parameters | Fit seconds | Fit minutes | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 4096 | 32 | 1 | 32,768,000 | 159.76 | 2.66 | 0.0888 |
| KiCad | 4096 | 32 | 1 | 32,768,000 | 319.25 | 5.32 | 0.1774 |
| NanoCoder | 4096 | 32 | 1 | 32,768,000 | 165.37 | 2.76 | 0.0919 |

These are optimizer fitting costs, excluding earlier rollout generation and feature extraction. Each fitted map is folded into its fusion matrix before serving; the runtime selects the matching fusion bank for each request/token group.

## Operational metrics for completed runs

Aggregate TPS includes workload drain; request latency excludes waiting for the client semaphore. TTFT and TPOT are measured through loopback streaming HTTP. GPU memory is the allocator's reserved memory at the final snapshot, not an independently measured peak. Fitting times are the inherited costs above and do not change between these rows.

| Routing | Clients / capacity | Method | Aggregate TPS | Mean latency s | TTFT s | TPOT ms | Acceptance | Reserved GiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| learned | 12 / 12 | ar | 503.17 | 40.891 | 0.106 | 22.603 | — | 34.82 |
| learned | 12 / 12 | eagle3 | 960.25 | 21.283 | 0.106 | 12.470 | 2.56 | 34.67 |
| learned | 12 / 12 | mapped | 3195.90 | 6.304 | 0.114 | 5.217 | 10.46 | 34.56 |
| learned | 12 / 12 | native | 1824.21 | 11.035 | 0.114 | 7.175 | 5.83 | 34.90 |
| oracle | 1 / 32 | ar | 63.93 | 28.182 | 0.086 | 15.204 | — | 34.75 |
| oracle | 1 / 32 | eagle3 | 136.27 | 13.087 | 0.043 | 7.263 | 2.54 | 34.57 |
| oracle | 1 / 32 | mapped | 516.24 | 3.444 | 0.043 | 2.689 | 10.46 | 33.62 |
| oracle | 1 / 32 | native | 291.61 | 6.033 | 0.046 | 3.695 | 5.78 | 33.63 |
| oracle | 4 / 32 | ar | 226.28 | 30.938 | 0.092 | 17.726 | — | 34.75 |
| oracle | 4 / 32 | eagle3 | 484.34 | 14.628 | 0.070 | 8.811 | 2.54 | 34.57 |
| oracle | 4 / 32 | mapped | 1572.09 | 4.485 | 0.079 | 3.753 | 10.51 | 33.68 |
| oracle | 4 / 32 | native | 889.11 | 7.993 | 0.081 | 5.174 | 5.79 | 33.75 |
| oracle | 8 / 32 | ar | 390.70 | 35.621 | 0.099 | 19.937 | — | 34.78 |
| oracle | 8 / 32 | eagle3 | 775.09 | 17.985 | 0.083 | 10.606 | 2.54 | 34.60 |
| oracle | 8 / 32 | mapped | 2689.53 | 5.207 | 0.093 | 4.290 | 10.46 | 33.82 |
| oracle | 8 / 32 | native | 1534.73 | 9.169 | 0.094 | 5.834 | 5.91 | 33.91 |
| oracle | 12 / 12 | ar | 491.38 | 40.834 | 0.107 | 22.582 | — | 34.82 |
| oracle | 12 / 12 | eagle3 | 967.81 | 21.240 | 0.106 | 12.515 | 2.56 | 34.67 |
| oracle | 12 / 12 | mapped | 3227.26 | 6.352 | 0.112 | 5.269 | 10.50 | 34.56 |
| oracle | 12 / 12 | native | 1842.77 | 11.472 | 0.115 | 7.261 | 5.87 | 34.82 |
| oracle | 16 / 32 | ar | 595.46 | 44.556 | 0.112 | 24.305 | — | 34.82 |
| oracle | 16 / 32 | eagle3 | 1150.17 | 22.824 | 0.104 | 13.413 | 2.53 | 34.72 |
| oracle | 16 / 32 | mapped | 3693.09 | 7.430 | 0.129 | 6.030 | 10.50 | 34.26 |
| oracle | 16 / 32 | native | 2097.75 | 12.880 | 0.129 | 8.055 | 5.83 | 34.10 |
| oracle | 32 / 32 | ar | 827.73 | 60.910 | 0.141 | 32.775 | — | 34.90 |
| oracle | 32 / 32 | eagle3 | 1639.70 | 30.780 | 0.151 | 17.379 | 2.55 | 34.89 |
| oracle | 32 / 32 | mapped | 4323.96 | 12.221 | 0.213 | 9.940 | 10.58 | 34.76 |
| oracle | 32 / 32 | native | 2439.74 | 20.736 | 0.210 | 13.474 | 5.79 | 34.58 |

## Measurement contract and interpretation

For request i, let Tᵢ be generated tokens and tᵢ its measured latency. Primary mean TPS is (1/N)ΣᵢTᵢ/tᵢ; percentage gain is 100(meanTPS_method/meanTPS_native−1). Aggregate serving TPS isΣᵢTᵢ divided by elapsed workload time. These measure different aspects of serving and must not be interchanged. Acceptance is 1 + accepted draft tokens/verification rounds from timed counter deltas, including the bonus token.

The backend uses optimized vLLM compilation mode 3, CUDA graphs, supported asynchronous scheduling, BF16, and disabled batch-invariant execution. Prefix caches are reset before timing. Only complete measurements with zero JIT events during the timed interval enter these tables. Baselines are paired by device type, target size, client count, engine capacity, routing policy and ordered request/target IDs.

EAGLE-3 uses vLLM's three speculative tokens; DFlash uses fifteen. This is a disclosed backend configuration difference, not a proposal-budget-matched algorithm comparison. EAGLE's Transformers standalone tree configuration is different again. Token-agreement and output-length validity checks were waived; these tables do not establish bitwise equality. These are tested optimized settings, not proof of a global performance maximum.

The five-W mapper retains roughly 41–47% higher mean request TPS than native DFlash across the completed client-count settings. Learned routing retains a similar benefit at 12 clients. This is a measured deployment result for these workloads, checkpoints and hardware; broad production generalization and repeat-run variability remain separate questions.

## Additional hardware and target-size work

Qwen3-8B math/CodeAlpaca mixture and learned-router serving are in progress; completed measurements appear below as they become available. The frozen 8B router has 255/256 correct held-out routes (99.61%) and took 3.23 CPU seconds to fit. A100 and DGX Spark evaluations are deferred by the user and excluded from the current run scope.

Sources: `experiments/dflash_portable_deployment_20260913/results/comparison.json`, `experiments/dflash_peak_deployment_20260912/measurements/`, and its `results/router.json`. Exact source filenames and metrics are retained in the comparison JSON. Regenerate this report with `python3 experiments/dflash_portable_deployment_20260913/report.py` followed by `python3 scripts/report_mixture.py` after collecting results.

## Qwen3-8B completed serving measurements

Two-domain workload:128 math and128 CodeAlpaca requests. Other cells remain pending. Fitting costs are4.06 /4.02minutes for math/code respectively, excluding generation and extraction.

| Routing | Clients | Method | Mean TPS | Aggregate TPS | Gain vs native | × AR | Acceptance | Fit min (math / code) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| learned | 12 | ar | 34.20 | 394.54 | -68.33% | 1.000× | Pending | 0 / 0 |
| learned | 12 | eagle3 | 63.43 | 737.91 | -41.27% | 1.855× | 2.35 | 0 / 0 |
| learned | 12 | mapped | 124.28 | 1384.27 | 15.07% | 3.634× | 6.01 | 4.06 / 4.02 |
| learned | 12 | native | 108.00 | 1248.05 | 0.00% | 3.158× | 5.18 | 0 / 0 |
| oracle | 1 | ar | 39.22 | 39.69 | -75.01% | 1.000× | Pending | 0 / 0 |
| oracle | 1 | eagle3 | 77.87 | 80.67 | -50.39% | 1.985× | 2.38 | 0 / 0 |
| oracle | 1 | mapped | 183.69 | 178.59 | 17.02% | 4.683× | 5.93 | 4.06 / 4.02 |
| oracle | 1 | native | 156.97 | 159.17 | 0.00% | 4.002× | 5.19 | 0 / 0 |
| oracle | 4 | ar | 35.38 | 143.12 | -72.85% | 1.000× | Pending | 0 / 0 |
| oracle | 4 | eagle3 | 72.74 | 299.96 | -44.18% | 2.056× | 2.35 | 0 / 0 |
| oracle | 4 | mapped | 150.72 | 593.43 | 15.66% | 4.260× | 5.90 | 4.06 / 4.02 |
| oracle | 4 | native | 130.31 | 525.87 | 0.00% | 3.683× | 5.06 | 0 / 0 |
| oracle | 8 | ar | 35.20 | 272.58 | -70.70% | 1.000× | Pending | 0 / 0 |
| oracle | 8 | eagle3 | 68.61 | 555.52 | -42.90% | 1.949× | 2.36 | 0 / 0 |
| oracle | 8 | mapped | 139.09 | 1043.65 | 15.76% | 3.951× | 5.91 | 4.06 / 4.02 |
| oracle | 8 | native | 120.15 | 931.62 | 0.00% | 3.413× | 5.11 | 0 / 0 |
| oracle | 16 | ar | 33.51 | 495.40 | -65.49% | 1.000× | Pending | 0 / 0 |
| oracle | 16 | eagle3 | 62.56 | 945.01 | -35.58% | 1.867× | 2.37 | 0 / 0 |
| oracle | 16 | mapped | 110.93 | 1431.21 | 14.22% | 3.310× | 5.90 | 4.06 / 4.02 |
| oracle | 16 | native | 97.12 | 1482.33 | 0.00% | 2.898× | 5.17 | 0 / 0 |
| oracle | 32 | ar | 30.59 | 512.06 | -50.64% | 1.000× | Pending | 0 / 0 |
| oracle | 32 | eagle3 | 55.80 | 1270.93 | -9.96% | 1.824× | 2.37 | 0 / 0 |
| oracle | 32 | mapped | 70.05 | 1521.07 | 13.03% | 2.290× | 5.99 | 4.06 / 4.02 |
| oracle | 32 | native | 61.98 | 1569.56 | 0.00% | 2.026× | 5.20 | 0 / 0 |
