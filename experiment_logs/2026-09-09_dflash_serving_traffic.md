# Multi-LoRA serving under varied traffic composition

One shared BF16 Qwen3-4B target and one frozen DFlash serve Math/GSM8K, KiCad and Rust target LoRAs through vLLM AsyncLLM. Request identity selects the corresponding target and draft correction. There is no learned router, target substitution or global model-weight swap.

The Math/KiCad correction architecture selected from the fully reported standalone comparison is **bias_fusion**, using the largest geometric mean of their two native-relative speed ratios. This selection uses standalone evaluation and is explicitly exploratory. Rust retains its existing fusion-r56. No new fitting occurs in this serving study.

**Implementation.** Reuse the audited loopback streaming HTTP frontend, upstream target LoRA manager, Punica grouped LoRA kernels and batch-invariant DFlash verifier. The frontend and correction-routing integration are custom. Fusion factors use alpha/rank = 1 and are zero-padded from 56 to 64 for grouped kernels. If the selected architecture includes bias, a slot-indexed FP32 vector is added before original RMSNorm; bias-only domains skip fusion multiplication through a separate upstream Punica mapping. Kernel checks compare mixed and repeated adapter IDs to explicit per-row corrections before benchmark release. They also use strong, distinguishable synthetic corrections to expose routing errors that could be hidden by a small fitted update; the fitted bank is restored before any benchmark generation.

**Workloads.** Twelve concurrent closed-loop clients; 384 requests/trial. Each of three profiles has two predeclared seeded orders. Equal requests uses 128/domain; KiCad-light uses 186 Math, 12 KiCad, 186 Rust; Math/Rust uses 192 each and no KiCad. Each domain’s existing 128 prompt pool is shuffled independently and cycled when quota exceeds 128. Native and mapped modes use exactly the same schedule and GPU allocation in each trial; mode order reverses between repetitions. This includes repeated prompts, not 384 independent questions. Prefix caching remains disabled.

All prompts use the pinned nonthinking template, temperature 0 / top_p 1, top-k disabled (resolved top_k=0). Math/Rust response cap 2,048; KiCad 8,192; context 16,384; 12 maximum sequences; 8,192 maximum batched tokens. L40S, vLLM 0.28.0, three resident target adapters. Model startup and warmup are excluded; throughput includes workload drain and HTTP overhead. End-to-end request latency starts when a client slot is admitted, excluding semaphore queue wait.

| Profile / repetition | Native tok/s | Adapted tok/s | × native | τ native → adapted | p95 latency native → adapted (s) |
|---|---:|---:|---:|---:|---:|
| equal_requests/0 | 1146.03 | 1404.81 | 1.2258 | 5.270 → 6.365 | 63.45 → 48.40 |
| equal_requests/1 | 1163.58 | 1411.21 | 1.2128 | 5.270 → 6.365 | 62.00 → 48.62 |
| kicad_light/0 | 816.05 | 873.20 | 1.0700 | 3.431 → 3.691 | 17.67 → 16.83 |
| kicad_light/1 | 772.03 | 863.94 | 1.1191 | 3.398 → 3.696 | 17.18 → 16.44 |
| math_rust/0 | 706.38 | 727.54 | 1.0300 | 2.814 → 2.944 | 13.81 → 13.70 |
| math_rust/1 | 717.91 | 745.02 | 1.0378 | 2.799 → 2.927 | 13.78 → 13.66 |

For domain d, the ideal interface is $u_d=F_0h+B_dA_dh+b_d$, with b=0 for Rust. The grouped implementation casts A/B to BF16, uses the upstream shrink/expand kernels, then adds the FP32 bias before RMSNorm. If Q denotes BF16 rounding and products denote their kernel accumulations, its staging is $u_0=Q(F_0h)$ and $u_d=Q(Q(u_0+Q(B_dQ(A_dh)))+b_d)$. Static standalone exports fold BA into a weight matrix instead, so proposal numerics need not be identical across the two execution paths. Both are independently checked against the same target output contract.

The kernel gate includes fitted factors, seven low-amplitude cases matching staged BF16 arithmetic bit for bit, and seven strong synthetic routing cases. This separates expected rounding from wrong adapter selection. The selected bias+fusion and fusion-only standalone ratios were statistically indistinguishable; selection follows the declared point-estimate rule rather than establishing a combined-architecture advantage.

All 4,608 timed requests match their requested active-target AR token IDs and finish reasons exactly. τ=1+accepted draft tokens/verification iterations. Aggregate counters reconcile with per-position survival. Both repetitions are shown; two trials do not justify a precise hardware confidence interval.

| Profile / repetition / domain | Output token share % | p95 latency native → adapted (s) | Native/adapted p95 ratio |
|---|---:|---:|---:|
| equal_requests/0/math | 2.6 | 3.17 → 2.97 | 1.070 |
| equal_requests/0/kicad | 88.5 | 75.02 → 55.76 | 1.345 |
| equal_requests/0/rust | 8.8 | 17.90 → 17.33 | 1.033 |
| equal_requests/1/math | 2.6 | 3.17 → 3.06 | 1.033 |
| equal_requests/1/kicad | 88.5 | 74.37 → 55.56 | 1.338 |
| equal_requests/1/rust | 8.8 | 17.85 → 17.64 | 1.012 |
| kicad_light/0/math | 15.2 | 3.14 → 2.90 | 1.082 |
| kicad_light/0/kicad | 32.5 | 55.72 → 44.02 | 1.266 |
| kicad_light/0/rust | 52.3 | 17.25 → 16.57 | 1.041 |
| kicad_light/1/math | 15.2 | 3.08 → 3.00 | 1.027 |
| kicad_light/1/kicad | 34.5 | 68.38 → 50.52 | 1.354 |
| kicad_light/1/rust | 50.3 | 16.33 → 15.92 | 1.026 |
| math_rust/0/math | 22.3 | 2.91 → 2.68 | 1.086 |
| math_rust/0/rust | 77.7 | 16.28 → 16.09 | 1.012 |
| math_rust/1/math | 23.2 | 2.79 → 2.71 | 1.032 |
| math_rust/1/rust | 76.8 | 15.70 → 15.81 | 0.994 |

**Additive-work diagnostic.** With baseline work fractions $f_d$ and domain speedups $s_d$, Amdahl’s additive-work estimate is $S=(\sum_d f_d/s_d)^{-1}$. We additionally compute the ratio of summed standalone per-request native/adapted times for each exact schedule. Those are cost-weighted estimates, not token-share weighting. Concurrent batching, queue interactions and workload drain can change measured throughput, so the live makespan remains the decisive result. Rust standalone times in this diagnostic are inherited.

| Profile / repetition | Serial-cost ratio | Observed serving ratio | Allocated GiB native → adapted |
|---|---:|---:|---:|
| equal_requests/0 | 1.2131 | 1.2258 | 34.459 → 34.414 |
| equal_requests/1 | 1.2131 | 1.2128 | 34.459 → 34.414 |
| kicad_light/0 | 1.0762 | 1.0700 | 34.459 → 34.414 |
| kicad_light/1 | 1.0902 | 1.1191 | 34.459 → 34.414 |
| math_rust/0 | 1.0455 | 1.0300 | 34.459 → 34.414 |
| math_rust/1 | 1.0450 | 1.0378 | 34.459 → 34.414 |

Allocated GPU memory includes model state, runtime buffers and the engine-sized KV cache. It is a whole-engine snapshot, not a direct measurement of per-adapter storage savings.

**Warmup contract.** A short mixed-adapter warmup is followed, when needed, by complete workload-shaped warmup passes. The allowance is four such passes for Math/Rust repetition 1 and one for the other trials; the first JIT-free pass is measured. Only a pass with zero new JIT events enters the throughput table. All warmup outputs are also checked against target references. The extra warmup cost remains in the allocation audit.

| Profile / repetition | Additional workload warmup native → adapted (s) |
|---|---:|
| equal_requests/0 | 631.2 → 516.3 |
| equal_requests/1 | 623.9 → 512.5 |
| kicad_light/0 | 223.0 → 208.7 |
| kicad_light/1 | 239.4 → 213.8 |
| math_rust/0 | 179.9 → 174.9 |
| math_rust/1 | 172.9 → 166.5 |

**Finding.** Equal domain request counts give 1.213–1.226× throughput, but KiCad supplies 88.5% of output tokens in that workload. With only 12 KiCad requests, its token share falls to 32.5–34.5% and measured speedup is 1.070–1.119×. Removing KiCad yields 1.030–1.038×. The deployment benefit is therefore strongly workload-dependent; the largest ratio is not a generic three-domain serving gain. The additive standalone-cost estimates track this ordering. Request-level tail latency can improve differently from whole-workload throughput, and Rust’s p95 benefit is negligible in these trials.

**Artifacts and limits.** setup/protocol.json and requests_*.json fix every schedule, decoding contract and selection rule. setup/selection.json records chosen checkpoint hashes; triple_bank.pt preserves the selected corrections. Full raw streamed outputs, timings, counters and memory snapshots are in measurements/. results/per_domain.csv adds p50/p95 TTFT and time-per-output-token, request counts and capped outputs. Warmup durations, proposed/accepted counts and survival curves remain in results/. Source files are server.py, batch_runtime.py, batch_worker.py, benchmark.py and collect.py; immutable Slurm recipes record each launch. Target and data pins inherit the [original shared serving study](2026-09-09_dflash_multilora_serving.md). This evaluates the specified finite trusted-loopback workload, not a public-service SLA or unseen production traffic.

**Measured allocation cost.** 2.6167 GPU-hours, including startup and validation. All study jobs are terminal; cross-study peak was 4 GPUs. Allocation details are in `experiments/dflash_serving_traffic_20260909/results/resources.json`. Existing feature caches remain available.
