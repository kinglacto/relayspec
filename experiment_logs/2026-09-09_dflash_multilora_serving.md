# Concurrent multi-LoRA serving with request-selected draft fusion adapters

**Measured throughput improves by1.2142× at6 concurrent clients and1.2188×
at12, versus native DFlash under the same mixed traffic.** Acceptance length
rises from5.2699 to6.3612 at both concurrency levels. Whole-workload p95
latency falls from52.97 to40.65 seconds (6 clients) and65.00 to49.29 seconds
(12 clients). KiCad contributes88.5% of generated tokens, so this is primarily
a KiCad-heavy traffic result, not a universal gain for every workload.

This deploys one BF16 Qwen3-4B target, three resident target LoRAs and one
shared frozen DFlash drafter per L40S. Mixed-adapter requests run concurrently
inside the same vLLM engine. Each request explicitly selects its target and
corresponding fitted fusion residual. There is no learned router or global
fusion-weight swap. All 1,536 measured speculative requests match the active
target's saved greedy AR token IDs and finish reasons exactly.

## Models and data

Target Qwen/Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`;
drafter z-lab/Qwen3-4B-DFlash-b16 `b74e3a329c4d963783143b1e970d95b002be72bd`.
Target LoRAs:

- Math: witcheer/qwen3-4b-gsm8k-grpo `f52e1ed1b3accd404d37a9621db0536dd99bdfc5`.
- KiCad: AbijahKaj/qwen3-4b-kicad-netlist `ba1878e0777bf02c22bcef1c3e9b79095181d455`.
- Rust: sylvester-francis/rust-mentor-4b `2e85d6d01827be0bdf44e86956807c9c8818b2b6`.

All requests activate one target LoRA; no base-only target is measured.
The CS full INT4 model is excluded because it is not a compatible target
adapter for this shared BF16 base. No target embedding/head adapter is present.
Target weights may be shared with the draft embedding/head, but their LoRA
wrapper objects and metadata are kept separate.

Reuse the exact 128 evaluation prompts per domain from the existing math
workload-transfer, KiCad mapping and Rust coding families. Dataset pins:
openai/gsm8k `740312add88f781978c0658806c59bc2815b9866`;
AbijahKaj/kicad-netlist-sft-dataset `52ce8608c3c0fd2f1b6b68e93b8784b88bc92373`;
Strandset-Rust-v1 `0a8d223302712a2b34a6ad4ce1fd679031894b3d`.
Exact messages, response caps, target AR references and tokenized prompts
are preserved in `setup/requests.json`; `prepare.py` resolves the source
manifests and uses the released tokenizer template with thinking disabled.
Response caps are 2,048 for math/Rust and 8,192 for KiCad, context limit16,384.
No task answers/tests are passed to the engine as speculative verifiers.
Task accuracy is not scored; this study measures deployment behavior.

## Adapter formula and inherited training

For each context token t belonging to request with target adapter d:

$$
h_t=[h_t^{(1)};h_t^{(9)};h_t^{(17)};h_t^{(25)};h_t^{(33)}]
\in\mathbb R^{12800},\qquad
u_t=F_0h_t+(\alpha/r)B_dA_dh_t.
$$

Here $F_0$ is the frozen2560×12800 native fusion, A is56×12800,
B is2560×56 and alpha=r=56. DFlash's native hidden RMSNorm and all later
context K/V construction are unchanged. One expert has860,160 parameters;
three independently fitted experts have2,580,480 parameters. They are reused,
not jointly retrained or initialized from the prior MoE fit.

**New training cost: zero.** The inherited math/KiCad/Rust fits took respectively
179.8/636.9/229.5 seconds on two GPUs. Source paths and hashes are recorded in
`setup/bank_provenance.json`. Each used4,096 active-target continuations capped
at4,096 tokens, with five dense BF16 context features persisted per position.
The frozen target/drafter was optimized only through the rank56 fusion factors.

Inherited objective: unchanged SpecForge OnlineDFlashModel revision
`953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`, eight sampled response anchors,
block16 with clean anchor plus15 masks (token151669), hard target-token CE:

$$
L_{\rm micro}=-\frac{1}{|S|}\sum_{(i,a,k)\in S}
\log q_\theta(x_{i,a+k}\mid h_{i,<a},x_{i,a},\mathrm{MASK}^{15})_k,
\quad k=1,\ldots,15.
$$

Only context before the anchor is visible; positions within a draft block
attend bidirectionally, blocks are isolated. Exclude clean anchors, padding
and invalid labels. No MSE, KL or balancing auxiliary loss. Two GPUs,
microbatch2/GPU, accumulation2, global8, three epochs/1,536 updates,
final checkpoint, seed42, no dev selection. Step loss averages four normalized
microbatch losses. AdamW lr1e-4, betas(.9,.999), epsilon1e-8, weight decay0,
clip1,5% warmup/cosine; FP32 trainables/BF16 autocast, Kaiming A and zero B.
Full training details remain in the source-domain reports.

## Concurrent implementation

The service uses installed vLLM0.28.0 AsyncLLM, native multi-LoRA scheduling,
DFlash and greedy verifier. `server.py` is a custom loopback HTTP streaming
frontend, not the official OpenAI-compatible endpoint. `/generate` accepts
explicit domain ID, pretokenized prompt IDs and response cap; it streams token
IDs/text/finish reason. Unknown domains, invalid token IDs and invalid caps
receive422. A disconnected request is aborted. Client tests use this real HTTP
path with multiple requests outstanding, not a serial RPC simulation.

`batch_runtime.py` connects each draft context token to the target's existing
Punica token-to-adapter metadata. It uses the upstream grouped `add_shrink`
and `add_expand` kernels, executing only the selected residual for each token.
Factors are BF16 and padded from rank56 to64 with zeros for kernel compatibility;
scale remains1, not56/64. Shrink workspace is preallocated FP32. Native $F_0$
projection remains, then the grouped residual is added to its BF16 output.
This is unmerged low-rank execution; it can round differently from the earlier
FP32-merged BF16 fusion matrix, without changing the verified target outputs.

Target LoRA slot layout may change; factor stacks are refreshed only when
that layout changes, with stable allocated addresses. No per-request Python
weight swap or learned mixture runs in the generation path. Padded drafter
batches are required and asserted so the context rows retain target token
order. The native control uses the same target adapters, tracing and service,
but leaves draft fusion unchanged. Traces count real mixed/three-domain
proposal steps. All target LoRAs are preloaded and pinned for this experiment.

The integration is custom and version-specific; installed upstream source
snapshots and hashes are in `upstream/` and `setup/upstream_hashes.json`.
The service currently exposes these three configured adapters on loopback;
authentication, arbitrary adapter loading and distributed autoscaling are not
part of this benchmark. This demonstrates concurrent shared-model serving,
not every operational requirement of an externally exposed service.

## Benchmark and results

One GPU/condition, four conditions collected in parallel within the four-GPU
cap. Each condition runs all384 requests with6 or12 concurrent HTTP clients.
Clients submit prompts in alternating math/KiCad/Rust index order and refill
immediately on completion. Engine max sequences12, batched tokens8192,
memory utilization0.8, TP1, BF16, FLASH_ATTN, prefix caching off,
async scheduling off, batch invariance on, compilation0, FULL CUDA graphs
requested with sizes1,2,4,8,16,32,64,128,192. Temperature0, top-p1, top-k−1,
seed0, nonthinking,15 speculative tokens. Statistics remain enabled.

HTTP latency starts at submission after the client semaphore and ends when
the stream completes. TTFT ends on the first nonempty token chunk; TPOT is
(completion minus first-token time)/(output tokens−1), using denominator1
for a single token. Tokenization is outside the timer for both modes.
Throughput is all output tokens divided by the concurrent workload makespan,
including the drain tail. It is not tokens divided by summed request latencies.
Initialization, warming and instrumentation snapshots are excluded; measured
intervals require zero new JIT events. Exact token agreement is checked before
aggregation. A fresh bounded concurrent AR check establishes consistency with
the existing full AR references; full AR throughput is not rerun or inferred.

| Concurrent clients | Drafter | Output tok/s | vs native | $\tau$ | Draft acceptance | Latency p50/p95 s | TTFT p50/p95 s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 6 | native | 727.86 | 1.0000× | 5.2699 | 28.47% | 7.63 / 52.97 | 0.105 / 0.123 |
| 6 | mapped | 883.78 | 1.2142× | 6.3612 | 35.74% | 7.52 / 40.65 | 0.106 / 0.119 |
| 12 | native | 1180.28 | 1.0000× | 5.2699 | 28.47% | 9.31 / 65.00 | 0.120 / 0.144 |
| 12 | mapped | 1438.51 | 1.2188× | 6.3612 | 35.74% | 8.90 / 49.29 | 0.118 / 0.143 |

$\tau$=1+$A/V$ includes the bonus token; $A/V$ is accepted draft tokens per verification
and $A/P$ is draft acceptance. These are aggregate request-verification counters,
not scheduler iteration counts. Per-domain latency/TPOT/cap statistics,
memory and all15 acceptance-position counts are in the accompanying CSVs.
A mixed-batch counter cannot be assigned to a domain without additional
instrumentation; no per-domain acceptance is fabricated.

This is one timed workload per condition. There is no independent-run
confidence interval. Closed-loop scheduling changes request overlap, so a
bootstrap of individual request latencies would not establish uncertainty in
aggregate throughput. The unequal response lengths can make KiCad dominate
traffic despite equal request counts. Prefix caching, burst/cold adapter loads
and offered-load latency curves require separate studies.

## Artifacts

Family `experiments/dflash_multilora_serving_20260909` contains the service,
client, request-indexed integration, frozen fitted bank, raw streams,
source/request hashes and bounded validation. `launch.py` and `full_pipeline.py`
provide finite Slurm orchestration with the shared four-GPU allocation ledger.
`collect.py` checks exactness and writes metrics; learned weights are unchanged.

## Domain latency detail

| Clients | Method | Domain | Latency p50/p95 s | TTFT p50/p95 s | TPOT p50/p95 ms | Capped requests /128 |
|---:|---|---|---:|---:|---:|---:|
| 6 | native | math | 1.318 / 2.628 | 0.105 / 0.109 | 9.599 / 13.798 | 0 |
| 6 | native | kicad | 35.173 / 61.546 | 0.105 / 0.110 | 7.264 / 9.676 | 18 |
| 6 | native | rust | 7.705 / 14.718 | 0.106 / 0.136 | 17.702 / 22.219 | 1 |
| 6 | mapped | math | 1.066 / 2.558 | 0.105 / 0.110 | 7.497 / 10.889 | 0 |
| 6 | mapped | kicad | 28.467 / 46.231 | 0.107 / 0.111 | 5.790 / 8.079 | 18 |
| 6 | mapped | rust | 7.594 / 14.384 | 0.107 / 0.135 | 17.045 / 21.676 | 1 |
| 12 | native | math | 1.616 / 3.292 | 0.119 / 0.123 | 11.759 / 16.499 | 0 |
| 12 | native | kicad | 42.603 / 74.251 | 0.120 / 0.127 | 8.894 / 12.021 | 18 |
| 12 | native | rust | 9.478 / 18.292 | 0.121 / 0.170 | 21.322 / 26.770 | 1 |
| 12 | mapped | math | 1.268 / 3.136 | 0.117 / 0.129 | 9.109 / 13.192 | 0 |
| 12 | mapped | kicad | 34.068 / 55.739 | 0.118 / 0.130 | 6.946 / 10.109 | 18 |
| 12 | mapped | rust | 9.066 / 17.524 | 0.119 / 0.154 | 20.985 / 26.131 | 1 |

Actual allocation cost including bounded checks and all workload warming: **1.9031 GPU-hours**; allocation span **41.80 minutes**; peak **4 GPUs**. No training ran in this study. GPU memory after warming was approximately34.41–34.46 GiB per engine including KV/cache state; this is not a weights-only measurement or evidence that adding adapters reduces memory. The preloaded source factors, padded serving factors and scratch buffer remain resident.

For a bounded reusable service, run `python3 experiments/dflash_multilora_serving_20260909/deploy.py --mode mapped --minutes 30 --port 18500`; it submits one GPU job under the shared cap. The benchmark leaves no persistent server.
