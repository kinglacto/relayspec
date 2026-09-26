# Paper expansion: current status

Updated: **24 September 2026**. **E2 is complete**, including all 40 fits and
declared LoRA, placement, and cross-transfer timing groups. The post-E2
**matched-domain extension is also complete**: six T1 fits and 18 mapped timing
passes, followed by four T2/T4 fits, 12 mapped timing passes and six required
one-pass controls across CodeAlpaca and Chat. E2c is not specified or
launched. E3 passed its bounded gate; its six full deterministic solves,
objective diagnostics, exact-checkpoint decode gates and three-pass mapped
evaluations were submitted on 24 September. Five mapped cohorts are released;
T1 Chat remains held behind its still-running solve and exact-checkpoint gate.
E4--E5 have bounded validation evidence but no full scientific run.

The budget ledger currently records **845.282909 approved GPU-hours**,
**785.066242 used**, **60 GPU-hours actively reserved for E3**, and **0.216667
unreserved**. Its concurrency ceiling is not an instruction to launch unrelated
work. Live scheduler state and the validation gate must still be checked before
any future execution.

The current scientific handoff is [context.md](context.md). E2 results are in
[expansion_results.md](expansion_results.md). The T1 matched-domain extension
is in [matched_domain_robustness.md](matched_domain_robustness.md) and its
[experiment log](experiment_logs/2026-09-23_dflash_matched_domain_robustness.md).
The completed T2/T4 controls are in the
[24 September experiment log](experiment_logs/2026-09-24_dflash_matched_domain_t2_t4.md)
and the execution package at
[experiments/dflash_matched_domain_t2_t4_20260923](experiments/dflash_matched_domain_t2_t4_20260923/README.md).

## T2/T4 matched-domain controls — completed 24 September

The exact released Chat and CodeAlpaca cohorts used by the completed T1 control
were extended to T2 and T4. Each pair received fresh target-generated
rollouts and paired source/target hidden features; no T1 tensor is reused. T2
uses Qwen3-4B target rollouts with Qwen3-8B source features. T4 uses
Llama-3.1-8B target rollouts with Qwen3-4B source features and the canonical
shared-prefix tokenizer alignment.

The bounded gate covered both pairs, both domains, short and cap-reaching
outputs, token boundaries, feature shapes, finite values, deterministic 25%
position selection, and T4 alignment. All 24 machine-checked records and 12
manually reviewed outputs passed with zero unresolved discrepancies. The
complete collection, alignment, fitting and evaluation scheduler graph is in
the [launch receipt](experiments/dflash_matched_domain_t2_t4_20260923/launch_receipt.json).
All four caches were completed and audited. One canonical five-map MSE mapper
was fitted per pair/domain, and each mapped checkpoint received three
Transformers timing passes on its fixed 128-prompt heldout. T2 Chat reuses
exact compatible controls; T2 CodeAlpaca and both T4 domains use one-pass
AR/native controls because the heldout cohort or prompt tokens differ. Full
recipes and results are in [expansion_results.md](expansion_results.md) and the
[machine-readable summary](experiments/dflash_matched_domain_t2_t4_20260923/results/summary.json).

## Scratch dependency boundary — 23 September

The read-only audit under `node_inventory/storage_audit_20260923/` found
5.459 TB of project data on node08 and 5.109 TB on node09 before cleanup.
The revised E3 is same-domain only. T2/T4 require their target-specific matched-domain feature caches. The deleted T1 matched-domain tensors must be recaptured from retained rollouts before a full solve; the original cross-domain caches are no longer E3 inputs. After final dependency and active-job checks, the
1.916 TB of completed E2 new-subset feature tensors and 0.426 TB of completed
T1 matched-domain feature tensors were deleted on 23 September. This removed
2,341,650,653,184 bytes across 240,826 files while preserving raw rollouts,
manifests, fitted checkpoints, exports, results, and validation evidence.
Receipts are in `maintenance/cache_cleanup_20260923/`. E4 cross-tokenizer dependencies remain protected; any later deletion of original cross-domain caches requires a separate dependency audit because other analyses may still reference them.
After cleanup, the RelaySpec project trees occupy 3.814 TB on node08 and 4.413
TB on node09; their filesystems report 11.055 TB and 10.721 TB free.

# Archived E2 execution record — 20--21 September 2026

The timestamped scheduling notes below preserve how E2 was executed. They are
historical and do not describe an active queue.

## Latest priority and cache policy — 21 September

Prioritize temperature-0 evaluation of the two new checkpoints before their temperature-1 measurements. T1’s released script already has this order; retain it for T2/T4. Do not repeat original greedy checkpoints or completed passes. Feature-cache deletion depends on completed fitting/export validation and future data dependencies, not on finishing sampled inference: inference uses exported checkpoints.

The approved E2 LoRA cleanup deleted only 24,566 derived feature tensors (594.16 GiB) after exact token-rollout provenance and live/queued dependency checks. All original token sequences, fitted weights, optimizer checkpoints, manifests, metadata and measured results remain. Receipts are in `maintenance/cache_cleanup_20260921/`. Additional cleanup remains subject to the same checks. The revised E3 does not use those original cross-domain caches; it binds the released same-domain CodeAlpaca/Chat cohorts instead.


## Corrected seed/temperature coverage — latest user clarification

The user confirms that pre-expansion main evaluations were **greedy, temperature 0**, and requests **0 and 1 only**. The briefly mentioned 0.7 setting is withdrawn; no 0.7 jobs were launched and no temperature-1 jobs were stopped.

| Temperature | Original trained checkpoint | Two newly trained subset checkpoints (43/44) |
|---|---|---|
| 0, greedy | Reuse the saved measurement; **zero mapper reruns** | Evaluate both; three timing passes each for headline rows |
| 1, sampled | First evaluation of the existing checkpoint; **no retraining** | Evaluate both; three timing passes each for headline rows |

All three checkpoints must be represented at each temperature. Original-checkpoint measurements use one pass; newly fitted headline checkpoints retain the approved three-pass timing. Training-subset count and timing-pass count are different. Table 3 placement variants remain greedy-only. Reuse any genuinely matching completed artifact before launching anything.

The old statement that original temperature-1 results already existed was incorrect. The scheduling correction adds **17 original-checkpoint temperature-1 cohorts**, each one pass, plus **17 first native temperature-1 passes** to combine with the two already planned fresh native passes. Each native average remains shared across training seeds. This adds **zero fits and 34 passes**: E2 becomes **331 added full timing passes / 110 evaluation cohorts**, with **40 fits unchanged** (including the KiCad AR addition). The full expansion pass forecast becomes 481. No new AR repeats are implied; do not report sampled speedups against a greedy AR denominator. The original pinned `timing_matrix.json` is supplemented by `validation/e2_original_temperature1_addendum.json` so active scientific contract hashes and completed outputs remain unchanged.

**Readiness (21 September 00:28 UTC):** all 26 original/native sampled bounded checks for LoRA and T1/T2 passed automated and manual review; full first sampled measurements are queued as **36101**. T4 native checks passed and its missing shared native timing passes are queued as **36102**. The explicit custom T4 sampled bridge passed CPU probability/boundary tests and four-workload GPU/manual checks; first sampled original-T4 evaluations are queued as **36103**. Its deterministic retokenized proposal strategy differs from upstream same-tokenizer stochastic drafting and is recorded in the contracts. Completed greedy measurements remain reused.


**Historical scheduling policy (21 September):** four assistant GPUs total. Both one-GPU evaluation lanes ran alongside the two-GPU fit chain. This paragraph records E2 scheduling and is not a live queue instruction.

**Historical authorization:** E2 was authorized at a maximum of four assistant GPUs and subsequently completed. This sentence describes E2 only; E3 fitting was separately authorized and launched on 24 September. Cached first-seed values remained single-pass.

Current campaign (21 September 20:25 UTC): **E2 is complete.** All **40/40 fits**, **96/96 cross-transfer checkpoint/reference groups**, and **24/24** final cross-transfer comparisons are complete; **0/240 cross-transfer timing slots remain**. The repository contains **315 completed new timing passes**, with compatible historical greedy measurements represented separately in their audited imports. LoRA headline and placement measurements are also complete. All E2 GPU jobs are terminal, active reservations are zero, and no logged runtime error is present. [expansion_results.md](expansion_results.md) records full recipes, fitting times, completed passes and aggregates, including the explicit historical T2/T4 input-copy timing qualification. `validation/e2_launch.json` and the final Slurm poll preserve the execution record.

KiCad continuation **35938** completed after **35902** reached its allocation timeout. It skips complete timing passes and resumes missing outputs only after a clean completion or allocation timeout; unexplained runtime failures require review. The former fit dependency on evaluations was removed when the cap increased to four GPUs; all 34 LoRA fits have now completed. This continuation is part of the same E2 evaluation, not an additional scientific repeat.

A CPU audit job requested zero GPUs but was assigned one by the scheduler and overlapped a two-GPU fit for 74 seconds. It completed without GPU computation. This allocation-cap exception is recorded in `validation/cpu_scheduler_allocation_review.json`; subsequent jobs are submitted held, their post-plugin GPU request inspected, and only then released within explicit dependency lanes.


**Evaluation priority (latest user steering):** run evaluations as soon as their fits and checkpoint checks finish. Do not wait for the whole fit campaign. Under the four-GPU cap, two one-GPU evaluation lanes run alongside the two-GPU fit chain. Missing-data collection and audit checks follow the fit chain in its two freed slots.

Queue audit at 18:53 UTC found four pending collection scripts with their executable command omitted. They had not run. Their corrected scheduler-stored scripts were verified before release: T1 generation **35973** → capture **35974** → existing T1 binding; T2 generation **35977** starts after AR 35958, then capture **35978** and binding 35830; T4 generation **35975** → capture **35976**. T1 generation waits for the final KiCad fit; T4 generation waits for KiCad output checks. This uses the two fit/check slots and preserves the four-GPU cap. Raw T1 rollouts are reused. Exact replacement evidence: `validation/ops/collection_queue_repair.json`.

## T4 capture scheduling: exact CPU alignment cache

Canonical all-prefix alignment took 16–26 seconds for long sampled rollouts in a CPU-only check. The previous capture stage performed all alignment serially before loading either model. The unchanged alignment function is now evaluated on CPUs while generation continues; exact dictionaries are compressed and cached with tokenizer, implementation, input and result hashes. Four length-stratified cache checks preserved every returned value and matched independently measured eligible-position counts. No token selection, training input, feature value, or original scientific contract is changed.

Snapshot jobs **36072–36075** each request two CPUs and **zero GPUs**, and process disjoint filename-hash partitions of the currently available rollouts. Subsequent snapshots are required for later generated records. The eight-/four-CPU requests 36070/36071 were unexpectedly rewritten by Slurm to include a GPU; they were cancelled while held, before allocation or computation. The released two-CPU tasks were verified GPU-free.

GPU capture **35976 is held** until the complete required cache has been audited and the cached-capture wrapper explicitly authorized. Generation and the evaluation lane continue. A completed snapshot does **not** establish complete T4 coverage. Evidence: `validation/t4_alignment_cache_audit.json`, `validation/t4_alignment_cache_release.json`, per-job reports, and `validation/ops/t4_alignment_snapshot_jobs.json` under the expansion experiment. Full capture authorization remains false.

## E2 addition: KiCad AR at 2,048 tokens (approved 20 September)

Add **one full evaluation cohort / one timing pass, zero fits** for target-only Qwen3-4B + the pinned KiCad LoRA. Use the unchanged 128 heldout KiCad prompts, canonical upstream Transformers DFlash block-size-1 AR path, BF16/SDPA on L40S, greedy temperature 0, top-p 1/top-k 0, thinking disabled, and **2,048 maximum new tokens**. Preserve natural EOS, the same tokenizer/prompt contract, excluded warmup and synchronized generation-only timer. This is the missing matched AR denominator for all three RelaySpec checkpoints, **not an AR rerun per training subset**. Keep the old 8,192-cap AR data separately.

Run a small upstream-path preflight and inspect its saved outputs before releasing the full job. Queue within the **four-GPU total cap**; no running evaluation is stopped. Scripts: `validation/ops/kicad_ar2048_check.sh` and `kicad_ar2048_full.sh` under the expansion experiment. Scheduler receipts and release evidence remain in `validation/`; do not create a scientific preflight log. Status: **preflight 35957 completed and manually audited; full evaluation 35958 completed, all 128 prompts**. Scheduler submission/release is recorded in `validation/e2_launch.json`.

This raises E2 from **296 to 297 added full timing passes**, and from **92 to 93 evaluation cohorts**, with **40 fits unchanged**. The overall expansion schedule gains one pass (446 → 447); earlier counts elsewhere describe the pre-addition schedule. After completion, report mean request TPS, pooled TPS, request latency, output-token count and cap/EOS rate, and recompute the three-checkpoint RelaySpec-vs-AR ratio using this shared baseline. Acceptance length is not applicable to AR.

**Completed AR result:** mean request TPS **39.308**, pooled TPS **39.309**. Native DFlash: **145.049 TPS, 3.690× AR**. RelaySpec three-checkpoint mean: **302.925 TPS, 7.706× AR, 2.088× native**. AR is one timing pass; the original mapper remains its cached single pass and each new mapper averages three. Matched-contract checks passed. Complete measured latency, output counts, stopping rates and per-checkpoint metrics: `experiments/paper_expansion_20260919/results/kicad_ar2048_reference.json` and its companion Markdown table.

# Paper expansion plan

Updated: 24 September 2026. **E2, the T1/T2/T4 matched-domain extensions and E3 same-domain closed-form regression are complete. E2c, E4 and E5 are not launched.** Dataset/question manifests are locked. This is the canonical tracker for the five requested additions to the paper in `ICLR/`. Standard evaluations use a maximum of 2,048 response tokens, including KiCad and both temperatures. The separate planned vLLM long-generation study uses 8,192 and 16,384 maximum output tokens with one existing canonical seed. Existing completed studies and raw outputs remain unchanged. Completed compatible experiments must not be repeated except where this document explicitly declares a missing measurement.

**Timing record:** Section 14 defines the completed E2 timing policy: two added shared-native passes, three timing passes for newly fitted headline mappers, and cached first-seed values reused single-pass. Its long-output one-pass rule applies only if E5 is later launched. The older 218/446 forecasts are planning snapshots; use completed-result inventories for achieved counts.

**Latest completed scientific stage:** E3, the same-domain closed-form feature-only baseline. Its six-case bounded validation gate passed on 24 September. Jobs 37126--37139 completed T1 feature-only recapture, six solves and six dependent diagnostics. Exact-full-checkpoint gates 37147--37152 passed and were released. Jobs 37155--37172 completed three sequential mapped timing passes for every case. E1 and E2 below are completed-result/provenance sections and must not be rerun merely because they appear earlier in the document.

**Current budget:** cumulative approved cap **845.282909 GPU-hours**; reconciled usage is **785.066242**, with **60 GPU-hours actively reserved for E3** and **0.216667 unreserved**. This is separate from the faculty account balance. E3 is complete; E4--E5 are not launched. Consult `turing_budget.json` and Slurm before relying on this dated snapshot.

## 1. What we would repeat

“Table 1” means the main selected **DFlash five-map architecture and its selected training recipe**, not the earlier rank-56 fusion adapter, MLP, EAGLE adapter, identity-initialization retry, or MSE→AUF refinement. Main Table 3 is the **five-way placement/architecture ablation**, not the adjacent objective-comparison table. Use LaTeX labels `tab:main` and `tab:placement-main` rather than page-dependent table numbers.

### Selected training recipes

| Item | Phase 1: LoRA-adapted targets | Phase 2: cross-model transfer |
|---|---|---|
| Architecture | Five independent, bias-free, full square linear maps | Five independent, bias-free, full rectangular linear maps |
| Placement | One map on each target feature stream, before the original frozen fusion | Same placement |
| Initialization | Identity | Independent Xavier-uniform; **not** rectangular identity |
| Trainable parameters | Maps only; no added norm, bias, MLP or draft-body update | Maps only |
| Objective | AUF: cross-entropy through the first wrong proposal, including that proposal | Equal-weight normalized feature reconstruction and normalized fused-context reconstruction |
| Data amount | 4,096 saved response presentations per target/domain | 16,384 saved NuminaMath-derived trajectories per transfer pair |
| Coverage | Up to 32 response anchors per example; each supervises up to 15 proposal positions | 25% of eligible prompt **and** response positions, selected separately per segment and fixed across epochs |
| Epochs / optimizer updates | 1 / 512 | 3 / 6,144 |
| Peak learning rate | $10^{-4}$ | $10^{-3}$ |
| Global batch size | 8 | 8 |
| Optimizer | AdamW, weight decay 0, moments $(0.9,0.999)$, epsilon $10^{-8}$, gradient clipping 1 | Same |
| Schedule | 5% linear warmup, then cosine decay | Same |
| Selected checkpoint | Final checkpoint, no evaluation-based checkpoint selection | Same |
| Training generation cap | Selected recipe: 4,096 response tokens, natural EOS | 4,096 response tokens, natural EOS |
| Deployment | Fold each map into its frozen fusion block | Same; resulting projection width can differ from the original |

Select genuinely different subsets from the full eligible source-training pool. Overlap with the original and between new subsets is allowed and reported; selecting the identical question set is forbidden. Reuse compatible cached records for selected questions and prepare missing target-specific rollouts/features. Inventory and budget missing data before launch. Larger historical caches do not authorize changing the training cap. Before a repeat, record the exact parent pool, selected cache records, prompt IDs, checkpoint hash and resolved training manifest. “4,096 presentations” is not a universal claim that all historical LoRA studies used 4,096 unique questions.

The common architecture is

$$
\widehat c=N_0\!\left(\sum_{i=1}^{5}F_iW_i h_i\right).
$$

Here $h_i$ is a new-target hidden vector, $W_i$ is our trainable map, $F_i$ is the corresponding block of the existing fusion, and $N_0$ is its existing RMSNorm. Both $F_i$ and $N_0$ remain frozen. The target, draft transformer, embedding and vocabulary head also remain frozen. The inference projection is $[F_1W_1\;\cdots\;F_5W_5]$ **concatenated horizontally**; there is no separate linear mapper execution after folding.

| Table 1 target / transfer | Each map shape, output × input | Evaluation workloads | Fits per training seed |
|---|---|---|---:|
| Qwen3-4B + task LoRA | $2560\times2560$ | GSM8K, KiCad, NanoCoder; a separate fit per LoRA | 3 |
| Qwen3-8B + task LoRA | $4096\times4096$ | GSM8K and CodeAlpaca; a separate fit per LoRA | 2 |
| T1: Qwen3-4B drafter → Qwen3-8B target | $2560\times4096$ | MATH, GSM8K, Code, Chat; one shared fit | 1 |
| T2: Qwen3-8B drafter → Qwen3-4B target | $4096\times2560$ | Same four workloads; one shared fit | 1 |
| T4: Qwen3-4B drafter → Llama3.1-8B target | $2560\times4096$ | Same four workloads; one shared fit, with tokenizer bridge | 1 |
| **Main-table total** | | **17 workload rows** | **8** |

The 8B “GSM8K LoRA” label identifies the evaluation workload: that public target adapter was trained on OpenMathSFT. It is not a second copy of the 4B GSM8K adapter.

T3, Llama3.1-8B drafter → Llama3.2-3B target, is **supplementary**, with five $4096\times3072$ maps and no native-drafter control. It is outside the default counts below. Adding it would require two more repeated-seed fits, one more closed-form solve with four evaluation workloads, and its own AR-only comparisons. EAGLE experiments are also outside this request unless explicitly added.

### Evaluation contract to preserve

| Setting | Contract |
|---|---|
| Engine / hardware | Existing pinned Transformers DFlash implementation; BF16, SDPA, one L40S GPU per serial request stream |
| Cohort | The same saved 128 evaluation prompts per workload; do not resample or select easier prompts |
| Current decoding | Greedy, temperature 0, top-p 1, top-k 0; Qwen thinking disabled |
| Standard expansion evaluation cap | 2,048 maximum response tokens for every standard workload and method, including KiCad; EOS still stops generation. Separate long-context vLLM protocol: Section 8 |
| Native/unadapted reference | LoRA: released drafter with the **active LoRA target**. Cross-transfer: drafter trained for the new target |
| AR reference | Same active target, tokenizer, prompts, dtype, sampling settings and cap as its speculative comparison |
| Timing | Synchronized complete generation, including prefill, drafting, verification and live bridge; exclude loading, warmup and final CPU output conversion |
| Main TPS | Arithmetic mean of per-request tokens/s, not pooled throughput |
| Acceptance | Pooled emitted tokens per verification step, including correction/bonus contribution and excluding the first prefill token |

The older main table contains an 8,192-cap KiCad result. It is historical evidence, not the contract for this expansion. Reuse existing compatible **2,048-cap** KiCad measurements where available; never compare a new 2,048-cap mapper with an 8,192-cap control. Record the changed cap when updating the paper. Training-rollout caps and existing training caches remain unchanged.

## 2. What would strengthen the paper most

| Addition | Scientific value | Recommendation / limit |
|---|---|---|
| Temperature 1 | Tests whether gains survive sampled rather than greedy target generation | High priority. AUF was fitted with a greedy correctness mask, so generalization is an empirical question |
| Two more training seeds | Tests sensitivity of fitted maps and architecture rankings | High priority. Report variability, not a claim of “seed invariance” |
| Closed-form reconstruction | Tests whether iterative fitting earns its cost over a simple regression baseline | High priority. Clearly distinguish its objective from our nonlinear full MSE objective |
| Tokenizer-bridge attribution | Explains the substantial cross-family gap and which overhead could be optimized | Valuable, but requires CPU **and** GPU profiling; GPU kernels alone miss tokenization |
| Long-context vLLM evaluation | Test acceptance and speed as actual context length increases | **In scope.** DFlash reports contexts up to 32K; this is not evidence for a 32K output cap |

The current placement harmonic means, 1.376 for five maps and 1.355 for body LoRA, are close. Repeated fits can establish whether that ranking is stable; they may also show that these methods are effectively tied. Either outcome is more defensible than treating a single-seed ordering as universal.

These additions support robustness, cost and mechanism claims. They do not by themselves establish broad task quality improvements, universal loss superiority or a guaranteed acceptance outcome. Keep the current recipe-comparison qualification: LoRA AUF and cross-transfer MSE differ in data, supervision extent and optimization as well as objective.

## 3. Seeds mean training-subset selection, not a new test set

**Dataset preparation confirmed:** the upstream sources were checked again and all twelve saved seed-43/44 question selections were reproduced locally from their parent pools. Source-download hashes, unique cohort sizes, LoRA held-out exclusions, and cross-transfer source quotas passed the CPU checks. No additional dataset substitution or repeat of a completed experiment is needed. This request is preparation only: it does not authorize launching training, generation or evaluation jobs.

**Dataset decision for the current preparation request:** all five LoRA configurations and T1/T2/T4 have sufficiently large eligible training pools, so none of their subset repeats needs to be dropped. The source questions and both new selections are already saved locally and have been rechecked; this does **not** mean their missing target-generated responses or hidden features have been collected. No new GPU jobs are authorized by this dataset-preparation request.

The 4,096 cutoff applies to a 4,096-example LoRA fit. A cross-transfer fit uses 16,384 examples, so its pool must exceed **16,384**, not merely 4,096. Count unique eligible questions after held-out exclusion, not repeated answers or cache rows. If a future pool fails this rule, remove its subset-repeat fits and their dependent evaluations; retain independent experiments using existing checkpoints. Changing shuffle/initialization alone can change optimization, but that is not the training-data sensitivity experiment requested here.

**User clarification:** vary the seed used to select the fixed-size training subset from the eligible training pool. Keep the selected recipe, minibatch sizes and supervision policy unchanged. This supersedes the earlier proposal to vary only optimizer/initialization seeds or to pair different training seeds with different evaluation-sampling seeds.

The proposed subset seeds are 42/43/44, with the original selected cohort reused as the reference only after its exact selection procedure is reconciled. Save parent-pool IDs, selection algorithm, subset IDs and pairwise overlaps. Do not relabel an existing cohort as seed 42 of a newly invented sampling algorithm.

| Source of randomness | Policy for this expansion |
|---|---|
| Training-subset selection | Vary across the three cohorts; sample without replacement within each subset, retaining the same declared source mixture/filtering rules |
| Train/test boundary | Fixed; select only from the eligible training pool, excluding all evaluation questions |
| Initialization, minibatch shuffle and anchor RNG | Keep their existing seed settings fixed to isolate subset selection; same policies and update budget across runs |
| MSE selected positions | Preserve the deterministic per-record 25% rule; the same record has the same selected positions whenever reused |
| Evaluation prompt selection | **Keep the same 128 prompts per workload across every subset seed and method** |
| Evaluation token sampling | Hold the sampling-seed contract fixed across training subsets at temperature 1; temperature 0 is greedy |
| GPU timing | Retain matched runtime/hardware and report timing uncertainty separately |

The 16 Table 1 fits are `(3 Qwen3-4B LoRAs + 2 Qwen3-8B LoRAs + T1 + T2 + T4) × 2 new training subsets`. One transfer fit is shared across its four workloads and both evaluation temperatures. Table 3 uses exactly the same per-domain subset for every compared architecture at each seed, preserving the six shared fits with Table 1 and the total of **40 additional iterative fits**.

**Latest user policy (20 September):** retain a subset-repeat study when the eligible source-training pool exceeds its fitting cohort: **more than 4,096** for LoRA and **more than 16,384** for cross-transfer. Otherwise skip its repeated fits and their dependent evaluations. Pool size means unique questions after filtering, not duplicated presentations or cached tensor count. Different subsets may overlap the original and each other; save overlap counts and reject an unchanged cohort. This supersedes the earlier requirement that every selected question be absent from the original fit.

### Verified source pools and prepared question subsets — 20 September

**Latest dataset-only request:** keep the larger source pools and the saved seed-43/44 selections; no new jobs are launched by this request. The twelve saved selections were checked again for exact reproducibility, unique fitting counts, membership in their eligible parent pool, different question sets and unchanged source quotas. The receipt is `validation/dataset_request_verification.json` under the expansion directory. Existing GPU-validation records describe earlier work and are not an instruction to resume it.

All current studies qualify; none needs an unrelated replacement dataset. Pinned GSM8K and CodeAlpaca files and the previously audited KiCad source-training manifest are available locally. The original NuminaMath shard was downloaded again from its pinned upstream revision and its SHA-256 matches the original acquisition receipt. The historical NuminaMath cohort was reconstructed exactly before excluding its reserved dev/evaluation groups. CPU preparation uses the historical prompt/grouping code, source quotas and prompt-length limit. Source provenance and per-subset audits are in `experiments/paper_expansion_20260919/source_pool_inventory.json`.

Upstream search confirms the original sources remain available: [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [CodeAlpaca](https://huggingface.co/datasets/HuggingFaceH4/CodeAlpaca_20K), [KiCad](https://huggingface.co/datasets/AbijahKaj/kicad-netlist-sft-dataset) and [NuminaMath-CoT](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT). Counts below are our eligible unique-question counts after the historical filtering, not the publishers' raw row counts. In particular, the current KiCad card describes 100,179 examples with SKiDL/JSON outputs; that is a different output contract from our historical direct-netlist experiment. Use the already available 15,366-question historical eligible pool, which is large enough, rather than silently replacing the task with the current upstream format.

| Target/study | Eligible unique source questions | Examples per fit | New questions versus original: seed 43 / 44 | Decision |
|---|---:|---:|---:|---|
| 4B GSM8K LoRA | 7,473 | 4,096 | 1,882 / 1,853 | Keep both repeats |
| 8B math LoRA | 7,473 | 4,096 | 1,882 / 1,853 | Keep both repeats; generate with the 8B target |
| 4B KiCad LoRA | 15,366 | 4,096 | 3,050 / 2,999 | Keep both repeats |
| 4B NanoCoder LoRA | 18,016 | 4,096 | 3,156 / 3,171 | Keep both repeats |
| 8B coding LoRA | 18,016 | 4,096 | 3,156 / 3,171 | Keep both repeats; preserve 8B prompt and target |
| T1/T2/T4 cross-transfer | 153,019 | 16,384 | 14,659 / 14,651 | Keep both repeats for each transfer |

The 8B math mapper's historical training questions came from GSM8K; its target adapter's OpenMathSFT source does not change that contract. The 4B/8B pairs share source-question selections where appropriate, but never reuse hidden states or generated responses across different targets. Cross-transfer subsets preserve the exact historical per-source counts within each 16,384-example fit; all three transfers use those question manifests with target-specific generation and feature pairing.

**GSM8K is not blocked:** 7,473 is greater than 4,096. The two new subsets share 2,220 questions with each other, but they are different sets and each introduces over 1,850 questions absent from the original fit. We are testing training-subset sensitivity, not completely disjoint datasets. No GSM8K test questions are added to training.

The available source pool, the selected fitting cohort, and the feature cache are three different things. For example, GSM8K has 7,473 eligible questions; each fit selects 4,096 of them; the existing feature cache may cover only some of those selected questions. Selection comes first. Missing cache entries must be collected for those exact questions, rather than replacing them with old cached examples. “New versus original” in the table counts changed training questions, not the number of missing cache records or a claim that those questions have never been used in any other study.

Held-out exclusions: the complete released GSM8K and CodeAlpaca test splits are excluded from their corresponding LoRA pools; KiCad reuses its audited publisher training split and excludes the saved 305-question direct validation pool. Cross-transfer excludes the historical 256 dev + 4,096 evaluation groups, every saved workload cohort under the configured Qwen/Llama workload directories, and full GSM8K test using the historical numeric-template grouping. These are exact/text-template checks, not proof of semantic near-duplicate absence or absence from public target pretraining. All prepared subsets have zero overlap under their declared checks.

Raw prompt pools and seed-43/44 selections are in `experiments/paper_expansion_20260919/prompt_data/`. They are marked **source prompts only, not training-ready**. `prepare_subsets.py` binds preselected LoRA questions to compatible cache records; it now refuses to fill missing records by sampling whatever happens to be cached. Full target-specific cache binding and missing vLLM rollout/feature collection remain pending. Bounded validation is tracked separately below. The new prepared questions are not evidence that those compute stages have completed.

The original cohort remains the historical reference; it is not relabelled as seed 42 of the newly explicit selection algorithm. Initializer/shuffle/anchor settings, fitting sizes, loss, learning rate, epochs and evaluation prompts remain unchanged. E2 completed its **40 additional fits** and required timing inventory. The **218 planned evaluations across E2--E5** was an earlier combined forecast, not a completed-count claim. Existing E1 results were reused. E3 fitting is now active under its separate same-domain contract; E3 evaluation and E4--E5 remain unlaunched.

Dataset sources: [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [CodeAlpaca](https://huggingface.co/datasets/HuggingFaceH4/CodeAlpaca_20K), [KiCad](https://huggingface.co/datasets/AbijahKaj/kicad-netlist-sft-dataset), [NuminaMath](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT). Use the pinned revisions in the saved provenance, not moving `main` files.

These upstream sources were checked online again for this request. Their headline row counts are not the eligible counts above: KiCad preserves the existing direct-netlist/no-tool filtering, and cross-transfer preserves the historical NuminaMath shard, prompt-length filter, grouping and source proportions. We do not enlarge the pools by importing test questions, changing the task format or adding unrelated datasets. `validation/dataset_recheck.json` records a fresh CPU audit of all twelve saved question subsets: hashes, unique sizes, deterministic selection, pool membership, inter-subset overlaps and cross-transfer source quotas passed. The earlier held-out audit remains separately recorded in the source inventory and preparation receipt.

The selected-ID cache inventory below is complete for the canonical stores. Candidate provenance has now been reconciled for 21,472 selected records: reuse only the approved IDs/contracts; collect missing records later with vLLM after the required small validation and launch authorization. Never substitute an already-cached question for a selected new question. The additional collection cost still needs estimating before committing the expansion budget.

### Selected-question cache inventory

The canonical cache directories on node08/node09 have now been scanned by record ID and tensor metadata. The following counts combine seeds 43 and 44, deduplicating their shared questions. These are missing records in the scanned canonical feature stores, not a claim that no other archived rollout exists anywhere on Turing. All 21,472 existing hits passed the full read-only provenance/tensor audit and are approved for reuse in the saved reports. This approval does not cover missing records or authorize GPU execution.

| Target | Unique selected questions missing from its canonical feature store |
|---|---:|
| 4B GSM8K LoRA | 2,705 |
| 8B math LoRA | 2,705 |
| 4B KiCad LoRA | 5,215 |
| 4B NanoCoder LoRA | 5,618 |
| 8B coding LoRA | 5,618 |
| T1 | 27,709 |
| T2 | 27,709 |
| T4 | 27,709 |

`cache_inventory/` under the expansion directory preserves the exact IDs, candidate paths, selection hashes and scan errors (zero in these scans). `collect_missing.py` prepares collection for those IDs only, with bounded checks kept separate from full outputs. The seven available vLLM generation/capture paths passed bounded runtime and manual checks; T4 is deferred for missing target assets. In particular, new 8B LoRA rollout generation uses vLLM as requested, whereas its historical collector used Transformers DFlash; this difference is recorded, not silently described as identical generation. No full collection has been launched. The earlier fit/evaluation budget estimate excludes this newly quantified data preparation and must be revised before full launch.

### Agreed policy for evaluation and uncertainty

Use the same 128 evaluation prompts for the training-subset comparison. This gives paired workload comparisons and prevents differences in test difficulty from being mistaken for sensitivity to training data. Report all three subset results, their mean and sample standard deviation, plus paired-prompt uncertainty conditional on those subsets. Three subsets are not a guarantee of tight uncertainty, and repeated evaluation of the same questions does not create 384 independent test questions.

The original 128-prompt cohorts have been inspected repeatedly while selecting architectures and recipes. **Agreed confirmation policy:** after freezing the recipe and comparison protocol, select one fresh, untouched cohort from the remaining eligible test pool and use that same cohort for all compared subsets and matched controls. Its final size, method/temperature coverage and GPU cost must be specified before release; do not treat the earlier 218-cohort count as including this additional work. Predeclare its IDs/selection rule before measuring results; exclude all training records and all previously used evaluation/selection prompts. If too few eligible untouched questions remain, report that limitation rather than silently reusing exposed questions. Do not choose a different new test cohort for each seed, and do not use the confirmation set for further tuning. This addresses test-set reuse more directly than simply rotating test questions alongside training subsets.

ICLR's published author guidance emphasizes reproducibility and documented processing; it does not provide a universal guarantee that 128 prompts or three seeds are sufficient. This agreed policy is an experimental-design judgment. Sources: [ICLR 2026 Author Guide](https://iclr.cc/Conferences/2026/AuthorGuide), [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098). The 2027 author-guide URL was not accessible during this check; do not claim a verified 2027-specific sample-size rule.

Reference models are not retrained and do not change with the mapper's training-subset seed. Reuse compatible AR references; native references follow the shared historical-plus-two-pass average approved in Section 14. Separate evaluation-sampling-seed sweeps are no longer part of this request; they would require explicit extra scope.

### Train/evaluation separation: evidence checked on 19 September

| Main-table scope | Evidence | Finding |
|---|---|---|
| Qwen3-8B LoRA: math and CodeAlpaca | Direct comparison of the local 4,096 training / 128 evaluation manifests in `experiments/dflash_ready_20260913/setup/qwen8b_data` | Zero shared group IDs and zero normalized question/user-text matches for both domains |
| T2 and T4 | Direct comparison of the shared 16,384 training prompts in `experiments/dflash_phase2_remaining_20260915/prompts.json` against each pair's four configured 128-prompt confirmation cohorts | Zero shared IDs and zero normalized user-text matches in all eight comparisons |
| T1 | Saved `experiments/dflash_phase2_20260913/validation_audit/shared/cohort_audit.json` | 16,384 training records; overlap zero for math, GSM8K, code and chat |
| Qwen3-4B LoRAs | Existing split/provenance reports in `phase1_results.md` and the paper's recipe appendix | GSM8K train/test separation; KiCad excludes exact training-prompt overlap; NanoCoder source-test prompts exclude source-train prompt hashes. Selected AUF32 training manifests are absent locally, so this row relies on documented checks rather than a newly recomputed comparison |

The direct text check collapses whitespace, uses the stored question or user messages, and removes the known math instruction suffixes. It is an exact normalized-text check, not a semantic near-duplicate audit. Missing local manifests must be reconciled with the saved artifacts before expansion release, without launching new evaluations to do so.

These findings concern held-out **mapper evaluation questions**, not whether public target/drafter pretraining or publisher LoRA training included related material. Nor do they certify that every historical diagnostic used only held-out data: training-loss and some mechanistic probes intentionally inspect training records. Repeated architecture/recipe selection on the same evaluation cohort also means it is not an untouched confirmatory test set. Do not claim “no training exposure anywhere in the repository.”

## 4. E1 — sampled decoding at temperature 1

**Superseded completion assumption:** the latest user clarification confirms that the pre-expansion main evaluations were greedy only. Follow the corrected coverage table at the top: original checkpoints require their first temperature-1 evaluations, without retraining or greedy reruns. No sampled historical result may be fabricated or replaced by a greedy value.

**Question:** does the selected adapter retain its advantage when the target samples?

The local DFlash paper explicitly reports temperatures 0 and 1 and a 2,048-token Qwen3 output budget. Its EAGLE top-k=10 is a tree-building setting, not evidence for target sampling top-k=10. The proposed second setting is **temperature 1**, provisionally top-p 1 / top-k 0. Confirm the paper-era upstream benchmark's filtering settings and pin the corresponding implementation before declaring a paper-matched comparison. Do not import unrelated newer-model sampling presets from the current README.

Use the same fitted checkpoints and saved prompts. Do not retrain AUF for a new temperature: that would answer a different question. Measure mapped, native/unadapted and AR on each workload, with output lengths and stop reasons alongside timing.

### Implementation gates discovered in this repository

- The current standalone benchmark hardcodes temperature 0 and `torch.manual_seed(0)`. Its result/resume keys do not fully distinguish all proposed sampling settings. Add explicit sampling arguments and a complete immutable contract key in a new expansion harness; old result files must never be resumed as a new-temperature run.
- The pinned same-tokenizer DFlash generator contains probability-based sampling and rejection logic. Verify its temperature/filter treatment, proposal distribution, residual distribution and bonus-token behavior; do not replace it with an approximate accept-if-argmax-matches implementation.
- **The older inspected T4 runtime is greedy-only.** Its runtime explicitly asserts `temperature == 0`. Retokenizing source draft tokens does not automatically provide their probability under a target-token proposal distribution. Ordinary same-vocabulary rejection sampling cannot simply consume source-vocabulary probabilities.

T4 temperature 1 therefore has a separate algorithmic gate. Investigate an upstream exact cross-tokenizer sampler first. If unavailable in the pinned stack, document and validate any custom solution mathematically and on small distributions before using it. One possible design to investigate is verification of deterministic converted proposals against target draws; that requires a precise correctness argument and may sacrifice acceptance. It is not a promise of a drop-in implementation. Do not silently substitute greedy results or label an unvalidated stochastic bridge “official.” The other 13 main-table rows can proceed while this issue is unresolved.

Preflight must cover known target distributions, accepted and rejected prefixes, first-position rejection, all-accepted blocks, residual probabilities, EOS, short final blocks, prompt boundaries and mask handling. Add Unicode and source/target token-boundary cases for T4. For stochastic decoding, identical trajectories under equal seeds are not the correctness criterion; use target-distribution checks and small enumerable reference cases, alongside an audit of every preflight disagreement. Retain raw outputs and resolved sampling contracts.

**Deliverable:** temperature-0/temperature-1 table with TPS, pooled TPS, speedup versus AR and reference, acceptance, output lengths, capped fraction and seed variability. Separate same-tokenizer results from T4 until both sampling contracts are validated.

## 5. E2 — repeated fits for Tables 1 and 3

Train on two additional selected training subsets, from the original initialization rules rather than fitted maps. Preserve the fixed recipe and final-checkpoint selection. Reuse cached features for overlapping records; generate/capture only genuinely missing selected records after validating their contract.

Table 3 repeats these five objects on each of GSM8K, KiCad and NanoCoder for Qwen3-4B:

| Trained object | Definition | Recipe |
|---|---|---|
| Five per-stream maps | Five full square matrices before frozen fusion | Selected AUF32 recipe |
| Fused projection update | Train an update to the original fusion projection | Same data, AUF32, LR and update budget |
| Drafter-transformer LoRA | Rank 128, alpha 256, original selected attention/MLP modules | Same data, AUF32, LR and update budget |
| Joint map | Full map over concatenated streams before frozen fusion | Same data, AUF32, LR and update budget |
| Rank-128 whole maps | $W_i=B_iA_i$ with no identity bypass | Same data, AUF32, LR and update budget |

Use original architecture-specific initialization and export behavior. Do not accidentally turn the rank-limited whole maps into identity-plus-LoRA updates. Table 3 remains greedy, now with the same universal 2,048 evaluation cap; two temperatures are required for Table 1, not automatically for every placement ablation.

| Fit accounting | Additional fits |
|---|---:|
| Table 1: 8 selected fits × 2 new seeds | 16 |
| Table 3: 5 architectures × 3 domains × 2 new seeds | 30 |
| Shared five-map Qwen3-4B fits counted in both | −6 |
| **Unique new iterative fits** | **40** |

The trainers must consume explicit selected-ID manifests rather than always taking the first N records. Record subset-selection seeds separately from initialization/shuffling/anchor seeds, which stay fixed. Preserve the historical 25% token-selection rule. Validate the original-ID manifest against the existing cohort before preparing new subsets.

**Deliverable:** each original table with all three seeds, fitting time and variability. Report domain-level reversals or ties rather than hiding them in a pooled mean. Existing mechanistic probes are not automatically repeated by this request.

## 5A. Completed post-E2 T1 matched-domain robustness extension

This extension is separate from E2's 40-fit accounting. It asks whether the
canonical T1 mapper improves when the 16,384 fitting prompts come from the same
family as the Code or Chat evaluation workload instead of NuminaMath.

| Property | Fixed contract |
|---|---|
| Transfer | T1: Qwen3-4B DFlash drafter to Qwen3-8B target |
| Architecture | Five independent bias-free rectangular maps; target, drafter, fusion, RMSNorm, embedding, and head frozen |
| Fit | 16,384 prompts, 25% prompt+response normalized stream/context MSE, three epochs, 6,144 updates, global batch 8, two GPUs, AdamW LR $10^{-3}$, 5% warmup/cosine |
| Training rollouts | Greedy BF16 vLLM target rollouts, maximum 4,096 response tokens |
| Evaluation | Fixed disjoint 128 prompts, Transformers BF16 SDPA, greedy, maximum 2,048 response tokens |
| Repetitions | Three fitting-subset seeds per domain; fixed initialization/shuffle/rollout/position seed 42; three mapped timing passes per checkpoint |
| Added work | Six fits and 18 mapped timing passes; compatible AR/native controls reused |

CodeAlpaca uses a pool of 18,019 eligible prompts and Chat uses 19,350. The
three 16,384-example subsets therefore overlap substantially. Train/evaluation
source IDs, normalized prompt hashes, and tokenized prefixes are disjoint.

| Domain | Request TPS mean ± checkpoint SD | × native | Pooled TPS mean ± checkpoint SD | × native | Acceptance mean ± checkpoint SD |
|---|---:|---:|---:|---:|---:|
| CodeAlpaca | 150.639 ± 0.194 | 0.9338 | 134.100 ± 0.208 | 0.9443 | 4.9003 ± 0.0057 |
| Chat | 89.072 ± 0.533 | 0.9932 | 87.141 ± 0.396 | 0.9925 | 3.2330 ± 0.0027 |

All 2,304 full-evaluation trajectories agree across fitting-subset seeds and
timing passes. Same-domain fitting nearly closes the Chat gap but does not
close the CodeAlpaca gap. The small spread is conditional on heavily
overlapping source pools and fixed optimizer/initialization seeds.

Complete evidence: [readable report](matched_domain_robustness.md),
[scientific log](experiment_logs/2026-09-23_dflash_matched_domain_robustness.md),
and [machine-readable summary](experiments/dflash_matched_domain_20260922/results/robustness_summary.json).
This study is **T1 only**. Canceled T2/T4 no-cache attempts are not scientific
results and are not part of this tracker.

## 6. E3 — same-domain closed-form feature reconstruction

**Scope correction, 24 September 2026:** this baseline is **same-domain only**.
The earlier proposal to solve on NuminaMath features and test across Math, GSM8K,
CodeAlpaca and Chat is retired. No cross-domain closed-form number will be used.
The baseline is fitted and evaluated separately on the released CodeAlpaca and
Chat cohorts for T1, T2 and T4.

**Question:** on a matched deployment domain, how much of the selected iterative
five-map MSE result can be recovered by directly solving its linear feature
reconstruction term?

The selected iterative objective is

$$
D(u,v)=\frac{\|u-v\|_2^2}{\|v\|_2^2+10^{-6}},
$$

$$
\mathcal L=\frac1B\sum_b\frac1{|S_b|}\sum_{t\in S_b}
\left[\frac15\sum_{i=1}^5D(W_i x_{bti},y_{bti})+D(\widehat c_{bt},c_{bt})\right].
$$

Here $x$ is one target-model feature stream and $y$ is the corresponding
source-drafter-target feature stream. The second term passes the five mapped
streams through the frozen fusion matrix and RMSNorm, so it is nonlinear and
couples the maps. Ordinary least squares cannot solve that complete objective.
The baseline therefore solves the **feature term only** and is named exactly
that in every table.

For stream $i$, let

$$
a_{bti}=\frac{1}{|S_b|(\|y_{bti}\|_2^2+10^{-6})},
\qquad
A_i=\sum_{b,t}a_{bti}x_{bti}x_{bti}^{\mathsf T},
\qquad
C_i=\sum_{b,t}a_{bti}y_{bti}x_{bti}^{\mathsf T}.
$$

The omitted global factors $1/B$ and $1/5$ do not affect the minimizer. The
minimum-norm weighted least-squares solution is

$$
W_i=C_iA_i^\dagger.
$$

The pseudoinverse is obtained from a symmetric FP64 eigendecomposition of
$A_i$, with TF32 disabled and a fixed relative rank tolerance of $10^{-10}$.
Record the rank, retained-spectrum condition number, normal-equation residual and
the exact training feature loss. Validate sufficient-statistic loss against a
direct computation and validate the solver against independent small full-rank
and rank-deficient weighted least-squares references.

### Frozen cases and matrix shapes

| Pair | Domain-specific fits | $x$ width | $y$ width | Each $W_i$ | Each $A_i$ | Each $C_i$ | Folded fusion |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1: Qwen3-8B target → Qwen3-4B drafter | CodeAlpaca, Chat | 4,096 | 2,560 | $2560\times4096$ | $4096\times4096$ | $2560\times4096$ | $2560\times20480$ |
| T2: Qwen3-4B target → Qwen3-8B drafter | CodeAlpaca, Chat | 2,560 | 4,096 | $4096\times2560$ | $2560\times2560$ | $4096\times2560$ | $4096\times12800$ |
| T4: Llama-3.1-8B target → Qwen3-4B drafter | CodeAlpaca, Chat | 4,096 | 2,560 | $2560\times4096$ | $4096\times4096$ | $2560\times4096$ | $2560\times20480$ |

All six cases use the exact released 16,384-example same-domain cohort and the
canonical deterministic 25% of eligible prompt-plus-response positions. Each
pair/domain receives its own solution. There is no optimizer, initialization,
learning rate, epoch count or training seed. T4 retains the released shared-text
prefix alignment and its audited one-record replacement.

For deployment, partition the frozen DFlash fusion matrix as the horizontal
block matrix $F=[F_1\;\cdots\;F_5]$ and export

$$
F_{\mathrm{folded}}=[F_1W_1\;\cdots\;F_5W_5].
$$

This preserves the original draft body and RMSNorm and introduces no extra
runtime kernel. Verify the explicit mapped-then-fused computation against the
folded FP64 matrix before BF16 export.

### Evaluation and reuse

Evaluate only the six closed-form mapped checkpoints: T1/T2/T4 × CodeAlpaca/Chat.
Use the existing fixed 128-prompt heldout for each domain, Transformers BF16
SDPA, greedy decoding, and a 2,048-token maximum. Run three timing passes per
closed-form checkpoint. Reuse the already completed exactly compatible
iterative-map, native-drafter and AR controls; do not rerun them. Report feature
loss, fused-context loss as an evaluation diagnostic, TPS, TPS versus AR and
native, acceptance length, latency, actual output lengths, cap/EOS rate, solve
wall time, GPU-hours, cache-read time, statistic-formation time and eigensolve
time.

**Scientific size:** six deterministic direct solves, six mapped cohorts and 18
timing passes. This replaces the previous three-solve/twelve-cross-domain-row
plan.

### Data dependency and validation gate

The completed T1 same-domain feature tensors were deleted after the iterative
study, while its raw rollouts, frozen cohort and manifests were retained. A full
T1 solve must recapture target/source features from those saved rollouts only;
it must not regenerate responses. T2/T4 use their own retained target-specific
same-domain feature tensors. Bounded checks use the retained released preflight
features for every pair/domain.

The implementation is
[experiments/dflash_matched_domain_closed_form_20260924](experiments/dflash_matched_domain_closed_form_20260924/README.md).
Before any full solve: pass independent CPU weighted-LS tests; run all six real
same-domain bounded solves; verify provenance, dimensions, finite statistics,
rank handling, objective reconstruction and folding; then run and manually
audit one bounded mapped evaluation for all six cases. Every automated
mismatch remains blocking. Bounded outputs are validation evidence, not paper
results.

**Interpretation:** matching the iterative result would show that the nonlinear
context term and optimizer are unnecessary on a matched domain. A gap would
measure the value of the omitted context term and/or iterative optimization;
without a feature-only iterative control those two causes cannot be separated.

## 7. E4 — attribute T4 tokenizer-bridge overhead

**Question:** how much of measured T4 runtime is actually spent converting proposals and committed prefixes between vocabularies?

Use the same three T4 fitted checkpoints and four existing workloads. Start with greedy decoding, so this study does not depend on the unresolved stochastic bridge. There are twelve full 128-prompt profiling cohorts. Existing overhead-inclusive TPS remains the deployment result.

The current bridge moves target IDs to CPU, decodes the accumulated target prefix, re-encodes it for the source anchor, converts source proposals, and constructs target-vocabulary proposals. Reprocessing a growing prefix every block may become especially expensive at long lengths. Measure this rather than assuming the bridge is a single small GPU kernel.

| Component | Measurement |
|---|---|
| Target prefill, target verification and drafter execution | CUDA activity and synchronized end-to-end timing |
| Target-prefix decode and source-prefix encode | CPU ranges with token counts and prefix lengths |
| Proposal decode, target encode and boundary alignment | Separate CPU ranges and proposal counts |
| Device→host / host→device transfers | CPU/CUDA timeline, bytes and blocking waits |
| Cache reconciliation / other bridge bookkeeping | Explicit ranges separate from tokenizer calls |

Use PyTorch profiler and/or Nsight Systems with CPU and CUDA ranges. First confirm tool availability. GPU-only events do not measure CPU tokenization. A blocking `.tolist()` can wait for earlier GPU work; do not charge the entire wait to tokenizer computation and then count that GPU work again.

Keep profiler runs separate from headline throughput runs because tracing perturbs timings. Use twelve full-cohort lightweight measurements plus detailed traces on a small predeclared subset, for example eight prompts per workload/seed covering prompt lengths. Reuse seed-check evaluations for uninstrumented TPS where compatible. Measure instrumented-versus-uninstrumented overhead on the subset.

Report absolute bridge milliseconds/request, milliseconds/output token, p50/p95, number of bridge calls, fraction of critical-path wall time, prefix/output lengths, source/target token-count ratio, TPS and acceptance. For T4, retain source proposals, accepted target tokens and verification counts separately; a source-vocabulary proposal count is not a target-token acceptance length.

If exclusive, nonoverlapping bridge overhead is fraction $f$ of total latency, ideal removal with everything else unchanged gives an Amdahl upper bound

$$
S_{\text{remove bridge}}\leq\frac1{1-f}.
$$

Label this a counterfactual bound, not a measured bridge-free speedup. The native-versus-transferred drafter gap also depends on acceptance and draft-body costs; we cannot attribute that entire gap to tokenization. Cached-prefix microbenchmarks may diagnose implementation costs, but cannot replace the live deployment measurement.

## 8. E5 — Table 1 in vLLM at 8k and 16k output caps, one seed

**User-selected scope:** rerun the main Table 1 configurations with **vLLM** at maximum output-token caps of **8,192 and 16,384**, using **one existing canonical training seed/checkpoint per target**. Do not repeat this study across three fitted seeds. Standard evaluations remain at 2,048 output tokens.

| Setting | E5 contract |
|---|---|
| Models and methods | All 17 main Table 1 workload rows: five LoRA targets plus T1/T2/T4, using mapped, native/unadapted and AR methods |
| Checkpoints | Existing selected canonical fits; original seed-42 artifacts where confirmed by their manifests; no additional fitting |
| Prompts | Exactly the existing 128 evaluation prompts per workload, unchanged |
| Engine | vLLM for all methods and both caps |
| Output limits | `max_tokens=8192` and `max_tokens=16384`; maxima, not forced output lengths |
| Stopping | Normal EOS and existing prompt-specific stopping contract |
| Decoding | Greedy, temperature 0, top-p 1, top-k 0, thinking disabled; one fixed evaluation seed |
| Concurrency | One active request per engine, matching Table 1's single-request question; independent prompt shards may run in parallel |
| Precision / hardware | Existing BF16 evaluation contract, same GPU class and parallelism for matched comparisons |
| References | AR and native/unadapted under the same vLLM workload, output cap and runtime settings; reuse only fully compatible existing measurements |
| Acceptance | vLLM counter convention: $1+\text{accepted draft tokens}/\text{verification steps}$. Final-block/EOS clipping can make this differ from emitted tokens per step; retain both raw counters and output lengths |

The two-temperature, three-seed standard study is separate. E5 uses the original greedy Table 1 setting rather than automatically multiplying its cost by the additional temperature. Transformers reference timings cannot be used as denominators for these vLLM speedups.

**Size:** 17 workloads × 2 caps × 3 methods = **102 evaluation cohorts**, or 13,056 prompt executions before compatible reuse. Of those, 34 cohorts are mapped, 34 native/unadapted and 34 AR. There are **zero additional training fits**. T3 and EAGLE are outside the existing main Table 1 and are not added silently.

This supersedes the proposed long-input dataset study and the earlier 32k-output / three-seed plan. No new prompts, LongBench substitution, input padding, long-context fine-tuning or new rollout collection are required. The local DFlash paper's Section 5.4/Table 4 discusses context lengths up to 32K and does not specify its output cap; this E5 output-cap protocol is our own explicit experiment.

Before scaling, validate the established vLLM implementations for each materially different target/drafter configuration, including T4's live tokenizer bridge. Set total context capacity to accommodate the actual input plus the output allowance and speculative lookahead. Check both target and drafter limits and KV-cache memory. Do not silently change RoPE, truncate inputs, disable EOS, introduce offloading, or change tensor parallelism to fit a larger cap. Exclude loading, compilation and warmup from timed results using the validated serving protocol.

Measure TPS, speedups versus AR and native/unadapted, average acceptance, end-to-end request latency, actual output lengths, cap-hit/EOS rates and peak memory. Record prefill and decode timing separately where available. Responses that stop before 2,048 remain short; retain them and report the actual lengths. In the paper this is an output-budget / long-generation study, not evidence that every prompt or response reached 8k or 16k.

Estimate cost from a small representative preflight at both caps, including early-EOS and cap-reaching cases. Longer allowances can change memory allocation and some trajectories; do not estimate cost from cap ratios alone. Preserve raw outputs and audit preflight discrepancies before launching the full cohorts. **Bounded E5 validation is underway; no full 128-prompt E5 cohorts have been launched.**

## 9. Work size and budget

One evaluation cohort below means one method/checkpoint × workload × decoding setting on all 128 prompts. Shards do not create additional scientific evaluations. Counts assume existing seed-42 greedy results and their controls are available at **2,048**. Audit KiCad in particular: any missing original-seed 2,048-cap architecture or control cell must be added explicitly; an older 8,192-cap measurement cannot fill it.

| Work | Additional fits | Additional evaluation cohorts |
|---|---:|---:|
| Table 1, two new training subsets at temperature 0 | Included in 40 total | 34 mapped |
| Table 1, temperature 1, original canonical seed | 0 | **17 first-time mapped cohorts; tracked by the E2 addendum above** |
| Table 1, two new training subsets at temperature 1, fixed evaluation sampling | No additional fits beyond the repeats | 34 mapped; reuse compatible fixed-sampling AR/native references |
| Table 3, two new seeds, excluding maps already in Table 1 | Included in 40 total | 24 mapped |
| **Repeated fits / temperature package** | **40 unique iterative fits** | **92**, assuming compatible existing references |
| Same-domain weighted feature-only baseline, T1/T2/T4 × CodeAlpaca/Chat | 6 direct solves | 6 mapped cohorts / 18 timing passes, greedy |
| T4 bridge attribution | 0 | 12 instrumented cohorts plus small detailed traces; reuse compatible uninstrumented runs |
| E5: Table 1 vLLM, 8k/16k output caps, one seed | 0 | 102 before compatible reuse: 34 mapped + 34 AR + 34 reference |
| Fresh shared confirmation cohort after recipe freeze | 0; reuse fitted checkpoints | Additional count pending declared size and method/temperature coverage |

The earlier forecast of 40 iterative fits, three cross-domain closed-form solves
and 218 evaluation cohorts is historical: E2 is complete and E3 has been
respecified and launched for fitting. The current E3 inventory is six same-domain deterministic solves
and six mapped cohorts with 18 timing passes; compatible iterative, native and
AR controls are reused. E2c, E4 and E5 retain their separately declared scope.

The remaining package includes T4 temperature-1 cells whose implementation must be reconciled against the completed original-seed run before assessing readiness. They are a workload forecast, not a statement that those jobs are ready. Counts do not include optional OLS/ridge variants, optional T3, new EAGLE experiments, repeating Table 3 at temperature 1, or extra timing repetitions.

At that approval, the cap was raised to **745.282909 GPU-hours**, leaving 120 GPU-hours at that time. This is a historical budget snapshot. The reconciled current ledger appears at the top of this document; E2 subsequently completed under its active concurrency policy.

Standardizing KiCad to 2,048 reduces standard-evaluation cost. The earlier 18.84 GPU-hour illustration used **8,192-cap** KiCad timings and is not an estimate for the new contract. The separate one-seed vLLM study at 8k/16k output caps needs its own cost estimate for its 102 cohorts. Use matched 2,048-cap artifacts, a temperature-1 preflight and a long-context vLLM pilot before promising the full plan fits the remaining budget.

Estimate each stage from its preflight's measured token lengths, seconds/request, loading cost and fit speed. Report GPU-hours separately from wall time. With eight allocated GPUs, an ideal wall-time floor is total GPU-hours divided by eight; loading, dependencies, long-tail requests and scheduler availability increase it. Training uses the same two-GPU/global-batch-eight contract where required; independent fits can fill four such slots. Evaluation can use up to eight independent one-GPU workers across cohorts/prompts without changing single-request parallelism.

For changed training subsets, reuse all matching cached records and collect only missing selected IDs; do not regenerate existing records merely to change a seed. Do not rerun compatible greedy AR/native controls. Do not launch expensive AR jobs before their stage estimate and remaining budget are reconciled. Standard evaluations must enforce the 2,048 response-token maximum; release a separate explicit contract for long-context vLLM. A larger budget, if needed, must be explicitly approved before exceeding the existing cap.

### Historical-timing estimate — 19 September 2026

These are **planning ranges, not measured runtimes for the expansion or guarantees**. They assume L40S hardware, compatible reference reuse, efficient eight-GPU scheduling, fixed existing recipes, and training features already available for the selected IDs. Scheduler queue time, implementation/debugging time and newly required rollout/feature collection are excluded. Regression/profiling have no complete matching historical run; their allowances are less certain.

| Remaining work | Estimated GPU-hours | Basis / uncertainty |
|---|---:|---|
| 40 repeated-subset iterative fits | 10–12 | Historical fitting-loop sum approximately 8.46 GPU-hours, plus loading/export allowance; new subsets may have different token lengths |
| 92 standard mapped evaluation cohorts | 12–18 | Historical single-request evaluation costs, with allowance for sampling, loading and missing KiCad cap-specific timing estimates |
| Six same-domain weighted solves + six three-pass mapped evaluations | 5–10 | Provisional statistic-formation/solver allowance plus comparable mapped evaluation; T1 feature recapture is additional and must be priced after bounded timing |
| Twelve bridge-profiling cohorts and small detailed traces | 3–5 | Existing T4 mapped cohorts sum to 0.736 GPU-hours per four-workload pass; three passes are 2.21 before instrumentation/setup |
| Table 1 vLLM, 8k/16k caps, one seed: 102 cohorts | 25–45 | Low-confidence extrapolation from prior request timings; backend changes and continuation lengths must be measured in the pilot |
| **Base expansion subtotal** | **53–87** | Excludes fresh confirmation and new data preparation |
| Illustrative fresh confirmation: 128 new prompts/workload, greedy only, three mapped fits + AR/native | **15–25 additional** | Assumes 17 workloads × five methods/checkpoints = 85 cohorts; this is a cost scenario, not a finalized confirmation scope |
| **Subtotal with that confirmation scenario** | **68–112** | Approximately **70–115 GPU-hours** for planning; new data preparation still excluded |

On eight continuously available GPUs, plan approximately **8–14 hours for the base expansion**, or **10–18 hours including the illustrative confirmation scenario**, after scripts and data are ready. Ideal arithmetic floors are lower; setup, uneven jobs and stage dependencies prevent perfect utilization. These are compute wall times, not a promise of elapsed delivery time including cluster queues or implementation work.

Concrete anchors from saved artifacts:

- Fifteen Qwen3-4B placement fits sum to 1.810 fitting GPU-hours per seed; two repeats are 3.620. The two Qwen3-8B canonical fits add about 0.539 for two repeats. T1/T2/T4 repeats contribute approximately 4.30 using their reported two-GPU fit times: total about 8.46 before setup.
- The canonical KiCad mapper at cap 2,048 used 0.2325 summed request GPU-hours; **111/128 responses reached that cap**. Larger-cap cost therefore cannot be assumed unchanged. Source: `experiments/dflash_transformers_20260912/measurements/kicad_bfloat16_full_auf_cap2048_part*.json`.
- T2's four mapped standalone workloads sum to 0.6351 request GPU-hours; T4's sum to 0.7362. T4 MATH had 23/128 responses at the 2,048 cap; T2 Code had 13/128. Source: `experiments/dflash_phase2_remaining_20260915/artifacts/{T2,T4}/standalone/mapped_*.json`.
- A prior KiCad 4,096-example preparation used 1.9925 allocated GPU-hours for generation and 0.6333 for capture, about 2.626 combined. This is an example of preparation cost, not a universal rate for other models or longer/new subsets. Source: `experiment_logs/2026-09-08_dflash_kicad_mapping.md`.

**Budget implication:** the newly authorized 120 GPU-hours covers the 53–87 GPU-hour base estimate and the 68–112 GPU-hour illustrative confirmation scenario before new data preparation. It is not a guarantee that all additional uncached rollout/feature collection fits. Audit selected-ID cache coverage, price each stage, and stay within the approved cap.

## 10. Execution order and completion tracker

| ID | Work | Current status | Completion evidence |
|---|---|---|---|
| E0 | Freeze selected artifacts, prompt contracts, seed semantics and upstream revisions | **Complete for E2** | Hash manifests, source revisions, matching-control inventory and budget reconciliation retained in the expansion validation directory |
| E1a | Sampling preflight on same-tokenizer DFlash | **Complete for E2** | Canonical sampler checks, distribution/boundary tests and audited outputs |
| E1b | Temperature 1 on the original selected checkpoints | **Complete as part of E2** | Original checkpoints evaluated without retraining; final measurements in `expansion_results.md` |
| E1c | T4 non-greedy bridge provenance | **Complete for the reported E2 sampled cohorts, with the custom-bridge qualification retained** | Exact point-mass proposal rejection sampling and audited integration artifacts |
| E2 | Two additional training-subset seeds, Tables 1 and 3; both Table 1 temperatures | **Complete: 40/40 fits, all LoRA headline/placement measurements, 96/96 cross-transfer checkpoint/reference groups and 24/24 final comparisons** | Fixed-size selected-ID manifests, 40 unique fits, fixed evaluation prompts and sampling contract |
| E2m | Post-E2 T1 same-domain CodeAlpaca/Chat robustness | **Complete: six fits, 18 mapped timing passes, 2,304 agreeing trajectory records** | Three fitting-subset seeds/domain; fixed disjoint 128-prompt cohorts; [complete report](matched_domain_robustness.md) |
| E2n | Post-E2 T2/T4 same-domain CodeAlpaca/Chat controls | **Complete: four fits, 12 mapped timing passes and six required one-pass controls** | One fixed 16,384-example fit per pair/domain; fixed disjoint 128-prompt cohorts; [experiment log](experiment_logs/2026-09-24_dflash_matched_domain_t2_t4.md) |
| E2c | Fresh shared confirmation cohort after recipe freeze | **Policy agreed; scope/cost pending, not launched** | Freeze size, method/temperature coverage, eligible IDs and budget before release; never use for tuning |
| E3 | Same-domain weighted feature-only least squares, T1/T2/T4 × CodeAlpaca/Chat | **Complete: six solves, six diagnostics and 18 mapped timing passes** | Six audited solves, six mapped cohorts/18 passes, objective and solver diagnostics; compatible controls reused |
| E4 | T4 live bridge profiling across three fits | **Tokenizer instrumentation prepared; complete attribution audit pending; paused** | CPU/GPU attribution, instrumented overhead audit and twelve cohort summaries |
| E5 | Table 1 vLLM at 8k/16k output caps, one canonical seed | **78 Qwen cells pass bounded runtime/counter checks; 24 T4 cells dependency-deferred. Output-quality review separate; full runs paused** | Same 128 prompts, matched vLLM controls, capacity checks, up to 102 cohorts and pilot-based estimate |
| Paper | Integrate completed expansions | **E2/E3 result reports complete; E3 still needs integration into the submission; E4--E5 remain pending** | Linked appendix tables, full recipes, uncertainty and appropriately bounded claims |

Remaining recommended order: integrate E3 → E4 → E5, with E2c only after its final comparison protocol and unseen cohort are frozen. E0--E2, E2m and E2n are historical/completed stages. Completed original greedy and temperature-1 evaluations must not be repeated. No additional stage starts automatically under this planning document.

Each stage has a small preflight before scaling, following the repository validation gate. Cover materially different models, input formats, output types and failures; manually inspect representative cases and every automated disagreement. Use known-correct references, preserve ambiguous cases, and stop scaling on unexplained discrepancies. Save validation records inside the experiment's machine-readable artifacts, without separate preflight experiment-log documents.

### Bounded preflight evidence — 20 September

| Check | Coverage | Outcome |
|---|---|---|
| AUF fits | 34 individual fit specifications: both selected subsets, all five 4B placements in all three domains, both 8B domain fits | Two updates each, 16 real cached selected questions; finite losses/gradients, frozen drafter parameters unchanged |
| Cross-transfer MSE fits | T1/T2/T4 × both selected subsets: six fits | Two updates each, 16 real paired records, original LR schedule and 25% selection |
| Retired original-cache closed-form check | T1/T2/T4: three bounded cross-domain checks | Historical implementation evidence only; it is not evidence for the revised same-domain E3 and produces no paper result |
| Revised same-domain closed-form E3 | T1/T2/T4 × CodeAlpaca/Chat: six full-width solves, six feature/context diagnostics and six mapped decode checks | CPU references and all 18 machine audits passed; all 48 outputs manually reviewed; zero unresolved discrepancies |
| Export audit | All 40 fits and three solvers | Exported BF16 matrices exactly match independent reconstruction from saved parameters; frozen exported tensors match the source |
| CPU numerical checks | Eleven tests | AUF first-failure inclusion/padding/tail gradients, solver reference/rank deficiency, pinned stochastic sampler distributions/boundaries, cohort filtering/binding, counter/timing/bridge-attribution definitions and full-launch guard pass |
| vLLM serving checks | 78 available Qwen cells, four prompts per cell; both output caps and AR/native/mapped | Runtime, capacity, termination and counters pass; earlier JIT intervals excluded. T4's 24 cells depend on missing target assets. These checks do not establish semantic equivalence |
| Missing-data collection | Seven available target/domain paths: four generated boundary cases and three captured records per path | Structural checks pass; T1/T2 positions reproduce the historical 25% rule. The three 4B paths also passed canonical vLLM recapture in jobs 35659/35663 after a backend mismatch was found. Prior bounded SDPA features remain quarantined; identical raw token sequences were reused. T1/T2 were also recaptured with the original compact-JSON token hash before deterministic 25% sampling (35664/35665); earlier sampling artifacts remain excluded. T4 target dependency deferred |
| Original-cohort binding | T1/T2/T4, 16,384 IDs each | Historical cross-domain binding only; superseded for E3 by the released same-domain CodeAlpaca/Chat cohorts |

The two-step checks preserve the full-run LR schedule; they are not shortened scientific fits and their losses/timings are not paper results. KiCad ran on node09; other LoRA fits and T1/T2 ran on node08; T4 ran on node09. Allocations were serialized at two GPUs, followed by one export-audit GPU on each node (two total). Early staging/import failures were retained, repaired and retried; all final fit/export checks pass. Evidence is in `experiments/paper_expansion_20260919/validation/preflight_status.json` and the per-job records. None of these records authorizes a full launch or certifies the missing full feature caches. Evaluations needing new fitted checkpoints remain dependency-deferred; independent bridge/sampling/long-output gates still need completion.

## 11. Implementation and reporting requirements

Implementation is in [experiments/paper_expansion_20260919](experiments/paper_expansion_20260919/README.md). E2 is complete; the revised E3 implementation is in `experiments/dflash_matched_domain_closed_form_20260924`, with fitting and checkpoint-gated mapped evaluation active; E4--E5 remain unlaunched. The directory includes subset selection, AUF/MSE training entry points, Transformers evaluation, weighted regression, bridge instrumentation, a vLLM long-output runner, aggregation, and generated Slurm scripts. All 40 E2 fit paths passed bounded checks and independent export audits before execution; all full new-subset feature manifests passed collection, integrity and binding checks. The retired original-cache regression paths passed bounded checks. The revised six-case same-domain E3 has a separate implementation and validation gate; its full solves, diagnostics and evaluation graph were launched on 24 September. Historical scientific outputs remain unchanged.

The full-source pool preparation in Section 3 supersedes the old cache-only inventory. The old GSM8K cache contained 4,096 unique questions, while the full source-training pool contains 7,473. This paragraph records the earlier preparation stage; full E2 collection, fitting, and evaluation subsequently completed. The fit/solver preflight checks used small existing-cache subsets of the locked selected questions. Source-data downloading, prompt-manifest preparation, collection, and E2 binding audits are complete.

Every result key must include checkpoint SHA, target/adapter/drafter revisions, dataset and prompt IDs, feature-selection contract, training/evaluation seeds, temperature/top-p/top-k, output cap, context capacity, dtype, engine/version, device and timing definition. Resume only an exact matching key. Keep raw per-prompt tokens, termination reasons, timing and acceptance counters, plus failed/partial cells. Missing results stay missing; no inferred speedups from mismatched controls.

Required comparison columns:

| Identification | Training | Performance | Interpretation checks |
|---|---|---|---|
| Target, drafter, workload, method, checkpoint, seed, temperature, cap | Examples, selected-token coverage/anchors, epochs, LR, fit seconds/GPU-hours, peak memory | Mean request TPS, pooled TPS, TPS ratio to AR, TPS ratio to native/unadapted, average acceptance length, request latency | Output-token counts, actual length distribution, cap/EOS rate, timing uncertainty, sampler/bridge status |

For longer or sampled outputs, distinguish throughput ratios from latency ratios. They are not interchangeable when methods return different token counts. For latency reduction against a reference, use $1-T_{\rm method}/T_{\rm reference}$ on the declared comparable cohort; do not rename a TPS ratio as a latency reduction. Report target-vocabulary output tokens for cross-tokenizer throughput.

For stochastic preflight correctness, preserve the appropriate distributional evidence rather than expecting identical trajectories across algorithms. Do not claim a fresh manual semantic audit unless it has actually been performed and recorded. Novel recipe results and failures both belong in the appendix if they bear on the paper's claims.

## 12. Sources inspected for this plan

- Current main scope and caps: [main Table 1 source](ICLR/sections/main_table.tex).
- Placement and loss comparisons: [main ablation tables](ICLR/sections/ablation_main.tex).
- Mathematical architecture/objectives: [method](ICLR/sections/method.tex).
- Selected data, optimization and runtime contract: [protocol](ICLR/sections/protocol.tex), [recipe detail](ICLR/sections/recipe_detail.tex).
- Local upstream paper: [DFlash PDF](dflash.pdf), Table 1 and experimental setup: temperature 0/1 and Qwen3 2,048 output cap.
- Upstream reference implementation: [DFlash repository](https://github.com/z-lab/dflash), [generator](https://github.com/z-lab/dflash/blob/main/dflash/model.py), [benchmark](https://github.com/z-lab/dflash/blob/main/dflash/benchmark.py). Moving branches must be pinned before execution; they are not automatically identical to the paper-era code.
- Existing local DFlash package pin: [provenance](experiments/dflash_transformers_20260912/upstream/provenance.json), version 0.1.0, wheel SHA256 `b3fe38d9413efc30a952c8b38b34f1dcc696ba6d7b865acbf540a34cc53afaa2`.
- Existing standalone argument/RNG behavior: [benchmark](experiments/dflash_transformers_20260912/benchmark.py).
- Existing quarter-coverage fit and hardcoded seeds: [MSE25 trainer](experiments/dflash_mse25_20260914/train.py).
- T4 greedy-only bridge restriction and CPU conversions: [T4 generation](experiments/dflash_phase2_20260913/t4/generation.py).
- Measured example evaluation costs: [standalone result table](experiments/dflash_transformers_20260912/results/rerun_table.json).
- Budget snapshot: [turing_budget.json](turing_budget.json). Current operating constraints: [research policy](research_operating_policy.md), [usage guide](usage_guide.md).

## 13. Final preparation dependencies and collection budget

The larger source pools and twelve selected question manifests are locked. No dataset family is removed: every eligible pool is larger than its corresponding fit. Selection seeds change the training questions, while initialization, shuffle and anchor RNG stay fixed. The saved 128 evaluation questions stay fixed and excluded from training under the recorded exact/template checks.

The read-only cache audit checked all 21,472 reusable selected records after the bounded tests passed; all eight scopes passed without discrepancies. It does not regenerate old responses. The missing union is **104,988 target-specific records**, shared wherever the same target/question is selected by both new seeds or multiple architectures. Responses/features from different targets remain separate.

| Remaining dependency | Treatment before full launch |
|---|---|
| Missing selected responses/features | Collect exact missing IDs after authorization; bind only complete audited manifests. Do not fill gaps with old questions |
| T4 target weights | Restore the exact pinned model assets before its inference, new collection or bridge checks |
| Original temperature-1 measurements | Previously missing: execute the addendum after bounded checks; do not retrain originals or repeat their greedy evaluations |
| Historical control contracts | 33/34 greedy cohorts located; verify prompt/hardware/runtime/target contracts before ratios. KiCad 2,048-cap AR is not located in the indexed stores |
| Original KiCad placement cap | Four noncanonical placement variants are located at 8,192, not 2,048. Locate matching artifacts or explicitly scope missing-cap evaluations before a three-cohort comparison |
| New-checkpoint evaluation | Defer until full fitting produces the checkpoints, as requested |

The old **53–87 GPU-hour** estimate covers fitting/evaluation, **not** newly required collection. Remaining budget is **117.717 GPU-hours**, leaving a conditional **30.717–64.717 GPU-hour** envelope for collection. Historical KiCad generation/capture used 2.626 GPU-hours for 4,096 examples, but that is a different generation implementation and cannot certify the new campaign cost. The bounded four-question checks deliberately mix caps and are dominated by setup. They are not a reliable throughput estimate. Once generation is authorized, measure incremental batch costs and reserve the remaining budget before scaling; never assume the original estimate includes these extra data stages. Detailed evidence is in the expansion validation directory.

**E2 subsequently completed.** E3 fitting was separately authorized on 24 September after its clean gate. Cache reuse approval and budget headroom do not authorize E3 evaluation or E4--E5. No pending artifact is represented as an already completed scientific result.

**Bounded preparation completed:** 40/40 individual fit checks, 3/3 regression checks, 78 available serving cells, seven available collection paths, 12 CPU tests and the eight-scope reuse audit. This records preparation before completed E2 execution. Unresolved E3--E5 checks remain deferred. For T4 specifically, 25% feature coverage means 25% of eligible shared-text-prefix endpoints separately in prompt/response segments, not 25% of every target-token position.


## 14. Approved timing repetitions — supersedes earlier single-pass scheduling

The user approved this change on 20 September. **E2 subsequently completed under the four-assistant-GPU ceiling. E3 fitting was separately authorized and launched on 24 September; E3 evaluation and E4--E5 remain unlaunched.** Long-output vLLM remains planned at **one measured pass** if E5 is later authorized. Existing fit counts, data subsets, initialization, optimizer and decoding settings are unchanged.

**Cached first-seed exception (every table, including Tables 1 and 3):** the original seed's cached measurements remain **one measured pass, zero new passes**. Do not rerun those checkpoints to obtain three-pass timing. Reuse the existing values unchanged; do not duplicate a cached value into three observations or report a timing standard deviation for a single observation. Three-pass headline timing applies only to newly fitted checkpoints. The shared native precursor below is a separate, still-approved exception: two new native passes plus its compatible historical pass, reused across seeds rather than rerun per seed.

### Shared native precursor

For each target/workload/temperature at the standard 2,048-token cap, first audit its historical native measurement as pass 0. Run native **only twice more**, passes 1 and 2. The arithmetic mean of the three run-level mean-request TPS values is the shared native denominator for every training-subset checkpoint and its timing repeats. There is **no native rerun per training seed**. There are 17 workload rows × two temperatures = 34 reference groups, hence **68 added native passes**. This explicitly permits those timing repetitions despite the previous no-repeat policy; unrelated completed experiments remain excluded.

Historical pass 0 must match prompts, active target/adapter/tokenizer, engine/version, precision, hardware type, cap, temperature/filter settings and timing definition. At temperature 1, the RNG policy must also be compatible. If a supposedly existing original artifact is missing or incompatible, do not substitute an 8,192-cap result or synthesize metadata. The latest clarification establishes that the original sampled measurement was never made: its first native temperature-1 pass is explicitly added by the addendum above. KiCad 2,048-cap AR is complete. AR continues to use an existing compatible measurement; this native-specific approval does not create three-pass AR uncertainty.

### Evaluation-pass accounting

| Component | New full evaluation passes | Timing policy |
|---|---:|---|
| Shared native precursor | 68 | Two new passes + compatible historical pass, shared across all training subsets |
| Cached first-seed values in every table | 0 | Keep the existing single-pass measurements unchanged; no additional mapper timing passes |
| Two new training subsets, Table 1 chosen checkpoints | 204 | 68 checkpoint/workload/temperature combinations × three passes |
| Additional Table 3 placement ablations | 24 | One pass initially; scope repeats for close comparisons before claiming a speed ranking |
| Closed-form regression baselines | 36 | 12 workload combinations × three passes |
| Bridge CPU attribution | 12 | One diagnostic pass per checkpoint/workload, excluded from headline timing; separate eight-prompt detailed traces remain separate |
| Long-output vLLM | 102 | One pass per method/workload/cap, original training checkpoint only |
| **Total scheduled evaluation passes** | **446** | Excludes already completed historical passes and separate detailed traces |

There are still **40 iterative fits and three regression solves**. The base `matrix.json` remains the original 218-cohort scientific inventory so audited E5 IDs/configurations do not change. **`timing_matrix.json` is now the canonical execution schedule**; `render_timing_scripts.py` writes the `timing_*.sbatch` scripts. Do not launch both the base and timing scripts for the same measurement. Repeated timing does not retrain a checkpoint. Independent untouched-confirmation scope remains separate.

For each newly evaluated checkpoint, hold evaluation prompts and decoding seeds fixed across timing passes. Use independent warmup, exclude setup/compilation, and rotate mapped-checkpoint execution order across passes after the shared-native precursor. Store each pass under a different immutable key; never overwrite or resume a completed pass as another. The older historical native pass cannot be retroactively interleaved with new runs: report that historical reuse limitation, record GPU/runtime conditions, and inspect reference timing dispersion before a performance claim. No fastest-pass selection.

Let $n_r$ be native mean-request TPS in timing pass $r$, and $m_{s,r}$ the corresponding mapper statistic for a newly fitted training subset $s$. For those new checkpoints, report

$$
\overline n=\frac{n_0+n_1+n_2}{3},\qquad
\overline m_s=\frac{m_{s,0}+m_{s,1}+m_{s,2}}{3},\qquad
S_s=\frac{\overline m_s}{\overline n}.
$$

Report native and mapped timing standard deviations separately. The spread of $m_{s,r}/\overline n$ is **conditional on the common native mean**, not a confidence interval incorporating native uncertainty. When comparing training subsets, explicitly label the cached first seed as one timed pass and each new headline seed as three. Preserve cached table values; do not silently recompute their published ratios with the new native denominator. Any combined seed statistic must use a consistent denominator and disclose the unequal timing replication. Timing repeats are not independently trained models. Keep output lengths, cap hits, pooled TPS, latency and average acceptance for every pass. Never combine profiler-instrumented times with deployment timings. Retained AR ratios must clearly identify the single-pass AR reference.

`aggregate_timing.py` validates three distinct pass IDs, matching prompt tokens and contracts, computes each pass's metrics and uses this shared denominator for any number of fitted checkpoints. Historical imports require explicit reviewed provenance and original-file checksums; the script cannot fabricate an old pass. CPU tests cover control sharing, exact counts, mean-denominator arithmetic, duplicate pass rejection and contract mismatch rejection.

**Cost correction:** the earlier 53–87 GPU-hour fit/evaluation estimate predates this timing extension and the expanded data collection. It is no longer a total budget estimate. Full launch requires a refreshed estimate using measured cohort costs; neither this approval nor the scripts increases the GPU-hour cap.


### Timing implementation validation completed

All **29 available bounded runtime checks** passed: native and canonical mapped inference at both temperatures for five LoRA target/domain configurations and T1/T2, plus a second native pass-ID check. Each check uses four saved prompts with 1/16/32/64 output caps; these are validation outputs, not paper measurements. All seven checked greedy native/mapped pairs agreed on the bounded prompts. Temperature-one output trajectories are not required to be identical.

The final timer matches the historical standalone boundary: prepare/tokenize/copy inputs and reset RNG before the synchronized generation interval; convert outputs to CPU afterward. A CPU AST check enforces that interval. **Four additional representative GPU checks** of this final boundary passed with unchanged output tokens. In total **17 CPU checks** pass. Validation cost: **0.283333 GPU-hours**; jobs 35730/35732/35735 completed. Job 35729 was cancelled while pending because node08 was unavailable, and the check was relocated to node09 using checksum-matched assets and isolated canonical case manifests. No other jobs were touched.

No assistant jobs remain active. T4 and new-checkpoint checks remain dependency-deferred, and historical pass imports still require matching provenance before any shared average is released. Full execution is disabled. Evidence and source hashes are in the expansion `validation/` directory, not the scientific experiment logs.

### Collection continuation, 20 September 23:15 UTC

T1 job 35973 and T4 job 35975 reached their four-hour Slurm limits. Runtime logs contained no detected Python/CUDA failure; exact previously audited batch-script hashes were recovered after scheduler job details expired. They resume atomic saved-record collection as **36098** and **36099**, respectively. Capture dependencies were rewired; T4 capture remains explicitly held for complete cached-alignment coverage and audit. No completed rollout is deliberately regenerated. All six remaining KiCad placement evaluations are now complete.

### Original sampled-check continuation, 20 September 23:48 UTC

Job 36053 completed the LoRA and T1 bounded cases, then failed before loading a T2 model because node09’s T2 config still contained null evaluation/warmup paths. Those fields now point to the canonical node08 workload files, verified byte-identical on node09 (all four evaluation files contain 128 prompts). No completed measurements were invalidated by this missing-path failure. Job **36100** resumes the same check script; completed checks return without model execution. T4 native checks 36052 now depend on 36100. Full original sampled evaluations still await manual audit and release.

### E2 release update, 21 September 00:28 UTC

- **T1:** all 27,709 missing responses collected; feature capture 35974 running (12,841 feature files saved at 00:28 UTC; both target and source files are required per record).
- **T2:** 18,816 responses saved; job 35977 reached its time limit without detected runtime errors and resumed as **36104**, reusing saved records. Its capture dependency was rewired.
- **T4:** 14,848 responses and 7,153 exact cached alignments saved at the same check. Generation and zero-GPU alignment workers continue; capture remains held until full alignment coverage is verified.
- **Original temperature 1:** 104 bounded output prefixes reviewed for LoRA/T1/T2; full 26 first-time passes queued as **36101**, after native check job 36055.
- **T4 sampled integration:** all 16 bounded mapped prefixes reviewed, in addition to 32 native prefixes and the exact sparse-proposal rejection tests. Full original sampled evaluations queued as **36103**, after shared native evaluations **36102**. This does not imply full E2 sampled results are already available.

### Progress, 21 September 01:03 UTC

- First complete sampled three-checkpoint mean: **4B GSM8K 155.906 TPS versus native 119.825 TPS = 1.3011×**, mean acceptance **5.189**. Original checkpoint has one timing pass, each new checkpoint three, and native three. Exact source keys and per-pass metrics: `experiments/paper_expansion_20260919/results/sampled_three_checkpoint_means.json`.
- Original sampled full job **36101** is running; first two passes complete, sampled KiCad native pass0 at 80/128 at the 00:59 poll.
- All T1/T2 native bounded checks passed review; their shared passes1/2 are queued as **36105**, after 36103. They are shared across training subsets, not repeated per subset.
- T1 feature extraction: **25,665 target-side files** at that snapshot; source-side extraction follows and paired completion requires both sides. T2 generation: **21,504/27,709**. T4 generation: **16,640/27,709**.
- CPU alignment snapshot1 completed all 7,808 records with unchanged tokenizer/function pins. Snapshot2 runs as **36106–36109**, verified zero-GPU requests, skipping existing valid cache entries. Full T4 capture remains held until complete coverage.

### Feature accounting and GPU scheduling, 21 September 01:36 UTC

Feature progress counts must distinguish target files, source files, and complete pairs. T1 target capture has all **27,709** files; source capture had **15,698** files at the 01:35 snapshot. Earlier raw file-count progress was not paired-record completion. T2 capture **35978** is held to reserve both node08 GPU slots for the two T1 fits after T2 generation completes and the T1 integrity/binding gate passes; the running T2 generator is untouched. T2 capture must then resume after T1 fitting. Four assistant GPUs remain the cap.

### Complete LoRA sampled seed coverage, 21 September 02:10 UTC


128 fixed heldout prompts; BF16 Transformers SDPA on L40S; output cap 2,048; temperature 1, top-p 1, top-k 0. Original checkpoint: one timing pass. Each new checkpoint: three timing passes. Shared native: three timing passes. Checkpoints receive equal weight.

| Target / domain | Native TPS | RelaySpec mean TPS | Mean × native | Across-checkpoint SD (×) | Mean acceptance |
|---|---:|---:|---:|---:|---:|
| 4b / math | 119.825 | 155.906 | 1.3011 | 0.0599 | 5.189 |
| 4b / kicad | 111.340 | 191.046 | 1.7159 | 0.0483 | 6.515 |
| 4b / nanocoder | 107.344 | 113.760 | 1.0598 | 0.0478 | 3.595 |
| 8b / math | 104.179 | 132.275 | 1.2697 | 0.0423 | 4.620 |
| 8b / codealpaca | 123.251 | 127.709 | 1.0362 | 0.0270 | 4.366 |

TPS averages per-request tokens/second, then passes within each checkpoint, then checkpoints. Acceptance is averaged at the same levels. Across-checkpoint SD also contains timing noise. The JSON retains every measured pass, checkpoint hash, source key and additional timing metrics. Cases missing any required measurement are omitted until complete.


T1 full fits 36112/36113 are held until the full selected-data audit and manual fit release pass. Their dependencies also wait for T2 generation to free the second node08 GPU; T2 capture follows the second fit. Both fit jobs retain the canonical two-GPU training recipe.

### T1 fitting released, 21 September 02:43 UTC

The full audit checked 27,709 generated records and 55,418 paired feature files; both 16,384-question manifests passed selected-ID and evaluation-prefix exclusion checks. After reviewing this evidence and the earlier bounded export/optimization audits, full fit contracts were released. **36112** is running with finite losses; **36113** follows it, each using two GPUs and the unchanged three-epoch 25% MSE recipe. Full export audits plus both-temperature bounded evaluations are queued after them; full new-checkpoint evaluations remain gated on those results. T2 capture follows the two fits.

### T1 fit completion, 21 September 03:17 UTC

| Training subset | Updates | Fit minutes | Fit GPU-hours | Last logged minibatch loss |
|---|---:|---:|---:|---:|
| 43 | 6,144 | 16.583 | 0.5528 | 0.240162 |
| 44 | 6,144 | 16.169 | 0.5390 | 0.229587 |

Both use 16,384 questions, five maps, 25% prompt+response MSE, three epochs and LR0.001 on two GPUs. Losses shown are final minibatch diagnostics, not heldout losses. Export/evaluation checks run as 36114 while T2 feature extraction runs as 35978. T4 generation hit its second time limit without detected runtime failure and continues as 36115, preserving saved rollouts. All LoRA sampled three-checkpoint results remain complete; cross-transfer timing results are still incomplete.

### T1 evaluation release, 21 September 03:57 UTC

Both full exports passed exact BF16 reconstruction and frozen-fusion/gain checks. All 64 bounded output prefixes were reviewed; the 32 greedy prefixes matched the saved native prefixes. Full timing job **36118** evaluates both new checkpoints, four workloads, temperatures 0/1 and three timing passes each. Original greedy checkpoints remain reused. The completed check predecessor had aged out of Slurm’s live job table; accounting confirmed completion before the job was released without that obsolete dependency. The four-GPU cap remains enforced.

### Continuation and alignment update, 21 September 04:31 UTC

Original sampled job **36101** reached its allocation time limit after 22 complete passes, without a detected runtime error. **36127** resumes the same audited commands and skips complete measurements; dependent native job **36102** was rewired to wait for 36127. T1 new-checkpoint full evaluations continue as **36118**. The second T4 CPU snapshot finished all 16,512 records present at snapshot start; this is not full collection coverage. Eight disjoint two-CPU jobs **36119–36126** now cache the next available snapshot, reusing existing exact entries. Every request was verified to allocate zero GPUs. T4 feature capture remains held pending complete coverage and wrapper authorization.

### T2 fits prepared, 21 September 04:49 UTC

Two full T2 fits are queued as **36129/36130**, each two GPUs and held. They depend on completed T2 extraction and the existing integrity/binding audit **35830**; release additionally requires manual manifest review and a live four-GPU-cap check. No training has started on incomplete features.

### T2 training release, 21 September 05:55 UTC

T2 feature collection and full integrity/binding job **35830** completed. Both 16,384-question manifests passed identity and evaluation-prompt exclusion checks; all 55,418 new feature files passed integrity checks. Full fit contracts were manually released and jobs **36129/36130** released sequentially within the four-GPU cap. Full export/bounded evaluation checks **36133** follow both fits. Original LoRA/T1/T2 sampled job **36127** completed all 26 passes; native T4 timing job **36102** is running.
