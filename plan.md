# Current execution policy — Transformers evaluation only

Use nodes **node08 and node09**, up to **8 assistant GPUs concurrently** (four L40S per node). Transformers replaces vLLM for the current rerun. Reuse all18 existing AUF checkpoints; **no training**. Rerun AR/native baselines for all3active target LoRAs, then evaluate six architectures/domain on the same128prompts. BF16, defaultSDPA, greedy/nonthinking, original caps2048/8192/2048. Per latest user instruction: **no cross-method token-agreement checks and no output-length validity checks**. Continue recording output-token counts, timing and acceptance for the results. Poll approximately every10minutes; stay through completion and provide the final table. Supersedes older node/cap/precision/exact-agreement release restrictions for this rerun. Budget remains600GPU-hours.

## Completed matched-AUF serving study — 2026-09-11

Complete: explicit mixture1.3176x/1.3288x; learned target-router1.3212x/1.3243x native. All3072 timed sequences and finish reasons match selected-target AR. Router383/384 correct. Reports fetched locally. No jobs queued.

Used only the completed fusion-r56/alpha56 sampled-AUF checkpoints: GSM8K and KiCad seen16000 from dflash_auf_scale_20260910, NanoCoder final from dflash_nanocoder_sampled_auf_20260911. All4096 unique examples,4096 rollout cap,8 anchors,2000updates. No mapper/body retraining. Fit prompt-only target router on4096/domain and run two12-client benchmarks: explicit target mixture and learned request-level target routing, each native/mapped with2paired repeats. Freeze selected target per request; preserve the Scotland factual-question source-domain misroute and use its actual selected-target reference. Per-domain template selection; exact output/finish and grouped-kernel gates before full runs. Max4GPUs. Family experiments/dflash_auf_serving_20260911. Report training times alongside all domain results.

## Completed experiment — NanoCoder sampled AUF (2026-09-11)

Complete:1.05896x native,acceptance5.35569 vs5.04153,training272.20s/0.15122GPUh. All256 native/mapped outputs match active-target references. Report:experiment_logs/2026-09-11_dflash_nanocoder_sampled_auf.md. No deployment queued.

User authorized only standalone fusion-r56 AUF training/evaluation on4096 unique NanoCoder examples,8 sampled anchors,4096 response cap. Match GSM8K/KiCad2000-update/16000-presentation schedule. Reuse caches; final128-prompt evaluation at2048 cap with fresh native timing. No mixture/router deployment queued. Family:experiments/dflash_nanocoder_sampled_auf_20260911. Training time must accompany every domain comparison.

Reporting preference: every future cross-domain results table must include training wall time for GSM8K, KiCad, and NanoCoder; distinguish fitting time, GPU-hours, and shared generation/extraction costs. Mark unavailable measurements explicitly.

## Current status — stopped 2026-09-11

All assistant experiment jobs canceled at user request. No deployment follow-ups are authorized or queued. Latest deployment/router code and artifacts removed; completed standalone artifacts retained. `todo.md` cleared. Older sections below are historical records, not launch instructions.

## Correction: KiCad data expansion versus GSM8K repetitions

User clarified that the cumulative-example exception applied only to GSM8K. The completed KiCad repeated4,096-example run is a training-duration side result and does not fulfill the requested16k-distinct-example expansion. Correct KiCad scope: distinct training prompts, existing4096 response cap; save4k/8k/12k/16k checkpoints and evaluate only8k/16k. Preserve existing artifacts without claiming KiCad data expansion is complete. Canonical pool verified:15,366 eligible distinct direct training prompts, original4,096 prefix exact, zero held-out prompt overlap. User authorized roughly12k additional rollouts after existing work finishes; generate11,270 new unique prompts at4096 response cap, no duplication. Existing runs all completed. Family `experiments/dflash_kicad_auf_data_scale_20260910`. A literal16,000-unique-example endpoint is unavailable under the current split; do not claim otherwise. Generation jobs30975–30978 and collection audit30979 completed successfully in83 minutes. User authorized downstream launch. Extract new dense BF16 features, reuse old4096 shards, fit fusion-r56 AUF for one unique pass through15,366 examples. Save4000/8000/12000/15366; evaluate8000/15366 only on unchanged128 prompts. Eight sampled training anchors per example; no NanoCoder dense-supervision change. Downstream complete: capture30996–30999, feature audit31000, train31001, eval31002–31005, finalize31006. Finalized22:26:14 on2026-09-10. The8k/final15,366-unique checkpoints reach1.3196x/1.3358x native, acceptance lengths7.7954/7.8950; all256 new requests exactly match target references. Results and report fetched locally. Max4 GPUs. No prior experiment was stopped. GSM8K repeated-data run remains as authorized and is complete.

## AUF cumulative-example scaling — authorized

User confirmed16k cumulative example presentations, reusing the existing4,096-example caches and4096-token response cap. No decoding or capture. One fresh fusion-r56 AUF trajectory/domain,2000 global-batch8 updates with fixed2000-step cosine schedule; save weights and optimizer at4000/8000/12000/16000 presentations. Evaluate only8000 and16000 on the same128 prompts, reusing prior native/uniform/AUF controls.4k/12k snapshots retained unevaluated. This tests training duration, not16k unique data. Previous3-epoch AUF processed12,288 examples with a1536-step schedule; disclose this schedule difference. Family `experiments/dflash_auf_scale_20260910`; Snapshot serialization gate passed. Training jobs30826/30827 are running; checkpoint evaluation jobs30828–30835 and finalizer30836 are dependency-queued. No local watcher is required. Max4 assistant GPUs, allL40S with different physical cards permitted.

## GSM8K / KiCad AUF extension — complete

4,096 cached examples/domain,4,096 training response cap; fusion-r56 AUF versus matched uniform recipe,8 anchors/example,3epochs. GSM8K AUF1.2490x native and1.0344x uniform,tau5.6604. KiCad AUF1.3227x native and1.0444x uniform,tau7.8209. All768 final outputs exactly match active-target AR. Report: `experiment_logs/2026-09-10_dflash_auf_domains.md`. Results generated locally from complete original measurements. Additional timing jobs30796–30799 and30800 canceled at user request; no further runs authorized.

Hardware policy (explicit user instruction): different physical NVIDIA L40S cards are permitted. Do not require identical GPU UUIDs or repeat benchmarks solely for a different card of the same type. Preserve hardware metadata and use the declared GPU type.

## NanoCoder direct-objective study — authorized 2026-09-10

Full source-train set (18,019), cached 16,384-cap actual-target rollouts and dense supervision. User requests MSE and direct next-token CE without masked diffusion blocks, plus architecture ablations, to test a >1.10× native standalone gain. Working interpretation: clean-token causal prediction through frozen DFlash; MSE uses the active target’s final pre-head state. Explicit custom training contract and deployment mismatch will be documented and validated. No new mixture is launched unless standalone clears the existing threshold. Family: `experiments/dflash_nanocoder_direct_20260910`. Full data capture is complete: 5,260,941 response labels/epoch. Complete: all nine fits and all eleven benchmark conditions finished. All 1,408 outputs exactly match adapted-target AR. Best new configuration full_ce reaches only 0.6690× native speed; previous AUF reaches 1.0707×. No variant clears 1.10×, so no follow-on deployment is launched. Four evaluation workers finished in 25.7–33.2 minutes. Total study allocation: 14.771 GPU-hours. Final report: `experiment_logs/2026-09-10_dflash_nanocoder_direct.md`; full results synced locally. No study jobs remain running or queued.

## Target-LoRA router experiment — complete 2026-09-10

Completed: router training 1.495 CPU seconds, 384/384 correct source-domain decisions. All 2,304 reported timed outputs match selected-target AR. Adapted/native routed speedups: 1.2220×, 1.2182×. 2.1625 actual GPU-hours, peak 4; all jobs terminal. This is request-level hard routing, not token-level target mixing or a quality-oracle router. Final report: `experiment_logs/2026-09-10_dflash_target_router.md`.

Train a prompt-only, request-level top-1 gate over frozen GSM8K/KiCad/Rust Qwen3-4B target LoRAs; select the matching existing DFlash fusion correction with the same LoRARequest ID. This is a custom domain-classification gate using canonical sklearn TF-IDF/multinomial logistic regression, not token-level target mixing or quality-oracle routing. No base-only target generation. User-content-only input, no system-template or gold-ID features. Train12,288 examples and evaluate128/domain; current frozen gate classifies384/384 correctly and reproduces all scheduled prompt token IDs. Ambiguous/out-of-domain requests have no canonical expert label and are not scored as wrong.

Four-GPU aggregate cap. Bounded fresh AR and native/mapped routing gates precede12-client serving. Two native-versus-mapped routed repetitions on matching physical GPUs; two explicit-target mapped controls quantify routing overhead. Same384-request schedules and2048/8192/2048 caps, greedy nonthinking vLLM. All routing, tokenization and serving latency is timed; only JIT-free passes count, bounded workload warmup costs reported. Family`experiments/dflash_target_router_20260910`; one new final report after completion. No per-token target MoE claim.

## Authorized follow-up — objectives, steering, traffic and interpretation (2026-09-09)

Execute end-to-end under the four-GPU aggregate cap. NanoCoder compares existing dense uniform CE with upstream gamma7 decay and a declared local implementation of published Spec-AUF; reuse18,016 cached adapted-target rollouts, initial fusion-r56 factors, dense15-label tiling,3epochs/6,756updates. Family: `experiments/dflash_nanocoder_objectives_20260909`. New objective loss/gradient validation precedes training and exact active-target AR comparison gates every result.

Math/KiCad family: `experiments/dflash_steering_20260909`. Compare training-derived mean correction, learned2560-vector bias, fusion-r56, and bias+fusion; same4096 cached examples/8anchors/3epochs/final checkpoint. Bias LR0.01 versus fusion LR0.0001 explicitly recorded. Separate logs for objective comparison, steering, traffic composition, and follow-on causal interpretation. Traffic uses actual concurrent target-LoRA serving,12clients, predeclared mixtures, per-domain latency/tokens and total throughput. No model-quality claim from draft acceptance. No new target generation planned.

Status (2026-09-10): all four follow-up studies are complete, including the three 12-client serving traffic profiles and 21 causal interventions per Math/KiCad domain. All 6,400 reported timed speculative outputs match their actual active-target AR references exactly. NanoCoder AUF remains below its 1.10× mixture threshold; no NanoCoder mixture was launched. All jobs are terminal, peak 4 GPUs, 13.9978 total GPU-hours including validation/startup. Final reports are indexed in `experiment_logs/README.md`; raw outputs, fitting histories, hashes, numerical audits and metrics are preserved in the four study families.

## NanoCoder dense supervision complete (2026-09-09)

Same18,016 cached NanoCoder rollouts/16,384 response cap, same original fusion-r56 checkpoint and optimizer/update budget as the sampled 18K comparator. Three epochs of adjacent 15-label blocks cover every response token after the first clean anchor exactly once per epoch: **5,242,556 labels/epoch; 15,727,668 total**, verified by runtime counters. This is dense token coverage, not enumeration of all overlapping anchor windows.

Fresh vLLM actual-Qwen3-4B+NanoCoder target evaluation: **dense 1.0424× native and 1.0011× sampled** (paired 95% interval 0.9952–1.0074×). Mean acceptance length 5.2810 vs 5.2693 sampled/5.0415 native. All 384 outputs match AR exactly. Dense fitting 44.7 minutes on 2 GPUs, vs 15.6 minutes for sampled; incremental study cost 1.7817 GPU-hours, peak 2 GPUs under cap 4. **No convincing speed benefit from this dense recipe; below 1.10× deployment gate. All jobs complete, no mixture or further run scheduled.**

Report: `experiment_logs/2026-09-09_dflash_nanocoder_dense.md`. Artifacts: `experiments/dflash_nanocoder_dense_20260909`; final factors/raw metrics backed up locally, prior rollout/feature cache reused. `results/coverage.csv` records per-example supervision counts.

## NanoCoder diagnosis and training scale-up complete (2026-09-09)

Three independent final-checkpoint continuations from the initial fusion-r56 fit: original 4,096 examples/4,096 cap, same examples/16,384 cap, and 18,016 examples/16,384 cap. Actual BF16 Qwen3-4B + NanoCoder target throughout; unchanged 128-prompt/2,048-cap nonthinking greedy vLLM evaluation.

Best expanded fit: **1.0431× native**, **1.0271× initial fit**, mean acceptance length **5.2693 versus 5.0415 native**. All 640 new speculative requests match saved actual-target AR tokens and finish reasons exactly. Extra optimization control: 1.0288×; longer-cap condition: 1.0236×. More examples help modestly; a larger cap alone does not improve the control in this trial. All predeclared fits reported, no dev selection.

Reports: `experiment_logs/2026-09-09_dflash_nanocoder_diagnosis.md` and `experiment_logs/2026-09-09_dflash_nanocoder_scaling.md`. Full artifacts: `experiments/dflash_nanocoder_scale_20260909`. Expanded rollouts (5,260,572 response tokens) backed up locally; 161.62 GB logical dense feature cache persists on node06 for retraining. All jobs complete, peak 3 active GPUs (cap 4), 5.6536 incremental GPU-hours. **Below the 1.10× gate: no deployment mixture launched; no further run scheduled.** Earlier study entries below remain their own completed results.

## NanoCoder fusion-only run complete — stopped at threshold (2026-09-09)

One fusion-r56 CE fit,4,096 CodeAlpaca training prompts (4,096 response cap),128 held-out prompts (2,048 cap), greedy nonthinking actual BF16 Qwen3-4B+NanoCoder target. Training197.6s on2GPUs. Native139.53tok/s, mapped142.25tok/s: **1.0194× native**, below the strict1.10× gate. Average acceptance length including verifier token5.0415→5.1320. All256 speculative requests match active-target AR token IDs and finish reasons exactly; no capped eval requests.

**Stop as requested. No GSM8K/KiCad/NanoCoder mixture benchmark or further experiment was launched. Await user direction.** Final report: `experiment_logs/2026-09-09_dflash_nanocoder.md`. Artifacts: `experiments/dflash_nanocoder_20260909`. Rollouts and final factors backed up locally;31.68GB dense features persist on node06. All jobs complete, peak4GPUs,1.2633actualGPU-hours including validation/collection/training/evaluation.

## NanoCoder adapter staged locally (2026-09-09)

User-selected `usernamebetter/nanocoder-v1`, revisionf078bfc2722bdb7bf644906cc7d81662ab3de9d2: adapter, tokenizer, template and model card downloaded to `model_staging/nanocoder_v1/adapter/` and publisher hashes verified. Manifest: `model_staging/nanocoder_v1/setup/manifest.json`. User confirmed proceeding on the Turing network; the narrowed run above supersedes this staging status. Candidate compatibility/limitations: `model_staging/adapter_reviews/nanocoder_v1.json`.

## Prometheus coding-target experiment cancelled (2026-09-09)

User cancelled downloads before inference or training. No GPU jobs were launched. Downloaded model/data files were discarded at the user’s request; do not resume.

Inspected `prometheus04/qwen3-4b-code-finetuned`, pinned revisiond2764efc3d65f80b2e6f4c5dd4e996718fe912dc. Actual merged BF16 Qwen3-4B target; no published loadable adapter. Standalone native versus one fusion-r56 CE fit,4096 training examples/4096 response cap and128 evaluation prompts/2048 cap, greedy nonthinking; rStar-Coder synthetic_sft source with mapper seed-group-disjoint split. Local download then node06 project transfer, bounded compatibility/output/training checks before full collection. Four-GPU aggregate policy.

Publisher caveats:10k target-training examples, HumanEval improvement but MBPP regression, published padding labels included in target training, no exact target-training subset/revision, no independently established quality gain under our nonthinking contract. These are recorded before relying on outputs. Do not treat the checkpoint as a dynamic target LoRA or claim target quality from draft acceptance. Artifact family: `experiments/dflash_prometheus_code_20260909`. Earlier interpretability probes are paused while this requested study runs.

## Coding diagnosis and fusion interpretation complete (2026-09-09)

Two separately logged studies are complete. Rust fusion-r56 improves held-out CE but only20 net argmax predictions across3,392 fixed-anchor tokens; CS starts with high live τ and gains fewer contiguous matches than its CE reduction suggests. Doubling the update worsens fixed-prefix predictions. See `experiment_logs/2026-09-09_dflash_coding_diagnosis.md`.

Across math/KiCad/Rust/CS,87–93% of response correction energy is in its mean component. A training-only constant vector retains77–93% of CE improvement; perpendicular-to-target-shift corrections retain95–100%. Own expert is best on each workload; target-LoRA parameter-span enrichment does not predict speed gain. These support task-specific steering, not simple restoration of base features. Constant-vector speedup is **not measured**. See `experiment_logs/2026-09-09_dflash_fusion_interpretability.md`.

No new fitting/target generation; total0.3233actualGPU-hours, peak4. All GPU jobs complete. Dense paired features and raw predictions persist. Further training or live constant-vector deployment is not launched.

## Concurrent multi-LoRA serving complete (2026-09-09)

Implemented one shared BF16 Qwen3-4B target and one DFlash with request-selected fusion adapters using vLLM Punica grouped kernels. Math, KiCad and Rust requests execute concurrently through an AsyncLLM HTTP streaming service; no global fusion-weight swapping or learned router. On the same128 prompts/domain, mapped/native throughput is **1.2142× at6 clients** (883.78 vs727.86 tok/s) and **1.2188× at12** (1438.51 vs1180.28 tok/s). Acceptance length **6.3612 vs5.2699** at both concurrency levels. All1,536 timed outputs match saved active-target AR exactly. No retraining; four-GPU peak;1.9031actualGPU-hours. KiCad accounts for88.5% of output tokens; these are single-workload measurements, not independent timing confidence intervals.

Report: `experiment_logs/2026-09-09_dflash_multilora_serving.md`. Source/results: `experiments/dflash_multilora_serving_20260909`. Reusable bounded service launcher: `deploy.py`; benchmark servers terminate after measurement. CS full INT4 checkpoint is excluded from this shared-base LoRA deployment.

## CS extension complete (2026-09-09)

The supplied CS INT4 checkpoint was tested standalone and in math/KiCad/CS MoE. All 1,792 new full speculative requests match active-target AR tokens and finish reasons. Standalone fusion-r56 gives **1.0424× native throughput**, τ **9.2884 vs 8.9293**, with 290.5 s training on two GPUs. In two-engine deployment, router-only gives **0.9797× direct expert selection**; scratch-trained MoE gives **1.0225×**, driven by KiCad (1.0255×), with math 0.9918× and CS 0.9656×. This is a modest aggregate improvement, not a general routing benefit.

The release is a full INT4 target, not a loadable LoRA. Each GPU worker therefore hosts two resident vLLM engines/drafter copies: BF16 math/KiCad with target LoRAs, and the actual CS target. This preserves the requested target but differs from the earlier shared-base deployment. Both studies are complete; actual allocation cost **8.7556 GPU-hours**, span **3 h 16 min 21 s**, peak **4 GPUs**, no full training/timing overlap. Reports: `experiment_logs/2026-09-09_dflash_cs_awq.md` and `experiment_logs/2026-09-09_dflash_cs_moe.md`. No further experiment is launched.

> **2026-09-09 complete — shared fusion-expert MoE:** Both target sets and both training conditions are complete. Fusion-r56; all2,560 measured requests match their requested target-LoRA AR exactly. Pair/triple traffic speed versus direct target-ID selection: router-only0.9806×/0.9831×; scratch1.0088×/1.0157×. Gains are modest and driven by KiCad; no general learned-router benefit. Allocation span3h26m28s,12.3417actualGPU-hours, peak4GPUs, no reservations remained at completion. Complete report: `experiment_logs/2026-09-09_dflash_moe_deployment.md`; sources/results: `experiments/dflash_moe_deployment_20260909`.

**Current GPU policy (2026-09-06): user revoked the temporary two-GPU limit. Up to FOUR GPUs total across assistant-launched running jobs and pending reservations are authorized. This is not an account-wide cap. Historical two-GPU descriptions below document earlier runs; new launchers must enforce four.**

**Completed2026-09-06: all17 fits and18 evaluations passed; approximately2h54m wall. See experiment_logs/dflash_cross_size.md. No sweep jobs remain active.**

# DFlash transfer: approved reduced ablation sweep

User authorized implementation and launch on2026-09-06. Source revision: `experiments/dflash_ablation_20260906_r2/`; prior revisions and cancelled artifacts remain immutable. Validation passed and the reduced sweep is launched: initial job28074 (train-only4096 H-state capture), controller session51167. It proceeds automatically to17 shared fits and18 evaluations; at most two assistant GPUs. Runtime math and serving code reuse the previously audited implementation and upstream references.

## Approved matrix

Exactly18 configurations, all with training response-token cap4096 (shorter completed responses are retained without padding). Exactly three training epochs, final checkpoint (zero-based epoch2), no dev-loss evaluation or early stopping. No dev architecture selection. No new rollout generation or shared context-feature extraction.

| Comparison | Configurations |
|---|---:|
| C-only and C+E+H; added/replacement C × linear/pre/post C order, E/H linear |12|
| Added-linear C-only and C+E+H at1024/8192/16384 training examples;4096-example configurations already above |6|
| Total |18|

Removed:512/1024/2048 rollout-cap dimension, E-only/H-only live-teacher diagnostics, E/H ordering sweep. All18 deployment configurations use the8B target and adapted4B drafter without the4B teacher. Train fits are shared between compositions:17 distinct interface fits for18 evaluations.

## Evaluation and cost

One128-prompt evaluation per configuration:2304 measured prompt generations. Same saved NuminaMath eval token IDs,2048 generated-token cap and benchmark settings. Reuse recorded AR8/native8 controls from the prior rollout study; no AR/native generation jobs. The original four separate warmup prompts remain part of the existing timing contract, not a dev evaluation or selection pass.

Planning budget6–10 GPU-hours, approximately3–5 wall hours if both GPUs are occupied; queue time excluded and poor acceptance can exceed the estimate. Successful-speed evaluation projection2.37 GPU-hours; two slow variants give4.09–4.88 GPU-hours. Includes a conservative2–5 GPU-hour overhead allowance for train-only H capture, training, loading and exports. Shared25% context cache is already complete. Record actual job GPU-hours and request-wall timings.

## Fixed scope

Transfer the frozen Qwen3-4B DFlash drafter to Qwen3-8B. Both targets and the drafter remain frozen; train context (C), input embedding (E), and output head (H) adapters independently, then compose them. This is our custom transfer method, not official DFlash training.

Use vLLM 0.28.0+cu129 on node12 L40S GPUs, BF16, TP=1. Keep vLLM's scheduler, paged KV, DFlash blocks, attention kernels and greedy verifier. No Transformers inference fallback, no thinking mode, and no Python per-token serving loop. PyTorch optimizes frozen-feature objectives.

At most **two concurrent assistant-launched GPUs**, including pending reservations. This does not cap the user's independent jobs. Reserve bounded GPU-hours before submission and reconcile failed/completed jobs. Remain within node12 `/tmp/yashas.kotre/spec_decode` and master `/home/yashas.kotre/spec_decode`; the existing `opsd/.venv` interpreter/packages are the permitted exception.

One staged sweep, one controller, one final report. No preflight Markdown experiment logs; validation evidence is machine-readable. Preserve source revisions, outputs and caches.

## Models and interfaces

Qwen3-8B hidden width is4096; Qwen3-4B/drafter width is2560. Vocabulary151936; matching token IDs are required. Context comprises five block outputs at layers[1,9,17,25,33], corresponding to before-layer hooks[2,10,18,26,34]. Both targets have36 layers.

| Interface | Learned setting | Setting when absent |
|---|---|---|
| C | 8B context to source per-layer/fused space | Live 4B teacher, with independent incremental paged KV |
| E | 8B embeddings through4096→2560 adapter | Frozen original E4 table |
| H | D4 states through2560→4096 adapter, then U8 | Frozen original U4 head |

C-only removes the 4B transformer from deployment. E-only and H-only necessarily execute the live 4B teacher and are diagnostic ablations. The standalone naive baseline is excluded from this study as requested; its separate disposable live-teacher measurement remains outside the report. Never substitute precomputed deployment context for the live teacher.

The 8B verifier keeps its own unchanged E8/U8. Draft tables are loaded separately; validate their attachments before timing.

## Architectures and objectives

Parameter-free `R(x)=x/sqrt(mean(x²)+1e-6)` uses FP32 reductions. Each interface has three projection orders: `W x`, `W R(x)`, `R(W x)`. Bias-free maps, no learned extra RMS gain. Preserve the original source fusion normalization N4.

- Added C: five independent4096→2560 maps followed by frozen F4 and N4. Pre/post RMS acts separately per layer.
- Replacement C: fresh20480→2560 fusion, then original N4. Pre RMS acts on the entire concatenation; post RMS precedes N4.
- E:4096→2560 map on E8[token].
- H:2560→4096 map on frozen D4 output states before U8.

Define `rel(a,b)=sum((a-b)²)/(sum(b²)+1e-6)` per token/vector.

- Added C loss: mean of five per-layer relative errors, plus relative error after frozen F4/N4.
- Replacement C loss: relative error after N4 versus N4(F4 z4).
- E loss: relative error versus E4[token] on observed sampled token occurrences, with mask and chat-special tokens explicitly included.
- H loss: exact full-vocabulary `KL(softmax(U4 h) || softmax(U8 g(AH,h)))`, temperature1. No top-k approximation and no persisted logits.

Use equal total weight per example, explicitly distinguishing this from the earlier fixed32-position pilot. H uses two anchors and15 draft states per anchor. E includes one occurrence of each required special token per example. Prompt and response positions are both present; the main training loss averages eligible positions within each example.

AdamW lr1e-3, betas(.9,.999), weight decay0, clip norm1; FP32 adapter master weights and BF16 matmuls. Exactly three epochs, 5% warmup then cosine; export the final completed epoch checkpoint (epoch index2) for every fit. No dev-loss evaluation, dev-based checkpoint selection, or early stopping. Nonfinite-loss and correctness checks remain mandatory. Historical512/4096-rollout pilots both selected epoch index2, already their final epoch; retain their original results and provenance. C/E effective batch2048 positions; H effective batch128 with32-state microbatches. Atomic epoch-boundary resume checkpoints retain optimizer state and step counters. Never count windows as independent examples.

## Data and persistent caches

Reuse the existing NuminaMath split and saved 8B-generated4k continuations:16384 train, same disjoint group IDs and seed42. The existing256 dev examples and caches are retained but unused in the revised sweep; do not merge them into training. Dataset revision `9d8d210c9f6a36c8f3cd84045668c9b7800ef517`. No new rollout generation.

Use **4096 response-token cap only**, derived from the saved4k continuations. Earlier independently generated512 sequences remain historical data rather than inputs to this controlled sweep.

The authorized cache retains one deterministic random position per four-token group, separately for prompt and response. Both models use identical positions; final partial groups contribute one position. Fixed positions are reused across epochs. Shorter caps crop the shared cache, with minor boundary rounding rather than resampling or additional teacher passes.

Exact source counts: train21,618,399 total tokens/5,416,257 selected positions; dev360,449/90,290. Paired BF16 payload366,515,768,320 bytes (366.5GB). Retain token positions, prompt lengths, group IDs, rollout hashes and file checksums. Node-local persistence is not a durable off-node backup.

H requires an additional compact cache: two deterministic response anchors per example per length, each with15 frozen native-D4 output vectors. Use native vLLM target4 teacher context and its DFlash draft path. A capture-only hook substitutes the recorded8B anchor token before draft input construction; generated target4 outputs are discarded. It is never enabled during evaluation. The source prefix and anchor are saved, and complete blocks may extend beyond the stored response/EOS. Validate this declared capture contract before full H capture. The original full train/dev H-state estimate was approximately10.2GB BF16; revised capture needs train states only. Preserve any completed dev artifacts.

## Evaluation contract

Greedy temperature0, top_p1, top_k=-1, min_p0, repetition penalty1, presence/frequency penalties0, seed0, ordinary EOS151645, thinking disabled. DFlash block16 (15 proposed plus anchor), **2048 generated-token cap**, context4096, one request at a time per GPU. Use the saved evaluation token IDs with paper math suffix:

`Please reason step by step, and put your final answer within \\boxed{}.`

Retain vLLM CUDA graphs; warmup and startup are recorded separately. Requests affected by JIT/capture are retried once and both cold time and valid warm time retained. Record device UUID, setup, warmup, request wall time, output tokens, acceptance counters, peak memory and per-request outputs.

Report request-wall speedup and token-normalized throughput speedup against the corresponding target AR control, plus mapper/native8 ratios and paired prompt bootstrap intervals. Controls share hardware/backend/settings but separate Slurm allocations may use different physical GPUs; record that limitation. Do not label the vLLM/L40S experiment an exact H200/Transformers paper replication. BF16 output disagreements are reported; unchanged task accuracy is not assumed.


## Launch validation and provenance

Existing r1 audits cover all runtime architectures, greedy-verifier checks and canonical references. r2 validates eight small interface fits for exactly three epochs with no dev access, checks final-checkpoint export on both fusion backbones, and audits actual target-verifier tokens before launch. Source hashes, recipes, checks and jobs are retained in setup/ and validation/; no preflight experiment log. Two assistant GPUs maximum, including pending reservations. Full sweep runs only after its revision-specific gate passes.


## LoRA pilot: dataset-first selection (2026-09-06)

Require an accessible, explicitly identified adapter-training dataset, pinned adapter and dataset revisions, and the published prompt/preprocessing contract before selecting a LoRA. Use task-specific mapper data; do not substitute NuminaMath. A published dataset alone does not establish that its test split was excluded from adapter training.

The initial downloads remain acquisition artifacts, not approved training inputs: TanXS web-fiction lacks an identified public training corpus; Neobe translation names a gated corpus whose access is unresolved; minpeter function calling publishes its corpus but its training configuration includes both train and test files. Do not call that test file target-held-out.

Replacement candidates under validation:

- `Builder-Neekhil/photography-fundamentals-qwen3-4b`, adapter revision `87e71a5991660074bad9186bf94f5ffdff05df19`, explicitly names `Builder-Neekhil/photography-fundamentals-sft`. Dataset revision `997bb92faacfff4cbbd37e75fa1983026ae0a765` is publicly accessible and exposes train/test Parquet files. Prefer this split structure for the first diagnostic, subject to tensor, prompt and split audits.
- `AbijahKaj/qwen3-4b-skidl` explicitly names `AbijahKaj/kicad-netlist-sft-dataset`; dataset revision `1843b0348b078165c65ecb1f68861acf9ccdec43` is public. Acquire adapter-only `lora` branch at its own pinned revision, not merged main weights. Only a train split is published: a new mapper split is not evidence of an unseen target test set.

Metadata and accessibility evidence: `experiments/dflash_lora_pilot_20260906/setup/candidate_audit.json` and `setup/dataset_audit.json`. Neither candidate has passed runtime or task validation yet. No mapper training has started. Initial runtime probes failed because the audit-output directory was missing; they do not establish a model incompatibility. Fix and repeat bounded validation before scaling. Keep the two-assistant-GPU cap.


### Superseding LoRA domain selection

User rejected photography and circuit-design candidates. Do not acquire or train these candidates. Prioritize established math and general coding tasks, public training data, and benchmark provenance. Do not equate a famous dataset with a widely used adapter.

Preferred coding candidate for compatibility validation: `ethicalabs/Flwr-Qwen3-4B-Coding-PEFT` (revision `9906f08cf8569784e89fc0596fb63321dca8c318`). Public Code Alpaca training data (`flwrlabs/code-alpaca-20k`) and reproducible FlowerTune source; Flower's coding leaderboard reports the matching Qwen3-4B entry at HumanEval64.63 and MBPP54.80. These are upstream results, not ours. This is rank8 DoRA (`use_dora=true`), not ordinary LoRA: serving/capture must correctly support its magnitude component, or explicitly validate canonical merging; never drop that component.

Math remains unresolved: searched public exact-base adapters and GSM8K releases. Available candidates have weak adoption/provenance, incompatible base variants, merged-only releases, or reasoning-oriented contracts. Do not launch one merely to fill a math row. No new target-adapter training is authorized by this selection note; a reproducible in-house math LoRA on a standard dataset is a possible alternative if public candidates remain unsuitable.

Sources: https://huggingface.co/ethicalabs/Flwr-Qwen3-4B-Coding-PEFT ; https://flower.ai/benchmarks/llm-leaderboard/code ; https://github.com/ethicalabs-ai/FlowerTune-LLM-Labs


### Selected ordinary math LoRA

User requested a simple existing math LoRA instead of DoRA or further popularity filtering. Selected `tahamajs/Qwen3-4b-gsm8k-Qlora-SFT`, pinned revision `d6bd938670deb484c3c3e6f18b2b0ac7e13ac235`. Its adapter config names `Qwen/Qwen3-4B`, ordinary LoRA rank64/alpha128 on attention and MLP projections, no DoRA or saved embedding/head modules. Acquire locally under `model_staging/qwen3_4b_math_lora_20260906/`, then mirror to node12 through the existing CPU-only transfer procedure.

The model metadata tags `openai/gsm8k`; the README's training-data section remains an unfilled template. Thus the dataset association is published, but exact training subset/preprocessing is not established. Do not describe this as an exact reproduction of its author's training or as a widely used adapter. The acquisition does not require reproducing training. No new adapter or mapper training is launched by this acquisition step. Thinking remains disabled for subsequent inference.

Math SFT acquisition revealed all LoRA B matrices are zero, so that upload is unusable as an adapted target and is quarantined. Replace with `witcheer/qwen3-4b-gsm8k-grpo`, revision `f52e1ed1b3accd404d37a9621db0536dd99bdfc5`, ordinary rank32/alpha32 LoRA, published GSM8K dataset and source https://github.com/notwitcheer/llm-bench-rig . Config names the Unsloth 4-bit Qwen3-4B derivative, not an exact pinned BF16 checkpoint; loading on our BF16 base is a declared deployment change. Downloading a finished GRPO adapter does not run RL training.

Replacement acquisition complete locally: 264,312,554 upstream bytes; 504 tensors pass structural/finite checks, nonzero B matrices confirmed. No inference or quality conclusion yet. Preserve the failed zero-weight upload locally but exclude it from remote transfer.


## GSM8K LoRA mapper pilot launched

Selected standard rank32 `witcheer/qwen3-4b-gsm8k-grpo`. Pinned source prompt and dataset are in `experiments/dflash_lora_pilot_20260906/setup/math_contract.json`. Use 4096 unique GSM8K train examples, 128 disjoint GSM8K test examples, no thinking, 4096 generated-token training cap, 2048 evaluation cap. Train five 2560-to-2560 added linear maps with frozen original drafter/fusion normalization and per-layer plus fused relative MSE. Identity initialization is the declared same-width change. Final checkpoint after3 epochs, no dev selection. Persist shared rollout IDs and 25% matched hidden features for both base and adapted4B targets. Fold maps into native DFlash fusion for serving.

Full training controller: `run_math_train.py`; stage1 job28228 generates the4096 rollouts. It proceeds to paired feature capture and corrected `math_pipeline_r2.py` training. Up to4 assistant GPUs, enforced by `controller_r1.py` and `sweep_r3.py`.

Runtime and capture checks passed. A loss-scale counter bug in the eight-example r1 trainer was detected and corrected before full training; its zero-update mapper remains quarantined. Corrected probe2 has positive losses, actual parameter updates, passing folded-export check and successful native-vLLM inference.

Full128-prompt evaluation is held pending numerical-output investigation: on8 test examples AR/native differed on5 token sequences and1 final answer. Independent speculative argmax verification passed; identical-prefix probes also show differing numerical target logits. No bitwise-equivalence or unchanged-accuracy claim. Bounded vLLM batch-invariance probes run alongside training; the existing full-evaluation launcher has not been released. Preserve every raw output and report task/sequence disagreements rather than silently discarding them. No full ablation sweep is launched.

### Four-GPU execution correction
User requested full use of four GPUs. Stopped the single-worker controller and cancelled generation job28228 after preserving completed atomic32-example shards. `run_math_four.py` resumes the same run with four disjoint generation workers, then four capture workers (two base, two adapted). No saved rollout is regenerated; only an interrupted unsaved batch can repeat. `math_pipeline_r3.py` changes shard ownership only; the original training math remains fixed. Index assembly checks4096 unique expected group IDs after all workers finish. GPU ceiling remains four across all assistant reservations.

### LoRA runtime investigation update
Full mapper training and paired persisted features are complete and unaffected by the speculative-runtime failure. Loaded target tensors, including LoRA buffers, match exactly across AR/native/mapped. Found an unsafe stock-vLLM sharing path: target LoRA embedding wrapper reused by plain DFlash drafter with incompatible token metadata. Project-local `lora_draft_sharing.py` shares only frozen weights and fixes the observed CUDA illegal access; opsd packages remain unchanged. Native and mapped safe graph checks completed, with 2,799 emitted tokens passing an independent greedy verification audit. Sequence differences remain, including in a no-LoRA control. Exact equivalence is not established; full128 evaluation remains gated while matched eager/graph comparison runs. Raw diagnostic outputs and audit are under `validation/`; no diagnostic timing is a paper speedup.

Matched eager follow-up completed: all eight prompts across two repeats (16/16 sequences) match AR exactly for both native and mapped drafting. AR compiled/graph execution differs from AR eager on4/8 prompts, reproducibly. This isolates an execution-configuration contribution in this sample; it does not establish global equivalence. Testing CompilationMode.NONE with full CUDA graphs to retain graph acceleration without Inductor transformations.

The no-compile CUDA-graph test matches the eager reference16/16 for AR/native/mapped. FlashAttention resolves requested FULL to FULL_DECODE_ONLY, confirmed by capture logs. Release full128 benchmark through `run_safe_full.py` with this common setting, batch invariance, synchronous scheduling,2048-token cap and no thinking. Four GPUs: two disjoint64-prompt AR workers, native128, mapped128. No audit instrumentation in timings. Full outputs still require comparison and manual disagreement review; small-sample equality is not a global guarantee.

### Historical8B exact-output audit
Raw best-mapper/native8 comparison from the reduced sweep has only25/128 exact output sequences, not128/128. Native8/AR8 matches24/128, mapper/AR8 matches30/128. Preserve measured1.107407× wall and1.058405× throughput ratios as historical observations, but suspend the identical-output/unchanged-quality superiority claim. Different lengths (121,928 vs127,573tokens) confound wall comparisons. Before relying on these results, re-evaluate native8 and best mapper with a common numerically validated runtime and audit output disagreements. This audit itself launches no GPU jobs. Details: `experiments/dflash_ablation_20260906_r2/results/exact_token_audit.json`.

### User priority: repair historical8B token equivalence
LoRA evaluation jobs28332–28335 cancelled on user request; preserve partial outputs and do not resume. Current task: existing best context-only16384-example mapper versus native8 on all128 original prompts. First compare AR/native/mapped and eager AR on8 prompts, using batch invariance and no torch.compile with CUDA decode graphs. Then evaluate native8 and mapper on128 at2048-token cap with four disjoint workers total. No retraining or token forcing; keep historical outputs untouched. New source: `experiments/dflash_ablation_20260906_r2/benchmark_equivalence_r1.py`, launcher `run_equivalence.py`.

8-prompt check passed: mapped/native8/AR8/eager AR8 all emit identical2,012 token arrays. Full128 jobs28349–28352 now evaluate native8 and unchanged best mapper in four disjoint workers. Contract and source hashes: `experiments/dflash_ablation_20260906_r2/setup/equivalence_contract.json`. Completion requires strict128/128 token equality; no approximate or normalized match.

### Historical8B runtime correction complete
All128 native8/best-mapper outputs now agree exactly,124,899 tokens per pipeline at2048-token cap. Existing mapper checkpoint unchanged; no torch.compile, batch invariance, synchronous scheduling and CUDA decode graphs. Fresh speedup1.026599× versus native8. Full jobs28349–28352 completed (maximum wall7m49s). Raw outputs, configs and strict audit are retained under `experiments/dflash_ablation_20260906_r2/measurements/equivalence_full/` and `results/equivalence_full.json`. Historical1.107× superiority claim superseded; other variants still need their own controlled re-evaluation. LoRA evaluation remains stopped on user instruction.

### Fresh full AR8 reference requested
Run AR8 on all128 original prompts at2048-token cap in four disjoint32-prompt workers. Same corrected numerical/runtime settings as the completed native8 and mapper evaluations. `benchmark_equivalence_r2.py` only expands worker-index validation; target inference and sampling are unchanged. Final report must verify all three full token arrays agree per prompt and compute AR/native, AR/mapper and native/mapper ratios from fresh recorded request times. LoRA remains stopped.

### Corrected full three-way result (2026-09-07)
Fresh AR8 jobs28360–28363 finished. AR8/native8/best mapper all match exactly on128/128 original prompts and124,899 tokens each, including matching finish reasons (104 EOS/stop,24 length caps). At2048-token cap under the common corrected vLLM runtime, native8 is6.221906× and mapper6.387399× faster than AR8 by summed request wall time. Mapper/native ratio1.026599×. Rates26.234/163.228/167.569 tokens/s for AR/native/mapper. Full source hashes, raw outputs, timing/config checks and paired-prompt intervals: `experiments/dflash_ablation_20260906_r2/results/equivalence_three_way.json`. One measurement per prompt on separate L40S GPUs; no repeated-run significance claim. LoRA remains stopped.

### LoRA evaluation resumed (2026-09-07)
User requested resume. Full training remains complete; rollouts, paired features and checkpoint reused. Original training rollouts have not been regenerated or claimed token-identical across different models. Corrected-runtime partial evaluation retained93 mapped,92 native and47 AR outputs; all47 common prompts match exactly. Resume missing35 mapped,36 native and81 AR outputs on four GPUs using `run_safe_resume.py`. Same128 GSM8K prompts and2048-token cap. Final report requires all three output arrays to be compared; full agreement not yet asserted.

### LoRA pilot complete (2026-09-07)
Resumed evaluations complete: all128 AR/original-drafter/mapped-drafter outputs agree exactly,17,128 tokens each, all finish before2048-token cap. Original drafter3.773299× versus AR; mapper3.768352×; mapper/original ratio0.998689×. No measured mapper benefit for this adapter; original frozen drafter already transfers well. No new training was run. Training rollouts/features/checkpoint retained. Final log: `experiment_logs/2026-09-07_dflash_lora_pilot.md`; raw metrics/audit: `experiments/dflash_lora_pilot_20260906/results/lora_final.json`. Larger LoRA ablation not launched.

### Required reporting: acceptance length (user instruction,2026-09-07)
Every future speculative decoding result must report mean acceptance length alongside speedup. Use the installed vLLM convention:1 + sum(accepted draft tokens)/sum(speculative verification steps), pooled across measured prompts/workers; also retain the draft-only mean and raw step/accepted/proposed counters. Exclude warmup and discarded compilation retries. Do not average per-prompt means to estimate the pooled step-weighted mean. EOS/cap clipping means this metric can differ slightly from retained output tokens per step. Corrected128-prompt8B results: native7.274107, mapper7.078326. Completed LoRA counters are unavailable; explicitly mark missing instead of estimating. For future LoRA evaluation use `benchmark_safe_r3.py` with a fresh `--results-tag`, shared `experiments/acceptance_metrics.py`, and statistics enabled; old benchmark revisions remain immutable. Counter helper checks passed locally; include counter-availability checks in the next bounded runtime check before scale. No new GPU run was launched for this reporting update.

## Authorized next diagnostic: token objective versus feature regression (2026-09-07)

Run family: `experiments/dflash_lora_objective_20260907/`. Keep the existing Qwen3-4B + GSM8K LoRA target, 4,096 saved training rollouts, and 128 saved evaluation prompts. Reuse original-drafter and MSE-mapper controls from the completed acceptance rerun. Train two variants from the original frozen drafter: identity-initialized five-map interface (32.768M trainable parameters), and rank112 LoRA on all seven attention/MLP projections of all five drafter layers (32.113M trainable parameters). Frozen target, embeddings/head, and all other drafter parameters.

Both new variants use the unmodified SpecForge DFlash block construction, context mask and hard-token CE at revision `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`. Block size16, eight uniformly sampled valid anchors per example, no position loss decay; three epochs, final checkpoint, identical example/anchor budgets and optimizer settings. Full-vocabulary objective is chunked to bound memory. No claim of official paper reproduction. Dense adapted-target features are captured once on saved rollout IDs with native vLLM kernels; original25% paired caches remain intact. No new decoding for training.

Use two GPUs per training variant (four assistant GPUs total), and four independent single-GPU evaluation workers. Training timing and full Slurm GPU-job costs must be reported separately. Evaluate greedy nonthinking at2048-token cap; native vLLM, batch invariance, no torch.compile, synchronous scheduling, CUDA decode graphs. Preserve the original LoRA wrapper-sharing fix, count average acceptance length, and require all128 outputs to agree with the saved target AR output IDs before reporting. No new AR run.

Preflight evidence is JSON inside the run family; no preflight experiment log. Conduct input/label/masking/gradient/export checks and small vLLM exact-token checks before full training/evaluation. If objective-trained interface fails while drafter LoRA succeeds, treat that as evidence of interface capacity limitations rather than selecting another target adapter.

### Objective diagnostic completed (2026-09-07)

Both new variants match saved target AR tokens and finish reasons on all128 prompts,17,128 tokens each. Original/MSE-mapper/token-CE-mapper/draft-LoRA mean acceptance lengths are4.360518/4.344217/5.644811/5.680823. CE mapper gives1.273266× speedup over the original drafter; draft LoRA gives1.284655×. Ratios against reused AR are4.790674× and4.833523×. The mapper backbone remains frozen; the maps are folded into the original fusion layer for native-vLLM serving.

Training took200.402s and224.801s on two GPUs each, concurrently. Dense adapted-only cache:23.84GB on existing saved rollouts. Released capture/train/eval pipeline:10m34s and0.5458GPU-hours; including implementation-check jobs:0.6797GPU-hours, four-GPU maximum. All jobs complete. Full log: `experiment_logs/2026-09-07_dflash_lora_objective.md`.

This establishes that token-trained maps can improve acceptance on the current adapted target. It does not isolate LoRA-specific benefit from GSM8K domain adaptation, and the prior MSE fit differs in sampling/optimizer settings as well as loss. A matched unadapted-target domain-adaptation control is the next discriminating study, not yet launched. Do not infer a meaningful difference from the approximately0.9% single-measurement gap between CE mapper and draft LoRA.

### Authorized LoRA low-rank analysis (2026-09-07)

User authorized continued LoRA research, starting with low-rank analysis. New family `experiments/dflash_lora_rank_20260907/`: fusion-only LoRA ranks56/112/224 versus drafter-block LoRA ranks3/6/12, exactly matched at860,160/1,720,320/3,440,640 parameters, plus full fusion training (32,768,000 parameters). The rank grid prioritizes exact parameter matching over power-of-two ranks; exports are merged, so runtime does not execute rank-specific adapter kernels. Same original checkpoint, target, cached4096 rollouts/dense features, eight anchors, upstream token-CE, three epochs, final checkpoint, LR1e-4 and alpha/rank1. No new generation or capture for this initial comparison.

Use two GPUs per fit and at most four assistant GPUs overall. Each variant receives a representative numerical/masking/gradient/export/boundary check before training and final-checkpoint8-prompt token check before128-prompt evaluation. Preserve every raw output and report disagreements before drawing speed conclusions. Follow-up priorities are repeatability, fresh held-out evaluation and the base-target/domain-adaptation control; specific follow-up configurations depend on the first rank results. Paper-worthiness is an open question, not a criterion for selectively discarding negative results.


### LoRA rank study completed (2026-09-07)

Completed the seven-config rank curve, direction/compression controls, fresh 128-prompt base/adapted-target comparisons, and seeds 42/43/44. The rank-2 compressed fusion stores 30,720 FP32 factor parameters (123,024 bytes) and achieves 1.195–1.200x the original drafter's speed across three seeds on the fresh set. It comes from a rank-56 fit with 860,160 trainable parameters; initial fitting took 180 seconds on two GPUs. This is post-training compression, not direct rank-2 training.

On the fresh set at seed 42, acceptance is 4.477 for the original drafter, 5.465 for fusion rank 56, and 5.460 after rank-2 compression. Removing the leading two update directions gives 4.492 and 0.998x speedup. A compressed drafter-wide LoRA control has 286,720 factor parameters, 5.456 acceptance and 1.207x speedup. Thus the fusion factors are 9.3x smaller than that tested compressed control, with comparable acceptance; all timing measurements use merged checkpoints.

The same trained fusion improves the base target without LoRA by 1.193x. The present evidence supports workload calibration rather than an isolated LoRA-repair mechanism. Low rank and DFlash drafter LoRA already have prior art; the next decisive research work is broader workload/adapter coverage, stronger domain-versus-target controls, and measured shared-drafter deployment economics.

All 3,584 prompt comparisons across 28 scientific pipelines match AR token IDs and finish reasons exactly. The study used 3.87 actual GPU-hours, with an independently verified maximum of four simultaneous assistant GPUs. All final models, compact factors, original rollouts and feature caches are preserved. See `experiment_logs/2026-09-07_dflash_lora_rank.md` and `experiments/dflash_lora_rank_20260907/results/summary.json` for the complete record.


### 2026-09-08: decisive LoRA follow-up resumed

Active family: `experiments/dflash_lora_decisive_20260907`. Three training/causality/merge checks passed; all six base/adapted speculative probes match8/8 AR outputs. Direct rank2 adapted-target fit and4096 matched-question base-target rollout/capture/training are launched under the four-GPU aggregate cap. New full128 evaluation is gated on eight-prompt exact-token checks. Prior matching controls are reused and marked as such. A pinned ordinary subtitle LoRA and public training dataset were acquired locally and transferred to node12; independent OPUS-100 batch-translation evaluation is explicitly different from its author's unavailable36scene evaluation. Four bounded subtitle AR/native probes follow math completion; further subtitle scaling requires manual review. No new target LoRA training or RL is involved.


### Two-workload interface adaptation — 2026-09-08

Authorized follow-up under `experiments/dflash_workload_transfer_20260908/`. Subtitle fusion-r56 and body-r3 fits use1536 published examples, same upstream CE/8anchors/3epochs/effectivebatch8; compress raw fusion update to rank2. Cross-evaluate original, math/subtitle fusion/body/compressed adapters on both workloads with their own targets; shared-base-target controls compare original and both fusion adapters on both workloads. Twenty speculative128-prompt pipelines plus two subtitle AR controls, with smaller exact-token gates first. Native vLLM per-position acceptance counters supply survival curves without kernel instrumentation. Independent OPUS batches and formatting-only diagnostics are declared deviations from the unavailable author evaluation. Initial rollout/forced-cap probes are jobs29112/29113, queued for node12 resources. Full training is not yet released.


### Node07 migration

User authorized another node with identical GPUs. Cancelled queued node12 probes29112/29113 before replacement; zero GPU-runtime charge. Selectively transferred13,533,874,291 bytes in724 files to `/tmp/yashas.kotre/spec_decode` on node07 and independently verified every SHA-256. Node12 originals retained. New `*_node07.py` controllers target node07 and fresh AR controls there; new GPU probes assert NVIDIA L40S before loading models. Four-GPU aggregate cap remains unchanged.


### Node07 full workload study released

All five eight-prompt implementation probes (40 outputs) match their matching AR token IDs and finish reasons exactly. Both training variants pass the upstream-mask, causality, gradient/freeze, boundary and merged-export checks; native per-position counters reconcile with total accepted tokens. Manual rollout review is recorded in the family validation JSON, with no translation-quality claim. Full collection launched as jobs29207–29210, four single-GPU workers. The controller automatically sequences capture, data audit, two two-GPU fits, rank2 compression, four fresh node07 AR controls, and twenty speculative pipelines with8-prompt then128-prompt exact-output gates. This supersedes the earlier two-AR-control count. Monitoring continues without requiring user check requests.


### Node06 final evaluation after node07 contention

Training completed on node07: fusion69.68s, body85.27s, both576steps; rank2 retains99.9846% squared update norm. All160 trained-model check outputs matched AR. Four full math pipelines on node07 also match128/128, but resource contention interrupted the remaining scheduling. Preserve all node07 measurements and cancelled-job partials; their costs remain charged. Selectively copied15.99GB/724files to node06 with complete hash verification. Job29287 uses one four-GPU allocation, first checking AR/native on the new L40S hardware then freshly evaluating all four controls and20speculative pipelines in `node06full_*` outputs. No retraining. Local monitoring continues through final analysis.


### Workload transfer completed

All20 final node06 speculative pipelines match128/128 AR token sequences and finish reasons (2,560 comparisons). Math fusion/body/compressed-r2 give1.208×/1.221×/1.209× native speed. Subtitle fusion/body/compressed-r2 give1.008×/1.006×/1.006×: no material second-workload gain. The subtitle target improves the declared formatting diagnostic56/128 versus6/128, not a verified translation-quality score. Rank2 retains99.9846% subtitle-update energy despite negligible speed benefit. Total family actualGPU-hours4.5267; roundedcharge4.9833. Final GPU allocation29287 completed; no active assistant reservations remain. Full methods, tables, limitations, acceptance curves and costs are in `experiment_logs/2026-09-08_dflash_workload_transfer.md`. No follow-up sweep launched.


### KiCad-LoRA mapping completed — 2026-09-08

The deployment target remains Qwen3-4B with the KiCad LoRA active in every call. Trained fusion rank56 on 4,096 task-specific target rollouts (4,096-token training cap), three epochs of token CE, final checkpoint; compressed the resulting update to rank2. Evaluated the original/rank56/rank2 drafter and the same LoRA-target AR on 128 prompts with an 8,192-token evaluation cap. Every speculative output and finish reason agrees exactly with AR. Rank56/rank2 achieve 1.2660×/1.2346× original-drafter speed (7.0470×/6.8720× AR), with acceptance lengths 7.5048/7.3211 versus 5.9526. Training took 636.9 seconds on two GPUs; total study allocation 13.1144 GPU-hours. Complete recipe and metrics: `experiment_logs/2026-09-08_dflash_kicad_mapping.md`. Jobs are complete; no further experiment is launched.


### Current scope — 2026-09-09

MoE is explicitly on hold until a coding target LoRA has been tested. No new subtitle or fusion-mechanism work. Compact five-map replacement sweeps are pruned after completed math comparisons; full-map and KiCad drafter-wide results remain in the architecture report. Active coding family: `experiments/dflash_coding_lora_20260908`, RustMentor LoRA on the original Qwen3-4B target in every generation/capture/evaluation call. Pinned Strandset Rust data, 4,096 mapper-training examples, 128 evaluation prompts, response caps 4,096/2,048, residual fusion-r56 and compressed-r2. Four-GPU aggregate cap; exact-target output gates before full speculative evaluation. No functional-code accuracy claim or author-training replication claim.


### Coding-LoRA test complete — 2026-09-09

RustMentor target remains active in every pipeline. All three speculative configurations match the same AR outputs and finish reasons on128/128 prompts. Original/fusion-r56/compressed-r2 acceptance lengths2.5150/2.5669/2.5682; mapper speed versus original1.0214×/1.0225×, a small benefit. Fit229.49seconds on2GPUs; total3.8742actualGPU-hours.4,096 rollouts and93.05GB dense features persist onnode06; learned artifacts and raw rollouts backed up locally with SHA checks. Full report `experiment_logs/2026-09-09_dflash_coding_lora.md`. All jobs finished, maximum observed concurrency4GPUs. MoE remains explicitly on hold; no new experiment launched.


### Coding architecture follow-up authorized — 2026-09-09

MoE is on hold again per latest user steering. Test drafter-wide LoRA r3/r12, fusion LoRA r224 and full fusion on the same4096 RustMentor cached training examples and128 evaluation prompts. Keep target LoRA, token CE, final checkpoint and decoding fixed; reuse matching AR/native controls. Bounded training/export/exactness gates precede scale. Desired gain10% is not guaranteed; report all final variants, including negative outcomes.


### Coding architecture follow-up complete — 2026-09-09

Five alternatives tested with unchanged RustMentor target,4096 cached training examples,128 held-out prompts and2048 evaluation cap. Speed/original: body-r3 1.0353×, body-r12 1.0536×, fusion-r224 1.0283×, full-fusion1.0541×, five full maps1.0662×. Every new configuration matches128/128 AR token IDs and termination. Best result remains below10%; no hidden selection or benchmark change. All checkpoints backed up; no GPU jobs remain. Incremental2.7878actualGPU-hours, observed peak3GPUs under cap4. Full methods/results: `experiment_logs/2026-09-09_dflash_coding_architectures.md`. MoE stays held.

### MoE deployment authorized — 2026-09-09

Latest user instruction supersedes the hold. Execute math+KiCad and math+KiCad+Rust residual fusion-r56 mixtures: fresh experts+router versus fresh router/frozen fitted experts. No body LoRA. Fresh matched shared-engine native and direct target-ID selection controls; existing matching-target AR outputs are correctness references, with bounded fresh AR switching validation. Every generation uses the requested target LoRA. Family `experiments/dflash_moe_deployment_20260909`; 4GPU aggregate cap, cached training data, complete pre-scale validation and128 evaluation prompts per domain. Main speed comparisons use fresh shared-engine native controls; any AR multiplier using inherited timing must be explicitly labeled.


## Authorized AUF follow-up — 2026-09-11

Proceed with practical whole-draft-body LoRA as an AUF baseline (rank16/alpha32 q/k/v/o/gate/up/down; no parameter matching), keeping final mapper training cohorts/budgets fixed. The mapper remains the contribution. Independently probe the final individual and pooled AUF mappers with train-only mean/residual/SVD/random interventions and identical-prefix failure/survival readouts. Evaluate existing mapper checkpoints freshly alongside native and body LoRA on the unchanged128 prompts/domain, active target LoRAs and existing caps. Defer theory until empirical results are available; exclude EDA. Code, staged gates and dependency jobs: `experiments/dflash_auf_followup_20260911/`; current status in `todo.md`.
