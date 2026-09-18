# Completed experiments and reproduction controls

Final record for the completed September 12–13 study. All current L40S measurements are complete; the last job, **33729**, finished successfully after **3h 1m 37s**, with **384/384 requests and zero timed JIT events**. The record below supersedes old queue/status notes. Counts describe distinct experimental cells, not scheduler shards; reused cells are not new training runs.

Paper: [PDF](paper/main.pdf), [main LaTeX](paper/main.tex), [detailed appendix](paper/sweep_appendix.tex), [portable sources](paper/paper_sources.zip). The paper remains an expanded reading draft: final framing/page allocation belongs to the user. Machine-readable evidence, exact input hashes, model manifests and build audit are in [paper/data/sweep](paper/data/sweep).

## Experiment inventory

| Study | Completed coverage | Controls / changed variable | Results and detailed methods |
|---|---|---|---|
| 4B Transformers controls | 6: AR + native DFlash × 3 domains | Same active target LoRA, prompt cohort, precision and timing contract | [Transformers log](experiment_logs/2026-09-12_dflash_transformers_ablation.md); [raw table](experiments/dflash_transformers_20260912/results/rerun_table.json) |
| Architecture and objective ablation | **42**: 7 architectures × 2 losses × 3 domains | 4,096 examples, 32 anchors, one epoch; vary architecture/loss only | [ablation.md](ablation.md); [AUF log](experiment_logs/2026-09-12_dflash_transformers_ablation.md), [decay log](experiment_logs/2026-09-12_decay32.md), [joint-W log](experiment_logs/2026-09-12_jointw32.md) |
| Data / anchor scaling | **96**: 8 cells × 2 architectures × 2 losses × 3 domains | Independent one-epoch fits; selected data or anchor budget varies | [scaling.md](scaling.md); [scaling log](experiment_logs/2026-09-13_dflash_matched_scaling.md); [full-precision results and intervals](experiments/dflash_scaling_decay_20260913/results/paired_analysis.json) |
| 4B explicit-ID serving | **24**: AR/native/five-W/EAGLE × clients 1/4/8/16/32, plus separate 12-client reference | Fixed workload and mapper checkpoints; 32 engine capacity for concurrency sweep, 12 for reference | [mixture.md](mixture.md); [serving evidence](experiments/dflash_portable_deployment_20260913/results/comparison.json) |
| 4B learned target router | **4** methods at 12 clients | Same frozen router and routed target assignments for AR/native/five-W/EAGLE | [mixture.md](mixture.md); router accuracy and training below |
| 8B standalone | **10**: AR/native/five-W/EAGLE + EAGLE-companion AR × math/code | 8B target LoRAs and native 8B drafts; same per-domain prompts | [8B log](experiment_logs/2026-09-13_dflash_qwen8b.md); [standalone results](experiments/dflash_qwen8b_20260913/results/standalone.json) |
| 8B explicit-ID serving | **20**: 4 methods × clients 1/4/8/16/32 | Two-domain fixed workload, engine capacity 32 | [mixture.md](mixture.md), [8B log](experiment_logs/2026-09-13_dflash_qwen8b.md) |
| 8B learned target router | **4** methods at 12 clients | Frozen two-domain router and mapper banks | Same serving evidence and 8B log |
| EAGLE-3 standalone controls | **5 pairs**: 3 domains at 4B, 2 at 8B | Published draft, own matching AR companion; explicit backend/tree differences | [EAGLE log](experiment_logs/2026-09-13_dflash_eagle3.md); `experiments/dflash_ready_20260913/measurements/*eagle*full*.json` |
| Five-W mechanisms | **76 complete live GSM8K/NanoCoder measurements**, plus paired-feature geometry and gradient diagnostics | Canonical AUF mapper; change one intervention, preserve target LoRA | [mechanism log](experiment_logs/2026-09-13_dflash_fivew_mechanism.md); [raw probe summary](experiments/dflash_ready_20260913/results/probes.json), filtering out KiCad |

Serving totals **52 measurements** (28 at 4B, 24 at 8B). EAGLE's two 8B standalone pairs are already included in the ten 8B rows. The default 4,096 × 32 scaling cells reuse the architecture ablation rather than retraining them. Probe controls/repeats are included in the 76 count.

## Models, datasets and prompt controls

- **All deployment targets include the relevant target LoRA.** “Native” means that same specialized target with the unadapted pretrained drafter, not the bare base target. Base-target forwards occur only in offline paired-feature mechanism diagnostics.
- 4B: `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`; native Qwen3-4B DFlash, five 2,560-dimensional context streams. Published target adapters: `witcheer/qwen3-4b-gsm8k-grpo`, `AbijahKaj/qwen3-4b-kicad-netlist`, `usernamebetter/nanocoder-v1`.
- 8B: `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`; native `z-lab/Qwen3-8B-DFlash-b16`, revision `9b41424b7109f9c5413454f481b09a82b85333f4`. Context width is 4,096, not 2,560. Math target: `sumitdotml/lora-and-friends`, attention-only seed-0 step-3169, revision `6c91e19043bb9c784b7f982f488a134f043dd944`; coding target: `lovepon/Qwen3-8B-code_alpaca-lora`, revision `c0b5f6ed334666be14a09faf1d1363029ae13a76`. The math adapter was published as OpenMathSFT-trained; GSM8K is our workload label.
- **128 fixed held-out prompts per domain.** Architecture, objective and scaling variants reuse the identical domain cohort. These cohorts have been repeatedly inspected; they are training holdouts, not independent confirmation after model selection.
- GSM8K uses `openai/gsm8k`, revision `740312add88f781978c0658806c59bc2815b9866`, seed-42 selection, prompt-hash deduplication. Exact message: `Solve the math problem. Show brief reasoning, then end with '#### <answer>'.` followed by a blank line, `Problem: {q}`, newline, `Solution:`. See [data/prompt contract](experiment_logs/2026-09-07_dflash_lora_pilot.md).
- KiCad uses the pinned historical s-expression dataset, publisher-style rendering/filter/split reconstruction, direct non-tool prompts, 4,096 training and 128 validation examples without exact training-prompt overlap. See [KiCad data contract](experiment_logs/2026-09-08_dflash_kicad_mapping.md). This does not certify an independent target-quality test.
- NanoCoder uses `HuggingFaceH4/CodeAlpaca_20K`, revision `798c567f69c8f4b12fc191015e59ee34e9afe00d`, released prompts/splits, shuffle seed 20260909, prompt deduplication and a 3,072-token prompt limit. System: `You are NanoCoder, an expert Senior Full-Stack Engineer and debugging agent.` The user message is the released prompt verbatim. See [preparation code](experiments/dflash_nanocoder_20260909/prepare_data.py). The 8B coding persona is the generic `You are a helpful coding assistant.`
- Use saved chat messages and pinned tokenizer templates with **thinking disabled**, not newly paraphrased prompts. NanoCoder uses its adapter tokenizer. Adapter metadata, file hashes and exact export provenance: [asset manifest](experiments/dflash_transformers_20260912/assets/manifest.json), [8B configuration](experiments/dflash_ready_20260913/setup/qwen8b.json), [paper asset records](paper/data/sweep/assets.json).

## Common fitting recipe

| Control | Fixed setting |
|---|---|
| Default examples | 4,096 per domain |
| Response-generation cap | 4,096 tokens |
| Supervision | 32 requested sampled anchor blocks/example, bounded by available response positions |
| Block length | 16: one known anchor + up to 15 masked labels |
| Epochs / updates | 1 / 512 at the default size |
| Batch | 2 examples/GPU × 2 GPUs × accumulation 2 = global batch 8 |
| Optimizer | AdamW, LR `1e-4`, weight decay 0, gradient norm clip 1 |
| Schedule / seed | 5% warmup then cosine; seed 42 |
| Checkpoint | Final checkpoint, no dev-set selection |
| Target computation | Reuse persisted target-generated token IDs and target features; no target generation per optimizer update |
| Gradient path | Backpropagate through the drafter; update only the selected architecture parameters |
| Time accounting | Per-domain fitting wall time; GPU-hours use two training GPUs; historical rollout/extraction cost excluded |

Dense **feature caches are not dense loss supervision**. Distinct anchor blocks can overlap. The number of sampled blocks is bounded by response length; padding and known anchors do not contribute labels. AUF also masks labels dynamically after the first failure. Requested anchors × block size is not the number of unique supervised tokens. Dataset reference answers are not substituted for the specialized target's generated labels.

### Architectures

For native fusion blocks $F_i$, context $h_i$, and frozen RMSNorm $N$, native conditioning is $N(\sum_iF_ih_i)$.

| Architecture | Learned conditioning before normalization | Initialization | 4B trained parameters |
|---|---|---|---:|
| Five full W — selected | $\sum_iF_iW_ih_i$ | Each $W_i=I$ | 32,768,000 |
| Joint W | $FWh$, $h=[h_1;\ldots;h_5]$ | $W=I_{12800}$ | 163,840,000 |
| Full fusion residual | $(F+\Delta F)h$ | $\Delta F=0$ | 32,768,000 |
| Five BA, rank 28 | $\sum_iF_iB_iA_ih_i$ | Training PCA bases: $B_i=Q_i,A_i=Q_i^T$ | 716,800 |
| Five BA, rank 56 | Same | Same | 1,433,600 |
| Five BA, rank 128 | Same | Same | 3,276,800 |
| Draft-body LoRA r128 | Adapt q/k/v/o and gate/up/down in draft blocks; fusion frozen | Standard LoRA, alpha 256, dropout 0 | 36,700,160 |

Five-BA is **replacement**, not $I+BA$; effective scale is one. Its poor performance does not establish that identity-preserving residual low-rank adaptation fails. Five-W folds to $G=[F_1W_1,\ldots,F_5W_5]$, so inference has the native fusion shape and no additional sequential mapper multiplication. Body LoRA is merged for standalone evaluation. At 8B the selected five-W has **83,886,080** trained parameters.

### Exact objectives

Let $j=0$ be the known anchor; $m_{bj}$ masks anchor/padding, $q_{bj}$ is the draft distribution, and $y_{bj}$ is the target-generated token. Set $\ell_{bj}=-\log q_{bj}(y_{bj})$.

**Upstream decaying CE**, SpecForge revision `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`, decay constant 7:

$$v_{bj}=m_{bj}\exp[-\max(j-1,0)/7],\qquad L_{CE}=\frac{\sum_{b,j}v_{bj}\ell_{bj}}{\sum_{b,j}v_{bj}}.$$

**AUF**, strict-prefix support including the first failure:

$$c_{bj}=\mathbf1[\arg\max_vq_{bj}(v)=y_{bj}\ \lor\ m_{bj}=0],\qquad s_{bj}=\operatorname{stopgrad}\prod_{k<j}c_{bk},$$
$$L_{AUF}=\frac{\sum_{b,j}m_{bj}s_{bj}\ell_{bj}}{\sum_{b,j}m_{bj}s_{bj}}.$$

The first wrong label contributes; later labels in that block do not. The support mask receives no gradient. Reduction follows the implementation's microbatch/objective chunks and DDP/accumulation averaging, not one global dataset ratio. This is masked-block training, not causal next-word CE. AUF is credited to Spec-AUF in the paper; our implementation modifies the pinned DFlash objective. Code: [objectives.py](experiments/dflash_auf32_20260912/objectives.py).

## Inference engines and timing controls

| Control | Transformers standalone / probes | vLLM mixture / router | EAGLE standalone |
|---|---|---|---|
| Engine | Pinned DFlash `dflash_generate` 0.1.0 | vLLM 0.28, shared AsyncLLM engine | Pinned upstream EAGLE-3 |
| Versions | Torch 2.13.0+cu129, Transformers 5.16.1, PEFT 0.20.0 | Shared pinned Torch stack; resolved configs in raw measurements | Transformers 4.53.3, PEFT 0.15.2; separate AR companion |
| Hardware | One L40S per evaluator, one request at a time | One L40S per engine/workload | One L40S per evaluator |
| Precision / decoding | BF16, default SDPA; greedy, temperature 0, top-p 1, top-k 0, nonthinking | BF16, greedy/nonthinking; target LoRA active | BF16, greedy/nonthinking; target LoRA active |
| Draft configuration | AR block 1; DFlash block 16 | DFlash 15 speculative tokens; EAGLE 3 | Tree 60, depth 7, top-k 10 |
| Compilation / scheduling | Upstream Transformers generation; do not attribute vLLM flags to it | Compile mode 3, CUDA graphs, supported async scheduling, batch invariance disabled | Upstream custom-KV path |
| Timing | CUDA-synchronized generation; includes prefill/decode; excludes tokenization, load, warmup, writes | Loopback streaming HTTP; routing included; semaphore wait excluded; aggregate includes workload drain | Matching EAGLE/AR contract |
| Warmup | Two 64-token training requests per method | LoRA/prefill warmup; clear prefix caches; **zero timed JIT required** | Pinned runner warmup |

Response caps: **2,048 GSM8K, 8,192 KiCad, 2,048 NanoCoder; 2,048 for both 8B workloads**. One-request standalone evaluations use 128 prompts/domain. Multiple workers distribute prompts; this is not tensor parallel inference. Output agreement and output-length validity checks were explicitly waived for the final sweep. Timings do not establish empirical bitwise losslessness or task-quality improvements. EAGLE's own AR multiplier uses its companion environment; different tree/proposal budgets are disclosed, not called a matched algorithm-only comparison.

Primary metric:

$$\overline{TPS}=\frac1n\sum_i\frac{o_i}{t_i},\quad S=\overline{TPS}_{method}/\overline{TPS}_{reference},\quad gain=100(S-1).$$

Aggregate throughput is separately $\sum_i o_i/T_{workload}$. Acceptance length includes bonus tokens per verification step under each backend's counter convention. Record parameters, fit minutes/GPU-hours, mean TPS, speedups, acceptance, and available latency/TTFT/TPOT/memory. Reserved allocator memory is not peak memory. Paired confidence intervals use 2,000 prompt-bootstrap draws, seed 42; they do not quantify training-seed or hardware variability.

## Scaling controls

Five-W and body-r128, each with AUF and decaying CE:

- At 4,096 examples: anchors **8, 24, 32, 64, 128**.
- At 32 anchors: examples **4,096, 8,192, 12,288, 16,384**.
- Eight distinct cells after counting the intersection once. One independent epoch per cell; 512/1,024/1,536/2,048 updates by example budget.
- Compatible cached unique rows first, then repetition if needed: GSM8K scaling cache 4,096; KiCad 15,366; NanoCoder 18,016. Presentation budgets are not automatically unique-example counts.
- No new rollout decoding for this sweep; historical preparation excluded from marginal fit costs, not asserted free.
- Full tables include dominated and negative cells. This is two intersecting budget sweeps, not a full factorial grid or a demonstrated asymptotic scaling law.
- Original 96-cell results are final. Optional scaling **timing repeats** were stopped and are kept only in [incomplete.md](incomplete.md).

## Serving and router controls

Explicit workload: 384 requests at 4B (128/domain), 256 at 8B (128/domain), fixed order. Clients 1/4/8/16/32, capacity 32. The separate 12-client reference/router uses capacity 12. Preserve target LoRAs and mapper checkpoints across counts; no retraining per concurrency. Target identity selects both its target LoRA and corresponding folded fusion bank per request, with one shared target backbone and draft body.

“MoE/router” here means **request-level target selection**, not token-wise expert mixing. Train TF–IDF/logistic regression on prompt/domain labels; freeze it and reuse the same selected targets for all compared inference methods.

| Size | Router training prompts | Params | CPU fit seconds | Held-out routing | Confusion matrix |
|---|---:|---:|---:|---:|---|
| 4B | 12,288 | 98,307 | 0.889 | 383/384 = 99.74% | `[[128,0,0],[0,128,0],[1,0,127]]` |
| 8B | 8,192 | 27,615 | 3.233 | 255/256 = 99.61% | `[[128,0],[1,127]]` |

4B TF–IDF uses word 1–2 grams, up to 32,768 features; logistic C=1, L-BFGS. Router accuracy is domain classification, not answer accuracy. Original mapper fits: **2.66/5.32/2.76 minutes** for 4B GSM8K/KiCad/NanoCoder, **4.06/4.02 minutes** for 8B math/code, each on two GPUs. Folded BF16 bank payload: 196,608,000 bytes for three 4B banks; 335,544,320 for two 8B banks, excluding container/runtime overhead.

Final 4B single-client controls: AR **64.394 TPS**, native **270.206 TPS**, five-W **390.709 TPS**; native **4.196× AR**, mapper **6.067× AR**, **+44.60% vs native**. All final serving rows are now incorporated in the paper.

## Mechanistic controls and artifacts

Use the selected **five full W / AUF / 4,096 examples / 32 anchors / one epoch** checkpoints. Keep the specialized target fixed, including during mapper-bank swaps. Calibration uses 64 training examples × 16 positions = 1,024 positions, paired on identical token IDs through base/adapted targets; no fresh decoding. Exact provenance and all spectra/gradient records are in `experiments/dflash_ready_20260913/results/{math,nanocoder}_{geometry,gradient_analysis}.json`.

Completed live tests:

1. Native/full and algebraically equivalent folded exports.
2. Whole-map SVD ranks 1/2 versus identity-preserving $I+[W-I]_r$; higher calibrated correction ranks and NanoCoder 1,024/2,048 extensions.
3. Leave one of five streams native at a time.
4. RMSNorm native/full hook controls, radial-only and perpendicular correction; positive output rescaling.
5. Correction strength 0.5/1.5/2 and cross-domain mapper banks.
6. Fusion-output and paired target-shift subspace top/complement projections.
7. Reversed-order **mechanism-specific** rank/control timing repeats (distinct from stopped scaling repeats).
8. Offline singular spectra, principal angles/overlap/random controls, RMSNorm Jacobian approximation, correction/target-shift cosine and shuffled control.
9. Actual AUF-gradient update geometry: $\Delta G_i=-\eta F_iF_i^TH_i$ for unclipped SGD; compare direct-fusion versus W coordinates for one zero-moment AdamW step. This is not resumed training or proof of the cause of final checkpoint quality.

Latency retention is $(T_{native}-T_{probe})/(T_{native}-T_{full})$, using summed per-request times and paired intervals. Static probes fold into the normal dense fusion kernel: post-hoc low-rank tests do not demonstrate a low-rank runtime kernel speed advantage. All live results include TPS, native-relative gain, acceptance and retained reduction; offline-only quantities have no invented speedup. The 98% retention threshold was not robustly established by a single selected point.

Full detailed report: [five-W mechanism](experiment_logs/2026-09-13_dflash_fivew_mechanism.md). All KiCad mechanism measurements are excluded from the paper and preserved in [incomplete.md](incomplete.md), including partial cohorts.

## Reproduction entry points and retained history

- Architecture evaluation: [benchmark.py](experiments/dflash_transformers_20260912/benchmark.py); AUF training `experiments/dflash_auf32_20260912/`; matched CE `experiments/dflash_decay32_20260912/`; joint W `experiments/dflash_jointw32_20260912/`.
- Scaling: `experiments/dflash_scaling_decay_20260913/`; analysis/plots in the same family's results and root `scaling.md`.
- Serving: `experiments/dflash_peak_deployment_20260912/` and `experiments/dflash_portable_deployment_20260913/`; raw per-request records under `measurements/`.
- 8B training: `experiments/dflash_qwen8b_20260913/`; EAGLE and probe runners: `experiments/dflash_ready_20260913/`; mechanism implementation `experiments/dflash_fivew_probes_20260912/probes.py`.
- Paper build: `TECTONIC_BIN=/path/to/tectonic bash paper/build.sh`. This reads local measurements, regenerates tables/plots, compiles and audits; **no GPU launches**.
- Earlier exploratory studies remain in their existing logs, including [cross-size](experiment_logs/dflash_cross_size.md), [LoRA objectives](experiment_logs/2026-09-07_dflash_lora_objective.md), [rank](experiment_logs/2026-09-07_dflash_lora_rank.md), and [earlier deployment](experiment_logs/2026-09-09_dflash_moe_deployment.md). Their recipes/backends are historical and are not interchangeable denominators for the final tables.
- Superseded queue/infrastructure notes are archived in [documentation_archive/todo_before_completion_20260913.md](documentation_archive/todo_before_completion_20260913.md), not pending tasks.
- Stopped studies: [incomplete.md](incomplete.md), with partial/full measurements and resume pointers. A100/DGX Spark are deferred; bulk node06 backup stays paused. See [todo.md](todo.md) for the actual remaining work.
