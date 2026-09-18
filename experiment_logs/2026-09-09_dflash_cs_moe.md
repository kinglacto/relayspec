# Math + KiCad + CS: fusion MoE with two resident target engines

This study replaces Rust with the requested CS model while keeping the
rank56 residual-fusion expert architecture. It compares joint expert/router
training against fresh router-only training over independently fitted experts.
All1,536 measured speculative requests match their active target AR token IDs
and finish reasons. The earlier math/KiCad/Rust shared-base study is separate.

## Targets and deployment

Math target: Qwen/Qwen3-4B revision
`1cfa9a7208912126459214e8b04321603b3df60c` with
`witcheer/qwen3-4b-gsm8k-grpo` revision
`f52e1ed1b3accd404d37a9621db0536dd99bdfc5`.
KiCad target: the same base with `AbijahKaj/qwen3-4b-kicad-netlist`, revision
`ba1878e0777bf02c22bcef1c3e9b79095181d455`.
CS target: the complete `Irfanuruchi/Qwen3-4B-Computer-Science-AWQ`, revision
`613137616b91b93523bfea3ce03e962952e78f69`, using its actual compressed-tensors
asymmetric INT4 group128 weights and BF16 activations. It is not a loadable
LoRA; no approximate target adapter is extracted or substituted.
Frozen drafter: `z-lab/Qwen3-4B-DFlash-b16`, revision
`b74e3a329c4d963783143b1e970d95b002be72bd`.

Each one-GPU worker hosts **two persistent vLLM engines**: a shared BF16 base
with the two math/KiCad target LoRAs, and the full CS INT4 target. Each
speculative engine has one DFlash copy and the same three-expert bank. This
uses two target engines and two drafter copies, not one shared base/drafter
across all three targets. Each engine receives0.4 of physical GPU memory.
The CS embedding/tied head was checked exactly equal to the original base
tensors; this permits the shared training head, without replacing CS target
transformer weights. Every math/KiCad request has its target LoRA active.

The parent alternates math, KiCad, CS with one outstanding request across
both engines. Known target identity selects the correct target engine and
target LoRA; the learned router only changes the draft fusion computation.
No learned router chooses or modifies the deployed target. This study does
not demonstrate heterogeneous simultaneous batching or sparse expert compute.

## Data and fitting

Each domain supplies4,096 previously generated target trajectories capped
at4,096 response tokens, with all five BF16 target features persisted at
every position. Math uses the existing GSM8K trajectory cache in
`dflash_lora_objective_20260907`; KiCad uses
`dflash_kicad_mapping_20260908`; CS uses `dflash_cs_awq_20260909`.
Source indices, exact prompts, revisions, and split contracts remain in those
families. No new target rollouts are generated for MoE fitting.

Math source: openai/gsm8k revision
`740312add88f781978c0658806c59bc2815b9866`.
KiCad source: AbijahKaj/kicad-netlist-sft-dataset revision
`52ce8608c3c0fd2f1b6b68e93b8784b88bc92373`, direct prompts using the author's
formatter/split. CS source: agentica-org/DeepCoder-Preview-Dataset,
primeintellect revision `177913a7bd43791646ef6a43645caa3c871ab3db`, shards2/3,
verbatim coding problems, exact-prompt deduplication and seed20260909 split.
CS malformed missing-statement/image records are excluded as unresolved.
None of these experiments establishes new target task-quality gains.

Let h concatenate five2560-wide target features (layers1,9,17,25,33;
vLLM boundaries2,10,18,26,34). Each expert is a rank56 residual on frozen
fusion $F_0$, with alpha=56, scale alpha/r=1, and dropout0:

$$
h\in\mathbb R^{12800},\quad F_0\in\mathbb R^{2560\times12800},\quad
A_e\in\mathbb R^{56\times12800},\quad B_e\in\mathbb R^{2560\times56}.
$$

$$
z=h/\sqrt{\operatorname{mean}(h^2)+10^{-6}},\quad
p_e(h,d)=\operatorname{softmax}_e(Gz+b_d),\quad
c=\operatorname{RMSNorm}_0\left(F_0h+\sum_{e=1}^{3}p_e(h,d)B_eA_eh\right).
$$

G is3×12800; b is3×3 indexed by known target ID. All three experts are
evaluated: this is a dense soft mixture (top-k=all), a declared custom
adaptation of the previous MixLoRA-inspired implementation, not official
MixLoRA or a sparse-compute method. Native fusion normalization is unchanged.

Conditions:

- **Native:** frozen original drafter fusion, no adaptation.
- **Select:** use the fitted expert for the known target ID; fold its BA
  into a fixed-address BF16 fusion matrix on domain changes. A preallocated
  FP32 workspace avoids allocation in the switch path. CS's separate engine
  remains on its CS expert between requests.
- **Router:** reuse/freeze fitted domain experts; train only G and b from
  scratch. Experts originate from each standalone rank56 fit; source hashes
  are in `setup/bank_provenance.json`.
- **Scratch:** fresh Kaiming A and zero B for every expert; train all experts,
  G, and b jointly. This is not initialization from the fitted experts.

Both learned conditions start $G=0$ and b with diagonal+2/off-diagonal−2.
All target parameters, drafter blocks, embedding/head and native RMSNorm are
frozen. There is no drafter-body LoRA. Serving uses BF16 expert factors and
FP32 router/mixture accumulation; the GPU target selector is updated in place
so captured graphs observe changes. Direct selection instead uses merged BF16.

Training uses unchanged SpecForge `OnlineDFlashModel`, revision
`953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`. Eight sampled response anchors
per example, block16, mask151669,15 predicted slots per anchor. Only target
context strictly before the anchor is visible; draft slots attend within
their own block bidirectionally, with different blocks isolated. Clean
anchors, padding and invalid labels are excluded. The hard target-token CE is

$$
\mathcal L_{\rm micro}=-|S|^{-1}\sum_{(i,a,j)\in S}
\log p_\theta(x_{i,a+j}\mid x_{i,a},h_{i,<a},\text{masked draft block}),
\quad j=1,\ldots,15.
$$

No hidden MSE, soft-label KL, position decay, or balancing loss is added.
DDP/accumulation averages four normalized microbatch losses, rather than
globally weighting all their valid tokens together. Interleaved shuffled
domain shards give every domain4,096 examples per epoch, without resampling.
Two L40S GPUs per condition; microbatch2/GPU, accumulation2, global8,
three epochs/4,608 steps, seed42, final checkpoint, no dev selection.
AdamW lr1e-4, betas(0.9,0.999), epsilon1e-8, weight decay0, clipping1,
5% warmup/cosine decay, FP32 trainable parameters and BF16 autocast.

| Training condition | Trainable parameters | Steps | Seconds on2 GPUs | GPU-hours |
|---|---:|---:|---:|---:|
| router | 38,409 | 4608 | 1188.642 | 0.6604 |
| scratch | 2,618,889 | 4608 | 1191.731 | 0.6621 |

## Evaluation and results

128 prompts/domain: existing math evaluation manifest in
`dflash_workload_transfer_20260908/setup/math_eval.json`, existing KiCad
manifest, and the CS standalone manifest. Greedy temperature0, top-p1,
top-k−1, seed0, nonthinking released chat templates. Response caps are2,048
for math/CS and8,192 for KiCad; context limit16,384. Task tests/references
are not included in prompts or used as speculative acceptance verifiers.

vLLM0.28.0+cu129 on L40S, FLASH_ATTN, compilation0, FULL graphs requested
(actual FULL_DECODE_ONLY), batch invariance enabled, async scheduling and
prefix caching disabled. Four one-GPU workers partition indices i mod4;
each has two resident engines and runs its32 cycles sequentially. Tok/s is
output tokens divided by summed request latencies; the four workers parallelize
benchmark collection. All modes
use the same layout. Fitting ends before final timing starts.

The parent timer includes the RPC round trip, engine selection, fusion
routing/update, generation, and returned output serialization. Tokenization
and acceptance instrumentation are outside it. Warmup/setup and cold-JIT
requests are retained separately. Native/direct-selection controls therefore
pay the same two-engine dispatch costs as learned mixtures.

| Domain | Method | Output tok/s | vs native | vs select | $\tau$ | Draft acceptance |
|---|---|---:|---:|---:|---:|---:|
| traffic | native | 167.28 | 1.0000× | 0.7959× | 6.0595 | 33.730% |
| math | native | 119.51 | 1.0000× | 0.8336× | 4.4771 | 23.180% |
| kicad | native | 158.78 | 1.0000× | 0.7909× | 5.9526 | 33.018% |
| cs | native | 645.31 | 1.0000× | 0.9609× | 8.9293 | 52.862% |
| traffic | select | 210.17 | 1.2564× | 1.0000× | 7.5447 | 43.632% |
| math | select | 143.37 | 1.1996× | 1.0000× | 5.4650 | 29.767% |
| kicad | select | 200.77 | 1.2645× | 1.0000× | 7.5048 | 43.366% |
| cs | select | 671.60 | 1.0407× | 1.0000× | 9.2884 | 55.256% |
| traffic | router | 205.91 | 1.2309× | 0.9797× | 7.5404 | 43.603% |
| math | router | 141.07 | 1.1804× | 0.9840× | 5.4601 | 29.734% |
| kicad | router | 196.81 | 1.2395× | 0.9803× | 7.4979 | 43.319% |
| cs | router | 640.28 | 0.9922× | 0.9534× | 9.3317 | 55.545% |
| traffic | scratch | 214.91 | 1.2847× | 1.0225× | 7.8491 | 45.661% |
| math | scratch | 142.20 | 1.1898× | 0.9918× | 5.4872 | 29.915% |
| kicad | scratch | 205.88 | 1.2966× | 1.0255× | 7.8344 | 45.563% |
| cs | scratch | 648.51 | 1.0050× | 0.9656× | 9.4095 | 56.064% |

Full correctness uses the existing verified math/KiCad AR token references
and the fresh CS standalone AR outputs, checked against a bounded AR run in
this two-engine layout before scaling. Full AR decoding is not repeated.
JSON fields named `ar_reference` use inherited single-target timings and are
not claimed as matched two-engine deployment speedups. The table uses fresh
native and direct-selection controls under the identical resident-engine layout.

Speedups are ratios of summed request times on identical outputs. Traffic
contains128 cycles of all three domains and can be dominated by KiCad's
longer responses; per-domain rows are essential. $\tau$=1+$A/V$ includes the bonus
token; $A/V$ is accepted draft tokens per verification; $A/P$ is draft acceptance.
Raw A, P, V,15-position survival counts and cap counts are in
`results/metrics.csv` and `results/acceptance_survival.csv`.
Paired bootstrap intervals in JSON use10,000 resampled prompt-index cycles,
seed20260909. They represent prompt composition, not repeated-run timing noise.

| Method | Maximum summed torch allocated GiB across2 engines/worker | Summed setup/warmup seconds across4 workers |
|---|---:|---:|
| native | 33.401 | 307.12 |
| select | 33.502 | 277.44 |
| router | 33.406 | 272.09 |
| scratch | 33.406 | 280.47 |

Memory includes KV caches and graph state; it is **not weights-only memory**.
Two resident target/drafter copies are a real deployment cost. Whole family
allocation cost including bounded checks and fitting: **6.3906 GPU-hours**.
Standalone CS collection/fit cost is reported separately. The assistant cap
is four active/pending GPUs, enforced by the shared allocation ledger.

## Interpretation and limits

Direct selection improves combined traffic throughput by **1.2564×** over
native. Router-only reaches **0.9797× direct selection** (paired prompt
95% interval0.9790–0.9805); scratch training reaches **1.0225×**
(interval1.0199–1.0251). These intervals exclude repeated-run system noise.
Scratch's advantage is concentrated in KiCad:1.0255× direct selection,
versus0.9918× on math and0.9656× on CS. Thus this is a modest aggregate
improvement, not a general benefit from learned routing across domains.

CS illustrates why acceptance alone is insufficient: scratch raises $\tau$ from
9.2884 to9.4095 versus direct selection, but throughput falls from671.60 to
648.51 tok/s. Extra mixture computation exceeds the verification savings.
The strongest CS standalone result remains the merged single fusion expert.

On the fixed training diagnostic, router-only mean own-expert weights are
99.90% math,99.68% KiCad,83.34% CS; scratch gives99.81%,99.90%,54.61%.
CS mixes experts more, yet loses deployment speed. These few training
positions do not establish a causal explanation or held-out routing behavior.
Scratch also changes expert fitting; its KiCad gain is not proof that routing
itself is responsible. A matched jointly trained hard-selection control would
be needed to isolate that mechanism.

## Artifacts and remaining limitations

Direct expert selection already knows the target ID. A useful learned router
must improve on that control after its runtime costs, not merely beat native
DFlash. Scratch versus router-only also changes expert initialization and
optimization, so a scratch gain alone cannot be attributed to routing.
The CS target can emit repetitive or questionable code; token agreement is
not a task-quality result, and capped repetitions may inflate acceptance.
This mixed-precision, two-engine study is not an apples-to-apples replacement
for the earlier shared-BF16-base memory demonstration.

After fitting, `router_analysis.py` records weights on up to128 uniformly
spaced positions from the first row of four training shards/domain; this is
a fixed training diagnostic, not router generalization accuracy or checkpoint
selection. Its mean expert probabilities, argmax fractions and entropy are
retained in `modules/full/*/routing.json` and the result summary.

Code/artifacts: `experiments/dflash_cs_moe_20260909`. `mixture.py`, `train.py`, and
`prepare_bank.py` define experts, initialization and objective. `serve_separate.py`,
`deployment_runtime.py`, and `deployment_worker.py` implement serving and
timing. `setup/` pins recipes and source weights; `validation/` retains bounded
audits; `measurements/` retains every output/counter/timing. `collect.py`
requires all1,536 speculative requests to match AR before aggregating.
Learned parameters and complete exported mixture states are backed up locally
with hashes in `results/summary.json`; original dense features remain persisted
in their source families on node06. Final token agreement, resource usage and local/remote checkpoint hashes
are audited in the accompanying results files.
