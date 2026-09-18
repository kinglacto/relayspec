"""Write the final standalone report only after complete exact-token validation."""
from pathlib import Path
import json
R=Path(__file__).resolve().parent
def write_report():
 s=json.loads((R/'results/summary.json').read_text());assert s['standalone_complete']
 d=json.loads((R/'setup/data_contract.json').read_text());t=s['training'];out=[]
 for name,label in [('ar','AR'),('native','Native DFlash'),('fusion_r56','Fusion rank56')]:
  x=s['results'][name];tau=x['acceptance_length_including_bonus'];acc=x['acceptance_rate']
  out.append(f"| {label} | {x['tokens_per_second']:.2f} | {x['speedup_vs_ar']:.4f}× | {x['speedup_vs_native']:.4f}× | {tau:.4f} | {acc:.4%} | {x['seconds']:.3f} |" if tau is not None else f"| {label} | {x['tokens_per_second']:.2f} | 1× | — | — | — | {x['seconds']:.3f} |")
 budget=json.loads((R.parents[1]/'turing_budget.json').read_text());jobs=[x for x in budget['usage_records'] if x.get('family')==R.name]
 cost=sum(x['elapsed_seconds']*x['gpu_count']/3600 for x in jobs)
 strata=[]
 for finish in ['stop','length']:
  for name in ['native','fusion_r56']:
   x=s['results'][name]['finish_strata'].get(finish)
   if x:strata.append(f"| {finish} | {name} | {x['count']} | {x['speedup_vs_ar']:.4f}× | {x['speedup_vs_native']:.4f}× | {x['acceptance_length_including_bonus']:.4f} |")
 text=r'''# Computer-science INT4 target: standalone DFlash adaptation

This experiment compares the same frozen, fully fine-tuned and quantized CS
target under autoregressive decoding, original DFlash, and a fitted fusion
adapter. It does not substitute the Qwen base for the deployed target. All
256 speculative requests match target AR token IDs and finish reasons exactly.
The mixed-domain extension is a separate two-engine experiment because this
release is a full checkpoint, not an adapter loadable into the existing
shared-base math/KiCad/Rust engine. The earlier MoE study is complete separately.

## Model and workload

Target: `Irfanuruchi/Qwen3-4B-Computer-Science-AWQ`, revision
`613137616b91b93523bfea3ce03e962952e78f69`. Actual storage/loader format is
compressed-tensors packed W4A16, asymmetric INT4, group128, BF16 activations,
unquantized tied embedding/output head. Publisher SHA256SUMS were verified.
The author reports LoRA SFT on60,989 examples, but publishes merged weights;
we do not reconstruct an approximate target adapter. Quantization and domain
fine-tuning are jointly present, so effects cannot be attributed solely to
domain change. No independently verified target-quality gain is claimed.

Frozen drafter: `z-lab/Qwen3-4B-DFlash-b16`, revision
`b74e3a329c4d963783143b1e970d95b002be72bd`. Drafter blocks are unchanged.
Embedding/head weights come from the actual CS target and are frozen.

Mapper data: `agentica-org/DeepCoder-Preview-Dataset`, `primeintellect`,
revision `177913a7bd43791646ef6a43645caa3c871ab3db`, source train shards2
and3. Exact prompt deduplication precedes seed20260909 shuffling;128 prompts
are held out from mapper training, and4,096 remaining prompts train the
adapter. Length extremes are placed first for bounded checks. Prompt cap is
3,072 tokens without truncation. Missing problem statements and image assets
are excluded as unresolved inputs by the explicit structural rules in
`prepare_data.py`; they are never assigned wrong-answer labels. File hashes,
source indices, exclusions, and selected rows are persisted in `setup/`.

The source `problem` becomes one verbatim user message using the target's
released chat template with `enable_thinking=False`. Reference solutions and
tests are not supplied to the model. This is a declared mapper workload,
not reproduction of the author's unpublished target-training split or mix.
Target-training overlap is unknown; this is not a held-out coding-accuracy
evaluation. Source tasks include stdin/stdout and named-function contracts.

## Adaptation and loss

At every cached sequence position, concatenate the five target features
from layers[1,9,17,25,33] (vLLM boundary indices[2,10,18,26,34]):

\[
h_t=[h_t^{(1)};h_t^{(9)};h_t^{(17)};h_t^{(25)};h_t^{(33)}]\in\mathbb R^{12800}.
\]

Only a rank56 residual on the frozen fusion matrix is trained:

\[
c_t=\operatorname{RMSNorm}_0\left[(F_0+\tfrac{\alpha}{r}BA)h_t\right],
\quad F_0\in\mathbb R^{2560\times12800},\quad
A\in\mathbb R^{56\times12800},\quad B\in\mathbb R^{2560\times56},
\quad r=\alpha=56.
\]

There are860,160 trainable parameters. A uses fresh PEFT/Kaiming initialization,
B is zero initially; dropout0, no bias. Native RMSNorm, all drafter blocks,
target, embedding, and head remain frozen. This is fusion adaptation, not
drafter-body LoRA. Export merges the FP32 residual into F0 and stores BF16.

The actual INT4 target generates each training continuation greedily, capped
at4,096 new tokens. Every token's five BF16 hidden vectors, token IDs, prompt
boundary, finish reason, and source identity are persisted. Feature capture
is a second vLLM teacher-forced forward on those exact sequences; no further
autoregressive generation is required for retraining.

Training uses unchanged SpecForge `OnlineDFlashModel` at revision
`953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`: block size16, mask token151669,
eight response anchors sampled without replacement per example. Each clean
anchor precedes15 masked draft slots. Context visibility is strictly before
the anchor; attention is bidirectional within each draft block, and different
blocks are isolated. Padding, clean anchors, and invalid labels are excluded.
For the valid predicted positions S in one microbatch, the loss is

\[
\mathcal L_{\rm micro}=-\frac1{|S|}\sum_{(i,a,j)\in S}
\log p_{A,B}(x_{i,a+j}\mid x_{i,a},h_{i,<a},\text{masked block}),
\qquad j\in\{1,\ldots,15\}.
\]

Labels are hard tokens from the saved target continuation. There is no hidden
MSE, logit KL, teacher-soft-target loss, or position-decay weighting. DDP and
accumulation average four locally normalized microbatch losses per optimizer
step; this is not a single globally token-weighted loss across those batches.

Two L40S GPUs, microbatch2/GPU, accumulation2, global8, three epochs, seed42,
final checkpoint with no dev selection. AdamW lr1e-4, betas(0.9,0.999),
epsilon1e-8, weight decay0, gradient clipping1,5% linear warmup then cosine
decay. Trainable parameters FP32, BF16 autocast;1,536 optimizer steps.

## Evaluation and results

The same128 prompts and actual INT4 target are used for every row: greedy
temperature0, top-p1, top-k−1, seed0, thinking disabled,2,048-token response
cap,8,192 model context. vLLM0.28.0+cu129, L40S, BF16 drafter,
`VLLM_BATCH_INVARIANT=1`, prefix caching and async scheduling disabled,
FLASH_ATTN, compilation mode0, requested FULL graphs with actual
FULL_DECODE_ONLY. Each engine processes one outstanding request. This is
single-request latency throughput, not saturated aggregate serving throughput.

Setup/warmup are separate; the timed region encloses synchronized request
generation. JIT-triggering cold requests are retained separately and repeated
for the warm measurement. Acceptance snapshots and instrumentation RPCs are
outside the timed region. Final timing jobs do not overlap training.

| Method | Output tok/s | Speedup vs AR | vs native | Mean accepted length τ | Draft acceptance | Timed seconds |
|---|---:|---:|---:|---:|---:|---:|
'''+ '\n'.join(out)+f'''

With accepted draft tokens A, proposed draft tokens P, and verification
iterations V, draft acceptance is A/P; accepted draft tokens per iteration
is A/V; reported τ=1+A/V includes the target bonus token. Speedups are ratios
of total measured request times on identical outputs, not averages of
per-request ratios. Raw A/P/V and all15 position counters are retained in
the measurement files. Per-row caps: { {k:v['cap_count'] for k,v in s['results'].items()} }.

| Finish group | Method | Prompts | vs AR | vs native | τ |
|---|---|---:|---:|---:|---:|
{chr(10).join(strata)}

The fitted adapter's native-relative paired-prompt bootstrap95% interval is
{s['results']['fusion_r56']['paired_prompt_bootstrap_95']['native']}.
This uses10,000 resamples, seed20260909, and reflects prompt composition;
it does not measure repeated-run hardware/timing variability.

Training: **{t['training_seconds']:.3f} seconds on two GPUs**,
**{t['training_gpu_hours']:.4f} GPU-hours**. Whole family allocation cost,
including collection and bounded checks: **{cost:.4f} GPU-hours**.
The controller enforces at most four active/pending assistant GPUs.
Training loss by epoch: { [x['mean_batch_loss'] for x in t['history']] }.

The target can emit repetitive or semantically questionable code. Token
agreement establishes preservation of its behavior, not correctness of that
behavior; repetitive capped outputs may also inflate acceptance. No test
execution, pass@1, or target-quality improvement is claimed. This workload
alone cannot establish deployment value or a benefit of MoE routing.

## Reproduction artifacts

Family: `experiments/{R.name}`. `download.py` and `setup/model_api.json`
pin and verify the actual target; `prepare_data.py` and `setup/data_contract.json`
define the explicit workload; `generate.py`, `capture.py`, `model.py`, and
`train.py` implement collection and fitting; `runtime.py` and
`evaluate_variants.py` use the same target and benchmark contract.
`full_pipeline.py` specifies finite Slurm stages, `collect.py` checks every
token/finish reason and aggregates metrics. `results/summary.json` and
`results/exact_agreement.json` contain final machine-readable results.
Raw rollouts and measurements and the fitted parameter checkpoint are
backed up locally; dense features remain persisted under the same project
family on node06. `validation/` retains operational audit evidence.
'''
 x=s['results']['fusion_r56'];native=s['results']['native']
 finding=f"Fusion rank56 improves throughput by {(x['speedup_vs_native']-1)*100:.2f}% over native DFlash ({x['speedup_vs_native']:.4f}×), with τ rising from {native['acceptance_length_including_bonus']:.4f} to {x['acceptance_length_including_bonus']:.4f}. This is a modest additional gain over an already strong native drafter.\n\n"
 text=text.replace('# Computer-science INT4 target: standalone DFlash adaptation\n\n','# Computer-science INT4 target: standalone DFlash adaptation\n\n'+finding)
 path=R.parents[1]/'experiment_logs/2026-09-09_dflash_cs_awq.md';path.write_text(text)
 return path
if __name__=='__main__':print(write_report())
