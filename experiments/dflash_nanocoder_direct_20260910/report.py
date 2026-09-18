"""Final-only reproducible report from audited numeric artifacts."""
from common import *
x=json.loads((R/'results/summary.json').read_text());data=json.loads((R/'results/data_inventory.json').read_text());conditions=x['conditions'];best=max((k for k in conditions if k not in ['native','auf']),key=lambda k:conditions[k]['speedup_vs_native']);winner=conditions[best]
resources=json.loads((R/'results/resources.json').read_text())
figure='![Dense direct-objective comparison](../experiments/dflash_nanocoder_direct_20260910/results/direct_objectives.png)' if (R/'results/direct_objectives.png').exists() else ''
lines=[]
for name,s in conditions.items():
 fit=s.get('training',{});duration=f"{fit['seconds']/60:.2f} min / {fit['gpu_hours']:.3f}" if fit else 'reused checkpoint'
 lines.append(f"| {name} | {s['tokens_per_second']:.2f} | {s['speedup_vs_native']:.4f}× [{s['ci95_vs_native'][0]:.4f}, {s['ci95_vs_native'][1]:.4f}] | {s['speedup_vs_auf']:.4f}× | {s['tau']:.4f} | {s['draft_only_length']:.4f} | {100*s['acceptance_fraction']:.2f}% | {duration} |")
text=f'''# NanoCoder: dense causal next-token and hidden-state objectives

**Result.** The best new variant is **{best}**, at **{winner['speedup_vs_native']:.4f}× native DFlash** (paired-prompt 95% interval {winner['ci95_vs_native'][0]:.4f}–{winner['ci95_vs_native'][1]:.4f}). {'Its measured point estimate exceeds the requested 10% threshold.' if winner['above_10_percent'] else 'None of the new variants exceeds the requested 10% threshold.'} All {128*len(conditions):,} measured outputs match the fixed adapted-target AR token IDs and finish reasons exactly. This is exploratory selection among nine variants on one fixed evaluation set, not independent confirmation of the winning configuration.

## Question and controlled design

Can training the fusion interface with clean causal next-token prediction, direct final-hidden regression, or both improve NanoCoder drafting beyond the previously fitted block-objective interface? The target is always BF16 Qwen3-4B with the `usernamebetter/nanocoder-v1` LoRA active. The native control uses that same adapted target with its unmodified DFlash drafter. `auf` is the previous best interface, included as a reference; it used the earlier 18,016-example training set. All nine new variants share the full 18,019-example data and optimization schedule below.

This is a custom causal training contract. It is **not** the upstream masked-block DFlash loss. Deployment uses ordinary DFlash block proposals and target verification, so a causal-to-block training mismatch remains part of what this experiment tests.

## Data and supervision

Use all **{data['examples']:,} training examples** from `HuggingFaceH4/CodeAlpaca_20K`, revision `798c567f69c8f4b12fc191015e59ee34e9afe00d`. Preserve the released parquet prompt verbatim as the user message (publisher preprocessing: stripped instruction + newline + stripped input). The system message is `You are NanoCoder, an expert Senior Full-Stack Engineer and debugging agent.`; render using the pinned adapter tokenizer/chat template with `enable_thinking=False`. Generate greedy responses from the actual NanoCoder target, capped at **16,384 response tokens** and stopping at EOS. The responses contain **{data['response_tokens_per_epoch']:,} tokens in total**, mean {data['response_length_mean']:.2f}, median {data['response_length_median']:.0f}, p99 {data['response_length_p99']:.0f}; {data['at_cap']} reach the cap. The cap is not a fixed rollout length. Reuse 18,016 saved rollouts and generate the three remaining source rows. Source IDs are preserved in `setup/train_ids.json`.

Cache the concatenated five target hidden layers (2,10,18,26,34 in the existing capture convention), width 12,800, at every prefix position. Also persist the adapted target's final normalized pre-head state, width 2,560, for direct MSE: {data['added_final_state_bytes']/2**30:.2f} GiB of additional teacher-state shards. Paired capture checks match the existing five-layer states exactly. No feature-position sampling is used.

For a sequence x₀,…,xₙ₋₁ with p prompt tokens, supervise every query t=p−1,…,n−2, predicting xₜ₊₁. This includes the first response token, predicted from the final prompt position. There are **{data['supervised_tokens_three_epochs']:,} supervised token presentations over three epochs**. Full prefixes and full-sequence backpropagation are retained.

Evaluation uses the unchanged **128 mapper-held-out NanoCoder prompts**, a **2,048-response-token cap**, thinking disabled, greedy temperature 0, top-p 1 and no top-k restriction. No new dev set or checkpoint selection is used. These prompts are held out from mapper training; overlap with the target adapter’s private training mixture is unknown, so this is not an independent target-accuracy benchmark.

## Forward computation and exact losses

Write hₜ∈ℝ¹²⁸⁰⁰ for the five-layer concatenation and F(hₜ)∈ℝ²⁵⁶⁰ for the trainable fusion output, followed by the existing frozen hidden RMSNorm. The frozen drafter processes clean token embeddings with two allowed attention regions: query t can access target-context keys k<t and clean draft-stream keys k≤t. Other keys are masked. Absolute positions are shared by the context and clean-token streams. Let zₜ be the drafter's final normalized output and gₜ the adapted target's final normalized pre-head state at the same prefix. U is the unchanged vocabulary head shared with the drafter.

For T response labels and d=2,560:

\\[
\\mathcal L_{{CE}}=-\\frac1T\\sum_{{t=p-1}}^{{n-2}}\\log\\operatorname{{softmax}}(Uz_t)_{{x_{{t+1}}}},\\qquad
\\mathcal L_{{MSE}}=\\frac1{{Td}}\\sum_{{t=p-1}}^{{n-2}}\\lVert z_t-g_t\\rVert_2^2.
\\]

The three objectives are CE, MSE, and CE+MSE with coefficient **1** on each. Neither objective uses masked diffusion inputs or sampled anchors. CE is full-vocabulary cross entropy, projected in 128-token chunks with checkpointed recomputation. Every global optimizer update averages over its actual total response-token count, so long examples contribute proportionally to their token count.

## Architectures and fitting

All variants start from the same BF16 reconstruction F₀ of the initial fitted NanoCoder fusion. This is an already adapted fusion, not the native matrix. New residuals use Kaiming-uniform A and zero B; all other target/drafter weights and norms stay frozen.

- `linear56`: F(h)=F₀h+BAh, A∈ℝ⁵⁶ˣ¹²⁸⁰⁰, B∈ℝ²⁵⁶⁰ˣ⁵⁶, α/r=1. **860,160** trainable parameters. Rank 56 refers to the new residual, not the total change from native.
- `full`: F(h)=Wh, W initialized to F₀. **32,768,000** trainable parameters.
- `mlp56`: F(h)=F₀h+B SiLU(Ah), same shapes and **860,160** trainable parameters. The nonlinear residual remains explicit in vLLM; its runtime cost is measured.

Each architecture is crossed with all three objectives. Use seed 42, **three epochs**, global batch **8 examples over two GPUs**, and retain the last three-example batch: **2,253 updates/epoch, 6,759 total**. AdamW: lr 10⁻⁴, betas (0.9,0.999), epsilon 10⁻⁸, weight decay 0, gradient-norm clipping at 1, 5% linear warmup followed by cosine decay. BF16 forward computation and FP32 trainable parameters; activate draft-layer checkpointing. Export the **final checkpoint**, folding linear updates into BF16 fusion weights. BF16 training backward is not guaranteed bitwise reproducible; serving token agreement is checked exactly.

## Results

| Variant | Output tokens/s | Speedup vs native [95% CI] | Vs prior AUF | Acceptance length τ | Accepted draft-only length | Accepted/proposed | Training wall / GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(lines)}

τ=1+Σ accepted draft tokens / Σ verification iterations; the draft-only column omits the bonus token. Accepted/proposed is a different metric. Full per-position acceptance survival is in `results/acceptance_survival.csv`.

Native and AUF are freshly timed alongside new variants using vLLM 0.28.0 on L40S, one request at a time per worker, four independent workers with fixed prompt strata and rotated condition order. Each worker keeps its allocated GPU throughout its conditions. Batch-invariant target computation, audited frozen embedding/head sharing, CUDA graphs, and the canonical DFlash verifier are enabled. Model load, warmup, and detected JIT first-use time are excluded from steady request latency and recorded separately; training time is reported separately. Speedup is Σ native request seconds / Σ variant request seconds, **not** an average of per-request ratios. The intervals use 10,000 paired prompt bootstrap samples; they do not cover training-seed or hardware-repeat uncertainty. AR reference outputs establish token agreement; their old timings are not reused as a fresh speed baseline.

## Compute cost

The complete study consumed **{resources['total_allocated_gpu_hours']:.3f} allocated GPU-hours**, including bounded validation, teacher-state capture, model initialization, fitting, export, and evaluation. Training allocations used {resources['training_allocation_gpu_hours']:.3f} GPU-hours, new teacher capture {resources['capture_allocation_gpu_hours']:.3f}, and final evaluation {resources['eval_allocation_gpu_hours']:.3f}. The table's fit wall timers begin after model/data initialization and include optimization/checkpoint export; they are not whole-allocation wall time. Full job timing and parallelism are preserved in `results/resources.json`. At most four GPUs are allocated to this study concurrently.

{figure}

## Reproduction artifacts and limits

Family: `experiments/dflash_nanocoder_direct_20260910`. `README.md`, `model.py`, `train.py`, `capture_runtime.py`, `capture.py`, `runtime.py`, `interface_runtime.py`, and `evaluate.py` define the computation. `setup/protocol.json` pins models and SpecForge; `results/data_inventory.json` inventories cached shards; module summaries contain code hashes, token coverage, final checkpoints and timing. Raw request outputs, finish reasons, timings and acceptance counters persist in `measurements/`; aggregate tables are generated by `collect.py`.

Interpret differences within the matched nine-variant grid. The previous AUF reference differs in objective and initial training recipe, and its earlier source count lacks three examples. A gain in exact-target inference speed does not establish improved task accuracy. This fixed-set sweep does not establish generalization across coding adapters, training seeds, or production concurrency.
'''
out=BASE/'experiment_logs/2026-09-10_dflash_nanocoder_direct.md';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(text);print(out)
