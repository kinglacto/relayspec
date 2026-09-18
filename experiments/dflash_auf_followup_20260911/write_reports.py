"""Publish complete measurements and methods; defer theoretical claims to review."""
from common import *
import argparse
p=argparse.ArgumentParser();p.add_argument('study',choices=['body','probe']);a=p.parse_args()
if a.study=='body':
 x=json.loads((R/'results/body_summary.json').read_text());assert x['complete']
 text=r'''# Practical drafter-body LoRA versus fusion mapper under AUF

The target is Qwen3-4B with the respective GSM8K, KiCad or NanoCoder target LoRA active throughout. The proposed method remains the frozen-body fusion mapper. Whole-body draft LoRA is a practical competing baseline, without parameter matching.

Start from the pinned native DFlash drafter and inject rank16, alpha32 LoRA into q/k/v/o/gate/up/down projections in each of five decoder blocks: 4,587,520 trainable parameters. Each selected weight is W=W0+2BA. PEFT initializes A randomly and B to zero, seed42. Fusion, norms, input embeddings and output head stay frozen. Compare against existing individual fusion-r56/alpha56 mappers (860,160 parameters), whose weights are F=F0+BA. No mapper is retrained here.

All three body fits use their exact previously used4,096 unique target-generated training trajectories, response cap4,096, and cached dense BF16 target features at layers[1,9,17,25,33]. No new target generation or feature extraction. Eight response anchors per example are sampled with the same upstream sampler and deterministic rank/epoch/microbatch seeds as the final mapper fits. Each block has one clean anchor and15 masked continuation slots; prompt, padding and clean-anchor labels are excluded. This is sampled-anchor supervision, not dense anchor tiling.

For eligible label mask m_j, draft probabilities q_j, labels y_j and detached strict-prefix support,

\[
 w_j=\operatorname{stopgrad}\!\left[\prod_{i<j}\big((1-m_i)+m_i\mathbf1[\arg\max_v q_i(v)=y_i]\big)\right],\qquad
 \mathcal L_{\rm AUF}=\frac{\sum_j m_j w_j[-\log q_j(y_j)]}{\sum_j m_jw_j}.
\]

The first failed eligible token contributes loss; subsequent tokens in that block do not. Normalize within each microbatch, then average equally across accumulated microbatches and ranks, matching the mapper implementation. AdamW1e-4, betas(.9,.999), eps1e-8, weight decay0, norm clip1,100-step warmup followed by cosine decay to2,000 updates. Two L40S GPUs, microbatch2/GPU and accumulation2 give global batch8 and16,000 presentations. Cycle the4,096-example cohort; use the fixed final checkpoint. Adapter master weights are FP32 with BF16 training arithmetic. Fold updates into BF16 model weights for inference. The AUF formula implementation is custom atop SpecForge revision953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef; it is not described as an official author-code reproduction.

Evaluation uses the unchanged128 heldout prompts/domain and existing prompt templates, greedy nonthinking generation, response caps2,048/8,192/2,048,15 speculative proposals and batch-invariant vLLM on L40S. Four disjoint prompt workers alternate condition order. Native, existing mapper and newly fitted body LoRA are all freshly timed with the same active target LoRA. Model setup and warmup are excluded; a request affected by JIT is timed again only after warmup. Each output ID and finish reason must match its selected-target reference. Throughput is generated tokens divided by summed request wall time, not batched-serving throughput. Acceptance length is tau=1+accepted draft tokens/verification iterations; draft-only length excludes the1. Training times exclude cache generation and evaluation.

| Domain | Drafter | Speedup vs fresh native | Tokens/s | Acceptance length | Fit wall min (2 GPUs) |
|---|---|---:|---:|---:|---:|
'''
 for domain,z in x['domains'].items():
  for kind,m in z['metrics'].items():
   speed=z['metrics']['native']['seconds']/m['seconds'];text+=f"| {domain} | {kind} | {speed:.4f}x | {m['tokens_per_second']:.2f} | {m['tau']:.4f} | {m['training_seconds']/60:.2f} |\n"
 text+='\nAll1,152 measured requests match their target references exactly. Native fit time0 means no new fitting in this study. Mapper fit times are inherited from the fitted checkpoints; all three inference conditions have fresh timings. `results/body_summary.json` contains training histories/GPU-hours, raw acceptance counters, survival curves, paired-prompt bootstrap intervals and body-versus-mapper ratios. Bootstrap intervals quantify prompt resampling, not training-seed or repeat timing uncertainty. Full per-request measurements are retained under `measurements/`. Architecture, data and export audits are in `validation/`; the fixed experiment protocol and sources are in `setup/`.\n'
 name='2026-09-11_dflash_body_auf_baseline.md'
else:
 x=json.loads((R/'results/probe_summary.json').read_text());assert x['complete']
 text=r'''# Final AUF fusion mapper mechanism probes

This separate study investigates the final individual fusion-r56 AUF mappers and the one pooled fusion-r56 AUF mapper. It does not train new mappers or measure live throughput. The body-LoRA comparison is a separate experiment.

For concatenated adapted-target hidden vector h and frozen native fusion F0, the correction is c(h)=BAh and the draft receives RMSNorm(F0h+c(h)). All draft blocks, norms, embeddings and head are frozen. Both A and B belong to existing fitted AUF checkpoints; the pooled checkpoint is identical across all three target domains. Provenance hashes are retained in the raw probe results.

Use32 fixed heldout prefixes/domain and up to8 evenly spaced response anchors/prefix, with15 continuation slots and truncated-tail masks. Math and KiCad reuse the existing32 diagnostic prefixes. NanoCoder selects32 length-stratified prefixes from its128 previously captured prefixes. Every feature vector comes from the actual domain-adapted target on that exact prefix; no base-target substitution and no new decoding. Canonical pinned SpecForge draft blocks produce the predictions. This is an explicitly custom diagnostic readout, not an official benchmark implementation.

The calibration set is the first training example in each of128 immutable cache shards, using response positions only. Define the token-weighted training mean mu=mean_train c(h). The heldout data never fit the mean. Compare c(h), mu, c(h)-mu, the rank2 truncated SVD correction, the complement after removing those two directions, -c(h), and three random signed coordinate permutations of c(h). Random controls preserve each token's correction norm exactly. The top directions are singular directions of the full learned BA product, computed using reduced QR and a small FP64 SVD, not independent singular directions of B or A. Exact reconstruction and zero-correction checks precede the full probes.

Each intervention adds its FP32 correction to the native BF16 fusion output immediately before RMSNorm and casts back to BF16. This hook isolates correction content; it does not exactly emulate the rounding of a merged live weight. Identical anchors, labels and clean prefixes are retained across all interventions. Record token CE, top1 predictions, target-vs-largest-other-logit margins, fixed-native-competitor margins and prefix survival. For K consecutive correct draft slots, E[K]=sum_j P(K>=j) on this finite fixed-prefix sample. This standard identity defines the diagnostic statistic; it is not claimed as a novel theorem or as a live speedup estimate.

A first-failure repair counts only when the old first failed slot becomes correct and all earlier slots remain correct. A regression counts any newly incorrect slot in the native accepted prefix. Separately record finite differences from correction scales+0.01 and-0.01 against the same native competitor. Those are BF16-quantized finite differences, not exact Jacobians; predicting one competitor margin does not guarantee full argmax or prefix correctness. Prefix bootstrap intervals resample whole prompts to retain correlated anchors.

| Domain | Checkpoint | Intervention | Mean CE | Fixed-prefix draft length | First-failure repair fraction | Prefix regression fraction | New training min |
|---|---|---|---:|---:|---:|---:|---:|
'''
 for d,z in x['domains'].items():
  for condition,m in z['metrics'].items():
   if condition=='native':kind,control='native','none'
   else:kind,control=condition.split('_',1)
   if control.startswith('epsilon'):continue
   text+=f"| {d} | {kind} | {control} | {m['mean_ce']:.4f} | {m['fixed_prefix_draft_length']:.4f} | {m['repair_fraction']:.4f} | {m['regression_fraction']:.4f} | 0 |\n"
 text+='\nNo fitting occurs in this probe study. Existing checkpoint training costs are reported in the corresponding training and body-baseline reports. All interventions, per-position survival, correction energy fractions, weight spectra, pooled cross-domain mean cosines and finite-difference diagnostics are in `results/probe_summary.json` and `results/probe_metrics.csv`; per-token records remain in `results/probe_{domain}.json`. These fixed-prefix results require separate live validation before assigning speedup implications. The theoretical interpretation is deferred until the body baseline and probe results have both been reviewed.\n'
 name='2026-09-11_dflash_auf_mapper_probes.md'
(R/'results'/name).write_text(text);(BASE/'experiment_logs'/name).write_text(text);print('REPORT',name,flush=True)
