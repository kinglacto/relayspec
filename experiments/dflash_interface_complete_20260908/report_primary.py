"""Final primary report; never treats partial rows as a finished comparison."""
from collect import *
def main():
 metrics_all=json.loads((R/'results/primary_metrics.json').read_text());expected={'math/'+k for k in ['maps_r2','maps_r30','maps_r56','maps_r112','maps_full','fusion_r50']}|{'kicad/draft_r3'};assert expected<=set(metrics_all) and all(metrics_all[k]['complete'] for k in expected);metrics={k:v for k,v in metrics_all.items() if k in expected}
 refs=json.loads((R/'setup/references.json').read_text());text=r'''# Fusion updates versus five factorized replacement maps

Every target call uses the selected math or KiCad LoRA on the same pinned Qwen3-4B. The drafter alone changes. Each reported speculative configuration agrees with its adapted-target AR token IDs and finish reasons on all 128 prompts. Token agreement is inference correctness, not a task-quality score.

## Models, data and shared controls

Target Qwen/Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`; DFlash z-lab/Qwen3-4B-DFlash-b16 revision `b74e3a329c4d963783143b1e970d95b002be72bd`. Math adapter witcheer/qwen3-4b-gsm8k-grpo revision `f52e1ed1b3accd404d37a9621db0536dd99bdfc5`; KiCad adapter AbijahKaj/qwen3-4b-kicad-netlist revision `ba1878e0777bf02c22bcef1c3e9b79095181d455`. Existing dense BF16 caches contain five selected target layers [1,9,17,25,33], each 2,560 wide, captured with the corresponding target LoRA active.

Reuse 4,096 training examples per domain, target-generated greedy responses capped at 4,096 tokens. Exact math data/prompt/split contract is in the token-objective report; its held-out 128-prompt contract is in the workload-transfer report. Exact KiCad revision, original messages, publisher-split reconstruction and source-overlap limitation are in the KiCad-mapping report. Setup references and probe indices retain the complete current evaluation identity. No additional rollout generation is performed. The math cache was transferred from node12 to node06 and every shard checked against its original SHA. KiCad cache integrity checks are inherited from its completed collection.

AR/original-drafter controls come from completed node06 runs with the same target, prompt order, greedy settings and caps. Additional existing fusion/body rows are explicitly shared references. They are not charged again as new training or evaluation. These repeatedly used prompts support controlled ablations, not fresh confirmatory generalization claims.

## Architecture and initialization

For concatenated h=[h_1;...;h_5], partition frozen fusion F0=[F01,...,F05]. All variants retain the frozen draft transformer, original embedding/head and RMSNorm, except the declared drafter-wide LoRA control.

Fusion update:
\[
c=N((F_0+(\alpha/r)BA)h),\quad B\in\mathbb R^{2560\times r},\ A\in\mathbb R^{r\times12800}.
\]

Five replacement maps:
\[
W_i=(\alpha/r)B_iA_i,\quad c=N\left(\sum_{i=1}^5F_{0i}W_i h_i\right),\quad B_i\in\mathbb R^{2560\times r},\ A_i\in\mathbb R^{r\times2560}.
\]

Alpha equals rank in both cases. Replacement maps have no identity bypass or residual update. Their effective linear fusion rank is at most 5r; a low-rank fusion update retains the original projection. Trainable counts are 15,360r versus 25,600r. Thus five-map rank30 and fusion rank50 exactly match at 768,000 parameters; same-rank comparisons have different budgets.

Replacement initialization uses an uncentered second moment of three deterministic response positions per training example (first, midpoint, last; 12,288 positions). Compute each layer's leading PCA basis Q from training inputs only and set B=Q,A=Qᵀ. This is a rank-r projector, not identity. The full-map control directly trains five identity-initialized square matrices (32,768,000 parameters). Input-energy fractions and the complete basis provenance are saved separately. Fusion LoRA uses random A/zero B initialization. The drafter-wide control learns rank3 LoRA in q/k/v/o/gate/up/down of all five draft blocks (860,160 parameters).

## Objective and fitting

Use unchanged SpecForge OnlineDFlashModel revision `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`, block16, mask token151669, eight response anchors sampled without replacement per example/forward. The block input at anchor a is [x_a,MASK×15]; predict saved target tokens x_(a+k), k=1..15. Attention sees target context strictly before a and its own bidirectional noise block; blocks cannot access each other's future context. Padding, clean anchors and invalid labels are excluded.

\[
L_{micro}=-\frac{\sum_{i,a,k}m_{iak}\log q_\theta(x_{i,a+k}\mid h_{i,<a},x_{i,a},\mathrm{MASK}^{15})_k}{\sum_{i,a,k}m_{iak}},\quad L_{step}=\frac14\sum_{g=1}^2\sum_{b=1}^2L_{micro,g,b}.
\]

This is hard-token CE, no MSE/KL, positional decay or reward loss. Dense feature persistence does not mean every token is supervised: anchors are sampled. Two GPUs, microbatch2/GPU, accumulation2, effective batch8; three epochs/1,536 updates, final checkpoint, no dev selection. Fused AdamW LR1e-4, betas(.9,.999), eps1e-8, weight decay0, clip1, 5%warmup/cosine; FP32 parameters with BF16 autocast. Seed42 primary; fixed shard/example order and deterministic anchor seeds. Resumable parameter/optimizer/stream checkpoints are saved every100 updates.

Each replacement is folded into its frozen fusion block for evaluation. Exported BF16 projections use the original native DFlash layout; no extra mapping kernel runs during decoding. The comparison is limited to math for whole replacement maps. KiCad retains its completed drafter-wide control and previously completed residual-fusion references. No claim about whole-map performance on KiCad is made.

## Evaluation

vLLM0.28.0+cu129 on node06 L40S, BF16, greedy temperature0/top-p1/top-k−1/seed0, thinking disabled, 15 draft proposals, batch-invariant execution, synchronous scheduling, FLASH_ATTN, compilation0/FULL_DECODE_ONLY graphs, prefix cache off. Math cap2,048/context5,120; KiCad cap8,192/context16,384. Four one-GPU shards per full configuration; one request at a time per GPU. Eight selected probes cover short/long outputs and a capped KiCad output before full evaluation. Model/data/parameterization changes are declared adaptations, not an official DFlash benchmark reproduction.

Times sum measured prefill+generation latency and exclude setup, warmup, cold-JIT repeats and counter queries. Speedups use matching inherited AR/native sums. Tau=1+A/V includes the verifier bonus, acceptance rate=A/P, and per-position survival=C_k/V. These survival rates condition on the verification positions visited by each policy; they are not paired per-prefix token-accuracy comparisons. Paired bootstrap intervals use10,000 prompt resamples, seed20260908; hardware-trial variation is not estimated.

## Results
'''
 for domain in ['math','kicad']:
  text+='\n### '+domain+'\n\n| Configuration | Tok/s | Tau | Acceptance rate | vs original | 95% CI | vs AR | Fit seconds |\n|---|---:|---:|---:|---:|---|---:|---:|\n'
  for name in ['native','fusion_r56','fusion_svd2','draft_r3']:
   if name not in refs[domain]:continue
   v=metric(refs[domain][name],refs[domain]);ci=v['speedup_native_ci95'];text+=f"| {name} (shared) | {v['tokens_per_second']:.2f} | {v['tau']:.4f} | {v['acceptance_rate']:.4f} | {v['speedup_native']:.4f}× | [{ci[0]:.4f},{ci[1]:.4f}] | {v['speedup_ar']:.4f}× | inherited |\n"
  for key,v in metrics.items():
   if not key.startswith(domain+'/'):continue
   name=key.split('/',1)[1];p=R/'modules'/f'{domain}_s42'/name/'summary.json';s=json.loads(p.read_text()) if p.exists() else {};fit=f"{s['training_seconds']:.1f}" if 'training_seconds' in s else 'inherited';ci=v['speedup_native_ci95']
   text+=f"| {name} | {v['tokens_per_second']:.2f} | {v['tau']:.4f} | {v['acceptance_rate']:.4f} | {v['speedup_native']:.4f}× | [{ci[0]:.4f},{ci[1]:.4f}] | {v['speedup_ar']:.4f}× | {fit} |\n"
 text+='\nAt the matched 768,000-parameter budget, residual fusion is 1.982× faster than five rank30 replacement maps. Increasing replacement rank improves acceptance, but rank112 still trails the original drafter. Full-rank maps reach 1.2679× original speed: about 4.6% above fusion-r50, at 42.7× the trainable parameter count. These results reject the tested compact replacement parameterization, not full-map adaptation. KiCad drafter-wide LoRA outperforms its residual-fusion reference; compact interface adaptation is not universally the strongest equal-budget method. Further replacement sweeps are pruned; coding-LoRA testing precedes any MoE deployment.\n'
 text+='\n## Training trajectories\n\n| Fit | Parameters | Updates | Seconds | Epoch mean CE |\n|---|---:|---:|---:|---|\n'
 for p in sorted((R/'modules').glob('*/*/summary.json')):
  x=json.loads(p.read_text())
  if 'training_seconds' not in x or p.parent.parent.name.replace('_s42','')+'/'+p.parent.name not in expected:continue
  text+=f"| {p.parent.parent.name}/{p.parent.name} | {x['trainable_parameters']:,} | {x['optimizer_steps']} | {x['training_seconds']:.1f} | "+' → '.join(f"{h['mean_batch_loss']:.6f}" for h in x['history'])+' |\n'
 ledger=json.loads((R.parents[1]/'turing_budget.json').read_text());u=[x for x in ledger['usage_records'] if x.get('family')==R.name];text+=f"\nRecorded family allocation at report generation: {sum(x['gpu_count']*x['elapsed_seconds']/3600 for x in u):.4f} GPU-hours; conservative charge {sum(x['charged_gpu_hours'] for x in u):.4f}. This is incremental experiment cost; inherited rollout/cache/control costs remain in their parent reports. MoE/shared-serving experiments have not been launched.\n"
 text+='\nFull token counts, seconds, acceptance/proposal/iteration counts, all15 survival positions, cap counts, memory observations, confidence intervals and exactness are in `results/primary_metrics.json`; complete raw outputs are in `measurements/`. Learned factors/checkpoints and training summaries are in `modules/`, exports in `exports/`, pinned inputs/bases/immutable job recipes in `setup/`, and validation JSON outside experiment_logs. Source entry points are model.py/train.py/compress.py/evaluate.py/study_r2.py. Remote family is `/tmp/yashas.kotre/spec_decode/experiments/dflash_interface_complete_20260908` on node06.\n'
 (R.parents[1]/'experiment_logs/2026-09-08_dflash_interface_architecture.md').write_text(text)
if __name__=='__main__':main()
