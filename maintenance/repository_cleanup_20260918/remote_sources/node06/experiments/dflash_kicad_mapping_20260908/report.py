"""Final fixed-LoRA study: exactness, all acceptance/timing metrics and full recipe."""
from pathlib import Path
import json,csv,numpy as np,hashlib
R=Path(__file__).resolve().parent;ROOT=R.parents[1]

def main():
 rows=json.loads((R/'results/rows.json').read_text());assert set(rows)=={'ar','native','fusion_r56','fusion_svd2'}
 ar=rows['ar'];native=rows['native'];assert len(ar)==128
 want=[x['group_id'] for x in json.loads((R/'setup/eval.json').read_text())]
 times={k:np.array([x['seconds'] for x in v]) for k,v in rows.items()};idx=np.random.default_rng(20260908).integers(0,128,size=(10000,128));out={}
 for name,rr in rows.items():
  assert [x['group_id'] for x in rr]==want
  assert all(x['output_ids']==y['output_ids'] and x['finish_reason']==y['finish_reason'] for x,y in zip(rr,ar))
  T=times[name].sum().item();N=sum(len(x['output_ids']) for x in rr)
  v={'tokens':N,'seconds':T,'tokens_per_second':N/T,'speedup_vs_ar':times['ar'].sum().item()/T,'speedup_vs_native':times['native'].sum().item()/T,'exact_prompts':128,'stop_count':sum(x['finish_reason']=='stop' for x in rr),'cap_count':sum(x['finish_reason']=='length' for x in rr),'max_observed_allocated_gib':max(d['allocated'] for x in rr for d in x['device'])/2**30,'max_observed_reserved_gib':max(d['reserved'] for x in rr for d in x['device'])/2**30,'cold_jit_seconds_excluded':sum(x['cold_seconds'] or 0 for x in rr)}
  for baseline in ['ar','native']:v['speedup_vs_'+baseline+'_ci95']=np.quantile(times[baseline][idx].sum(1)/times[name][idx].sum(1),[.025,.975]).tolist()
  if name!='ar':
   A=sum(x['accepted_draft_tokens'] for x in rr);P=sum(x['proposed_draft_tokens'] for x in rr);V=sum(x['verification_iterations'] for x in rr);C=np.sum([x['accepted_by_position'] for x in rr],axis=0)
   assert C.sum()==A and all(C[i]>=C[i+1] for i in range(14))
   v.update(accepted_draft_tokens=A,proposed_draft_tokens=P,verification_iterations=V,acceptance_rate=A/P,mean_accepted_length=1+A/V,draft_only_mean_accepted=A/V,accepted_by_position=C.tolist(),acceptance_survival=(C/V).tolist())
  out[name]=v
 train=json.loads((R/'modules/full/fusion_r56/summary.json').read_text());comp=json.loads((R/'modules/full/fusion_svd2/summary.json').read_text());data=json.loads((R/'validation/collection_full.json').read_text())
 ledger=json.loads((ROOT/'turing_budget.json').read_text());usage=[x for x in ledger['usage_records'] if x.get('family')==R.name]
 costs={'jobs':usage,'actual_gpu_hours':sum(x['elapsed_seconds']*x['gpu_count']/3600 for x in usage),'charged_gpu_hours':sum(x['charged_gpu_hours'] for x in usage),'remaining_approved_gpu_hours':ledger['remaining']}
 result={'target':'fixed KiCad-LoRA Qwen3-4B throughout','pipelines':out,'training':train,'compression':comp,'collection':data,'cost':costs,'bootstrap':{'seed':20260908,'replicates':10000}}
 (R/'results/final.json').write_text(json.dumps(result,indent=2)+'\n')
 fields=['pipeline','seconds','tokens','tokens_per_second','speedup_vs_ar','speedup_vs_native','mean_accepted_length','acceptance_rate','exact_prompts','cap_count','max_observed_allocated_gib']
 with (R/'results/metrics.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for name,v in out.items():w.writerow({key:name if key=='pipeline' else v.get(key) for key in fields})
 text=r'''# KiCad-LoRA target: original versus adapted DFlash drafter

The deployment target is **Qwen3-4B with the KiCad LoRA active in every pipeline**. Only the drafter changes. No unadapted-target comparison is part of this experiment. All three speculative pipelines match the same LoRA-target AR reference on128/128 prompts, token IDs and finish reason (384 speculative comparisons).

## Models, data and prompts

Target: Qwen/Qwen3-4B `1cfa9a7208912126459214e8b04321603b3df60c` with AbijahKaj/qwen3-4b-kicad-netlist `ba1878e0777bf02c22bcef1c3e9b79095181d455`. Frozen target LoRA is r64/alpha32 on attention/MLP,132120576 parameters, with no embedding/head updates. Drafter: z-lab/Qwen3-4B-DFlash-b16 `b74e3a329c4d963783143b1e970d95b002be72bd`,537427200 backbone parameters. Training implementation: SpecForge `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`.

Use historical AbijahKaj/kicad-netlist-sft-dataset revision `52ce8608c3c0fd2f1b6b68e93b8784b88bc92373`, whose responses are KiCad s-expressions. Follow publisher train_local.py ordering (tool rows then direct rows), original tokenizer/chat template with thinking disabled, full text encode and <=8192-token filter, then Dataset.train_test_split(test_size=.02,seed=42). This reproduces16738 retained rows:16403 train and335 validation, with no template failures. From the direct author training rows, deduplicate system/user prompt hashes and shuffle with Python Random(42), selecting4096 mapper-training prompts. From author validation retain direct non-tool rows without exact training-prompt overlap, shuffle with Random(20260908), select128. Exact mapper train/eval prompt overlap is zero. This reconstructs author validation, not an independent target-quality test; matching the filtered count cannot certify an unpublished original data pin. Source repositories can overlap across splits.

Preserve original system and user messages; append the Qwen generation prompt with enable_thinking=False. The system requests a complete KiCad s-expression export with design/components/nets, pin connections and library/footprint metadata. Exact messages and IDs are in setup/train.json and setup/eval.json. Original assistant references are not CE labels and are not passed to generation. No task-quality verifier filters examples or gates this inference comparison.

## Rollout generation and feature persistence

Generate greedy continuations from the fixed LoRA target, capped at4096 new tokens. Native vLLM DFlash accelerates collection using the same target verifier; its32-example check exactly matches LoRA AR tokens and finish reasons. The first32 checked AR rollouts/features are reused. Persist complete prompt/output token IDs, decoded text and finish reasons. Reaching the cap does not append an artificial EOS target.

Replay exactly these sequences through the same active LoRA target with vLLM pooling, saving every selected hidden vector in BF16. Five zero-based target layers [1,9,17,25,33] correspond to vLLM boundaries [2,10,18,26,34]. Each position has12800 feature values. Dense persistence and sampled CE anchors are separate. Validate every feature shape, finite value, row ID, sequence boundary and source-rollout hash before fitting. Features remain available for retraining.

## Parameterization and exact training objective

Concatenate h_t∈R^12800 and adapt only the fusion projection:

\[
c_t=\operatorname{RMSNorm}((F_0+BA)h_t),\qquad
F_0\in\mathbb R^{2560\times12800},\ B\in\mathbb R^{2560\times56},\ A\in\mathbb R^{56\times12800}.
\]

Train860160 parameters, LoRA alpha56 (scale1), random A/zero B, no dropout or bias adaptation. Freeze F0, draft body, normalization, original embedding and head, and the entire target including its LoRA. The target adapter has no embedding/head deltas, so frozen shared weights are appropriate; target LoRA wrapper objects are kept separate from draft modules.

Use upstream OnlineDFlashModel with block_size16, mask token151669, eight eligible response anchors sampled uniformly without replacement per example/forward. At anchor a the input is [x_a,MASK×15]; predict x_(a+k),k=1..15. Draft noise positions attend bidirectionally inside their own block and only to target context strictly before a. No cross-block or future-target leakage. Padding, non-response and out-of-range labels are excluded. The local microbatch loss is

\[
\mathcal L_{\rm micro}(\theta)=-\frac1{|\mathcal V|}\sum_{(a,k)\in\mathcal V}\log p_\theta(x_{a+k}\mid h_{<a},[x_a,\mathrm{MASK}^{15}]).
\]

There is no MSE, KL, reward, positional weighting or loss decay (`loss_type=dflash`, `loss_decay_gamma=None`, `objective_chunk_blocks=2`). Two GPUs, microbatch2/GPU and accumulation2 give effective batch8. Each update averages four locally token-normalized microbatch losses, not one globally token-weighted loss when valid counts differ.

Train three epochs/1536 updates, seed42, final checkpoint, no dev selection. Fused AdamW peak LR1e-4, betas(.9,.999), eps1e-8, weight decay0, gradient clipping1,5% warmup/cosine schedule. FP32 trainables with BF16 autocast. Deterministic shard/example shuffling and within-shard length bucketing; anchor seeds depend on epoch/rank/microbatch. Save resumable optimizer/parameter/stream state every100 updates. Model/export checks cover actual gradients, frozen weights, masking, shortest/capped completions and independent FP32 merge algebra.

Compress the raw learned FP32 ΔF=BA to its leading two left singular directions U2 using the eigendecomposition of ΔFΔFᵀ with TF32 disabled:

\[
\Delta F_2=U_2(U_2^\top\Delta F),\qquad F_{\rm export}=\operatorname{BF16}(F_0+\Delta F_2).
\]

Rank2 stores30720 factor parameters and inherits the rank56 training cost; it is not directly trained rank2. Both evaluated learned variants use merged BF16 weights, so these measurements do not establish live adapter-switching or shared-serving memory savings.

## Evaluation and timing

All128 fixed prompts use the active KiCad LoRA target for AR, original DFlash, trained fusion-r56 and compressed fusion-r2. vLLM0.28.0+cu129 on node06 L40S; greedy temperature0/top-p1/top-k−1/seed0, thinking disabled,8192 new-token cap and16384 context. BF16/vLLM/greedy inference differs from the publisher's NF4/Transformers/sampled setup; this is our fixed inference comparison, not an exact author task-quality reproduction.

FLASH_ATTN, compilation0, FULL_DECODE_ONLY CUDA graphs, synchronous scheduler, batch-invariant execution, max sequences16, batched-token budget8192, memory fraction.8, prefix caching off, target LoRA rank capacity64,15 speculative proposals. Four one-GPU shards per pipeline, deterministic prompt-index modulo4 assignment; each GPU times one request at a time. No cross-request batch throughput claim. Time includes prefill/decode and excludes startup, warmup, cold JIT and counter queries. Fresh matching AR/native controls define speedups; eight-prompt learned-drafter checks precede full speculative evaluation, using the same AR references.

Let A be accepted draft tokens, P proposed tokens and V verification iterations. Report tau=1+A/V, draft-only mean A/V, acceptance rate A/P, and survival C_k/V where C_k counts iterations accepting at least k proposals. C is monotone and sum(C)=A. EOS/cap clipping can make emitted tokens per iteration differ from tau. Speedups are ratios of summed prompt times. Paired prompt bootstrap uses10000 resamples, seed20260908; intervals describe prompt variation conditional on this timing trial, not repeated hardware trials. Token agreement is inference correctness, not circuit-design accuracy. TTFT/TPOT were not recorded.

## Results

| Drafter | Seconds | Tok/s | Acceptance length | vs original | vs AR | Training loop |
|---|---:|---:|---:|---:|---:|---|
'''
 for name,v in out.items():
  tau='—' if name=='ar' else f"{v['mean_accepted_length']:.4f}"
  training='—' if name in ['ar','native'] else f"{train['training_seconds']:.1f}s,2 GPUs" if name=='fusion_r56' else 'inherits rank56 fit'
  text+=f"| {name} | {v['seconds']:.3f} | {v['tokens_per_second']:.2f} | {tau} | {v['speedup_vs_native']:.4f}× | {v['speedup_vs_ar']:.4f}× | {training} |\n"
 text+='\n| Drafter | 95% CI vs original | Accepted / proposed | Iterations | Cap terminations | Max observed allocated GiB |\n|---|---|---:|---:|---:|---:|\n'
 for name,v in out.items():
  ci=v['speedup_vs_native_ci95'];text+=f"| {name} | [{ci[0]:.4f},{ci[1]:.4f}] | {str(v.get('accepted_draft_tokens','—'))+'/'+str(v.get('proposed_draft_tokens','—'))} | {v.get('verification_iterations','—')} | {v['cap_count']} | {v['max_observed_allocated_gib']:.2f} |\n"
 text+='\n| Drafter | P(L≥1) | P(L≥2) | P(L≥4) | P(L≥8) | P(L≥15) |\n|---|---:|---:|---:|---:|---:|\n'
 for name,v in out.items():
  if name!='ar':text+='| '+name+' | '+' | '.join(f"{v['acceptance_survival'][i-1]:.4f}" for i in [1,2,4,8,15])+' |\n'
 text+='\nTraining epoch losses: '+', '.join(f"epoch{x['epoch']}: {x['mean_batch_loss']:.6f}" for x in train['history'])+'.\n'
 text+=f"\nCollection: {data['count']} examples, {data['response_tokens']:,} response tokens, {data['cap_terminations']} cap endings, {data['bytes']/1e9:.3f}GB dense features. Rank2 retains {comp['retained_energy']*100:.4f}% of raw update energy; this is not a speedup guarantee. Training peak allocated memory on rank0: {train['peak_cuda_bytes_rank0']/2**30:.2f}GiB.\n"
 text+=f"\nTotal study allocation including validation, collection, capture, training and evaluation: {costs['actual_gpu_hours']:.4f} GPU-hours; conservative ledger charge {costs['charged_gpu_hours']:.4f} GPU-hours. Remaining approved budget: {costs['remaining_approved_gpu_hours']:.3f} GPU-hours. Fitting-loop time excludes collection/capture/model startup. Full per-job costs and all measured counters are in results/final.json.\n"
 text+='\nArtifacts: `/tmp/yashas.kotre/spec_decode/experiments/dflash_kicad_mapping_20260908` on node06. Local source/recipes under the same family name: runtime_r2.py/generate_spec.py/capture.py, model.py/train.py/compress.py, evaluate_r2.py, pipeline_r2.py and report.py. Exact inputs in setup/, immutable job scripts and IDs in setup/jobs.json, training resumable/final checkpoints in modules/, exports in exports/, persistent rollouts/features in their named directories, raw per-shard measurements in measurements/, complete merged rows/metrics in results/. Validation JSON is kept outside experiment_logs. Large artifacts remain node-local scratch; all source and compact results are local.\n'
 (ROOT/'experiment_logs/2026-09-08_dflash_kicad_mapping.md').write_text(text)
 (R/'results/source_manifest.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.py')},indent=2)+'\n')
 print(json.dumps({k:{a:b for a,b in v.items() if a in ['speedup_vs_native','speedup_vs_ar','mean_accepted_length','exact_prompts']} for k,v in out.items()},indent=2))
if __name__=='__main__':main()
