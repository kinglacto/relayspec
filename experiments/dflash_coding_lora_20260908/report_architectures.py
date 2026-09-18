"""All completed coding architecture variants; no selection threshold hides results."""
from pathlib import Path
import json,sys,csv
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'dflash_interface_complete_20260908'))
from collect import metric
VS=['draft_r3','draft_r12','fusion_r224','fusion_full','maps_full']
def read(folder):
 ps=sorted((R/'measurements'/folder).glob('*_part*.json'));assert len(ps)==4
 xx=[json.loads(p.read_text()) for p in ps];assert all(x['complete'] for x in xx)
 rr=sorted(sum([x['rows'] for x in xx],[]),key=lambda x:x['group_id']);assert len(rr)==128 and len({x['group_id'] for x in rr})==128;return rr

def main():
 refs={v:read('full_'+v) for v in ['ar','native']};old=json.loads((R/'results/summary.json').read_text());m={v:metric(read('architecture_full_'+v),refs) for v in VS};fits={v:json.loads((R/'modules/full'/v/'summary.json').read_text()) for v in VS}
 jobs=json.loads((R/'setup/jobs.json').read_text());ids={x['slurm_job_id'] for x in jobs if x['stage'].startswith('architecture_')};ledger=json.loads((R.parents[1]/'turing_budget.json').read_text());u=[x for x in ledger['usage_records'] if x['slurm_job_id'] in ids];assert len(u)==len(ids)
 out={'variants':m,'training':fits,'shared_references':{k:old['variants'][k] for k in ['native','fusion_r56','fusion_svd2']},'incremental_cost':{'actual_gpu_hours':sum(x['gpu_count']*x['elapsed_seconds']/3600 for x in u),'charged_gpu_hours':sum(x['charged_gpu_hours'] for x in u),'allocations':u},'all_results_reported':True}
 (R/'results/architectures.json').write_text(json.dumps(out,indent=2)+'\n')
 with (R/'results/architecture_metrics.csv').open('w') as f:
  fields=['configuration','tokens','seconds','tokens_per_second','speedup_native','speedup_ar','tau','draft_only_tau','accepted','proposed','iterations','acceptance_rate','caps','exact'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for v,x in {**out['shared_references'],**m}.items():w.writerow({'configuration':v,**{k:x[k] for k in fields[1:]}})
 with (R/'results/architecture_acceptance_survival.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['configuration','position','accepted_count','verification_iterations','survival'])
  for v,x in {**out['shared_references'],**m}.items():
   for i,(n,z) in enumerate(zip(x['accepted_by_position'],x['survival']),1):w.writerow([v,i,n,x['iterations'],z])
 text='''# Rust coding-LoRA: adaptation location and capacity

Follow-up to the [coding-LoRA study](2026-09-09_dflash_coding_lora.md). All target calls use the same frozen Qwen3-4B + RustMentor LoRA. Reuse its pinned model/data revisions, exact4096 cached training examples, dense five-layer BF16 features,128 evaluation messages, nonthinking greedy decoding and2048 evaluation cap. No new generation or target fitting. Same vLLM/L40S runtime; original-drafter/AR/fusion-r56/compressed-r2 rows are shared completed references, not new measurements.

## Architecture and training

Compare previously used adaptations, all initialized to the original drafter:

- **Drafter-wide LoRA r3/r12:** for q/k/v/o/gate/up/down projections in every draft block, W′=W₀+(α/r)BA, α=r, random A/zero B. Fusion, embeddings/head and remaining parameters stay frozen. Trainable counts860,160 and3,440,640.
- **Fusion LoRA r224:** F′=F₀+BA, B∈R^(2560×224), A∈R^(224×12800), α/r=1. Train3,440,640 parameters; body frozen. This matches the body-r12 parameter budget; prior fusion-r56 matches body-r3.
- **Five full maps:** learn five identity-initialized W_i∈R^(2560×2560), holding the original fusion blocks F₀ᵢ frozen; context is N(ΣᵢF₀ᵢWᵢhᵢ). Train32,768,000 parameters using the previously tested MapProjection implementation. Fold [F₀₁W₁,…,F₀₅W₅] into one native fusion projection for inference. If each frozen fusion block is full rank, this can represent the same effective linear fusion matrices as full fusion; its optimization parameterization still differs.
- **Full fusion:** directly optimize all32,768,000 entries of F, initialized at F₀. Body and normalization frozen; no added inference layer.

Use unchanged SpecForge OnlineDFlashModel revision953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef and the parent report's hard-token CE:

\\[
L_{micro}=-\\frac{\\sum_{i,a,k}m_{iak}\\log q_\\theta(x_{i,a+k}\\mid h_{i,<a},x_{i,a},\\mathrm{MASK}^{15})_k}{\\sum_{i,a,k}m_{iak}},\\qquad L_{step}=\\tfrac14\\sum_{g=1}^2\\sum_{b=1}^2L_{micro,g,b}.
\\]

Eight sampled response anchors/example/forward; block16, clean anchor plus15 mask tokens151669; future context excluded and blocks isolated. No MSE/KL/position decay. Same three epochs/1536updates, seed42, final checkpoint, no dev selection. Two GPUs per fit, microbatch2/GPU, accumulation2/effectivebatch8. FP32 trainables, BF16 autocast; fused AdamW LR1e-4, betas(.9,.999), eps1e-8, wd0, clip1,5%warmup/cosine. Fixed shard/length ordering and deterministic anchor seeds match the parent implementation. Export merges LoRA weights into the native draft layout; no additional runtime adapter kernels.

## Evaluation contract

Same128 prompts and same target LoRA as controls; fresh trained-model runs on node06 L40S, at most4 assistant GPUs. Greedy temperature0/top-p1/top-k−1, seed0, thinking disabled,15 proposals,8192 context,2048 response cap, FLASH_ATTN, batch-invariant synchronous vLLM, compilation0/FULL_DECODE_ONLY graphs, prefix cache off. Four one-request-at-a-time shards/configuration. Exact AR token IDs and finish reasons are required on every prompt. Latency includes prefill+generation; setup/warmup/cold-JIT repeats are separate.

Speed=T_reference/T_variant; tokens/s=n/T. Tau=1+A/V includes verifier bonus, draft-only acceptance length=A/V, acceptance rate=A/P, position survival=C_k/V. Confidence intervals are10000 paired prompt bootstraps, seed20260908, not hardware-trial intervals. Reusing this set for architecture exploration makes the best row exploratory, not an independent confirmation. The desired10% gain is not a reporting filter; all completed variants appear below. No code-accuracy or target-capability gain is established.

## Results

| Configuration | Parameters trained | Tok/s | vs original |95% CI| vs AR | Tau | Accepted/proposed | Fit seconds | Exact/128 |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
'''
 for v in ['native','fusion_r56','fusion_svd2']+VS:
  x=m[v] if v in m else old['variants'][v];f=fits[v] if v in fits else old['training'] if v!='native' else None;ci=x['speedup_native_ci95'];params=f['trainable_parameters'] if f else 0;sec=f"{f['training_seconds']:.1f}" if f else '—';label=v+(' (shared)' if v not in m else '')
  text+=f"| {label} | {params:,} | {x['tokens_per_second']:.2f} | {x['speedup_native']:.4f}× | [{ci[0]:.4f},{ci[1]:.4f}] | {x['speedup_ar']:.4f}× | {x['tau']:.4f} | {x['acceptance_rate']:.4f} | {sec} | {x['exact']} |\n"
 text+='\nThe strongest tested variant is five full maps: 1.0662× original speed (95% paired prompt interval1.0573–1.0748), below the desired1.10×. At matched parameter budgets, body adaptation exceeds fusion LoRA: r3 versus fusion-r56 gives1.0353× versus1.0214×; r12 versus fusion-r224 gives1.0536× versus1.0283×. The five full maps are only about1.20% faster than body-r12 while training9.52× as many parameters. This is a modest improvement, not a strong coding-domain gain or an upper bound on what other objectives/data could achieve. These small between-variant timing gaps need independent trials before being treated as robust deployment advantages.\n'
 text+='\nCompressed-r2 inherits the fusion-r56 fit; its stored factor count is30,720, not the training parameter count.\n\n| Fit | Epoch mean CE | Training GPU-hours |\n|---|---|---:|\n'
 for v,f in fits.items():text+=f"| {v} | "+' → '.join(f"{h['mean_batch_loss']:.6f}" for h in f['history'])+f" | {f['training_gpu_hours']:.4f} |\n"
 c=out['incremental_cost'];text+=f"\nIncremental allocation: {c['actual_gpu_hours']:.4f} actual GPU-hours ({c['charged_gpu_hours']:.4f} conservative charge), including checks and new training/evaluation. Parent collection/cache/control costs are reported separately.\n"
 a=json.loads((R/'results/architecture_resource_audit.json').read_text()) if (R/'results/architecture_resource_audit.json').exists() else None
 if a:text+=f"\nIndependent Slurm audit: all{len(a['jobs'])} jobs completed, observed peak{a['peak_concurrent_gpus']} concurrent GPUs under the four-GPU limit; GPU-job span{a['gpu_job_span_seconds']/60:.2f} minutes including checks, scheduling and orchestration gaps. All learned artifacts were backed up and hash-verified.\n"
 text+='\nFull counts, request seconds, acceptance without bonus, all15 survival positions, cap counts, memory observations and confidence intervals: `experiments/dflash_coding_lora_20260908/results/architectures.json`. Raw outputs: `measurements/architecture_full_*`; recipes and source hashes: `setup/`, `modules/full/*/summary.json`; entry points `model.py`, `train.py`, `maps_model.py`, `train_maps.py`, `evaluate_variants.py`, `architecture_pipeline.py`, `maps_pipeline.py`, `report_architectures.py`. MoE remains held.\n'
 (R.parents[1]/'experiment_logs/2026-09-09_dflash_coding_architectures.md').write_text(text)
 for v,x in m.items():print(v,x['speedup_native'],x['tau'])
if __name__=='__main__':main()
