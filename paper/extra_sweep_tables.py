import runpy,json
from pathlib import Path
m=runpy.run_path(str(Path(__file__).with_name('generate_sweep.py')));table=m['table'];num=m['num'];P=Path(__file__).resolve().parent;R=P.parent
for d in ['math','nanocoder']:
 g=json.loads((R/f'experiments/dflash_ready_20260913/results/{d}_geometry.json').read_text());a=json.loads((R/f'experiments/dflash_ready_20260913/results/{d}_gradient_analysis.json').read_text())
 rows=[]
 for x in g['layers']:
  rows.append([x['layer'],num(max(x['W_singular_values']),3),num(min(x['W_singular_values']),3),num(x['condition_number'],0),x['subspace_rank'],num(x['overlap'],4),num(x['random_overlap'],4)])
 table(f'geometry_{d}.tex',f'{d}: per-stream geometry on 1,024 training positions. Condition number belongs to frozen fusion; overlap compares the recorded leading subspaces.', ['Stream',r'$\sigma_{max}(W)$',r'$\sigma_{min}(W)$',r'$\kappa(F_i)$','Rank','Overlap','Random'],rows)
 rows=[]
 for x in a['layers']:
  e=x['fusion_output_top_subspace_energy']
  rows.append([x['layer'],f"{x['sgd_identity_relative_error']:.1e}",num(x['adam_effective_update_cosine'],3),num(x['adam_effective_update_norm_ratio'],2),num(x['w_update_descent_cosine'],3),num(x['direct_update_descent_cosine'],3)]+[num(e[str(k)]['w_update'],3)+'/'+num(e[str(k)]['direct_update'],3) for k in [16,64,256]])
 table(f'gradient_{d}.tex',f'{d}: actual AUF-gradient coordinate diagnostic. Energy columns show W/direct update fractions in fusion output singular subspaces. One zero-moment step, not optimizer continuation.', ['Stream','SGD error','Adam cos.','Norm ratio','W descent','Direct descent','E16','E64','E256'],rows)
 for k,v in [('geometry',g),('gradient',a)]: (P/f'data/sweep/{d}_{k}.json').write_text(json.dumps(v,indent=2))
for d in ['math','kicad','nanocoder']:
 rows=[]
 for x in [x for x in m['scale'] if x['domain']==d]:
  rows.append([x['loss'],m['names'][x['architecture']],x['examples'],x['anchors'],num(x['native_gain_ci95'][0])+' / '+num(x['native_gain_ci95'][1]),num(x['summed_latency_reduction_pct']),num(x['summed_latency_reduction_ci95'][0])+' / '+num(x['summed_latency_reduction_ci95'][1]),num(x['evaluation_gpu_hours'],4)])
 table(f'uncertainty_{d}.tex',f'{d}: paired-prompt 95\% bootstrap intervals; evaluation GPU-hours. These quantify prompt variability, not training-seed or hardware-repeat variability.', ['Loss','Arch.','N','A','TPS gain CI','Latency reduction','Latency CI','Eval GPU h'],rows,'llrrlrlr')
# Exact asset pins, no large weights copied.
paths=['model_staging/qwen3_4b_math_lora_20260906/manifest.json','model_staging/nanocoder_v1/setup/manifest.json','model_staging/qwen3_8b_loras/codealpaca/download_manifest.json','model_staging/qwen3_8b_loras/gsm8k_sumit_seed0/download_manifest.json','model_staging/dflash_qwen3_8b/target/download_manifest.json','model_staging/dflash_qwen3_8b/draft/download_manifest.json']
assets={p:json.loads((R/p).read_text()) for p in paths};(P/'data/sweep/assets.json').write_text(json.dumps(assets,indent=2))
# Retain all measured scalar fields from source summaries, beyond displayed columns.
for rel in m['sources']:
 if '/results/' in rel and rel.endswith('.json') and not rel.endswith('/probes.json'):
  src=R/rel;dst=P/'data/sweep/source_results'/src.parent.parent.name/src.name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(src.read_bytes())
# Output-matched five-map campaign: do not merge with Transformers rates.
import hashlib
path=R/'experiments/dflash_auf_scaling_20260912/results/summary.json'
verified=json.loads(path.read_text());assert len(verified)==24 and all(v['exact']==128 for v in verified)
(P/'data/sweep/verified_vllm_scaling.json').write_text(json.dumps(verified,indent=2))
rows=[]
for v in verified:
 rows.append([m['dom'][v['domain']],v['presentations'],v['unique_examples'],v['anchors'],num(v['speedup_vs_native'],4),num(v['acceptance'],4),num(v['training_seconds'],2),v['exact']])
table('verified_vllm_scaling.tex','All 24 output-matched five-map vLLM cells. Speed is inherited native summed time divided by mapped summed time; fit seconds exclude cache preparation. Exact counts refer to the saved selected-target output and finish reference. This is not the 96-cell Transformers campaign.', ['Domain','Presented','Unique','Anchors','Speed/native',r'$\tau$','Fit s','Exact'],rows,'lrrrrrrr')
(P/'data/sweep/interpretation_provenance.json').write_text(json.dumps({'canonical_document':'wmech.md','sha256':hashlib.sha256((R/'wmech.md').read_bytes()).hexdigest(),'paper_sections':['Mechanism','Mechanistic protocols and complete interventions'],'scope':'Five-map AUF mechanism interpretation; rank-56 evidence explicitly separate; Phase 2 excluded','verified_vllm_scaling_source':str(path.relative_to(R)),'verified_vllm_scaling_sha256':hashlib.sha256(path.read_bytes()).hexdigest()},indent=2))
