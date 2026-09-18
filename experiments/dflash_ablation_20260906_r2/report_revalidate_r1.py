"""Independently audit raw tokens, preserve historical data and replace old tables."""
from pathlib import Path
import json,hashlib,shutil
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
def load(tag,label):
 rows=[];sources=[]
 for p in (R/'measurements'/tag).glob('worker_*/'+label+'-r0.jsonl'):
  rows += [json.loads(l) for l in p.read_text().splitlines()]
  sources.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 assert len(rows)==len({x['group_id'] for x in rows})==128
 return {x['group_id']:x for x in rows},sources

def main():
 ar,ars=load('equivalence_ar128','ar8');native,ns=load('equivalence_full','native8')
 manifest=json.loads((R/'setup/revalidate_full_contract.json').read_text())
 data={'ar8':ar,'native8':native};sources=ars+ns
 for label in manifest['scope']:
  data[label],src=load('revalidate_full',label);sources+=src
 for label,rows in data.items():
  assert rows.keys()==ar.keys()
  for k,x in rows.items():
   a=ar[k]
   assert x['prompt_ids']==a['prompt_ids'] and x['row_id']==a['row_id']
   assert x['output_ids']==a['output_ids'] and x['finish_reason']==a['finish_reason'],(label,k)
   assert x['timing_valid'] and x['output_tokens']==len(x['output_ids'])
 aws=sum(x['wall_seconds'] for x in ar.values());nws=sum(x['wall_seconds'] for x in native.values())
 table=[]
 for label,rows in data.items():
  wall=sum(x['wall_seconds'] for x in rows.values());tokens=sum(x['output_tokens'] for x in rows.values())
  steps=sum(x.get('verification_iterations',0) for x in rows.values());accepted=sum(x.get('accepted_draft_tokens',0) for x in rows.values())
  table.append(dict(name=label,count=128,exact_ar_match=128,tokens=tokens,request_seconds=wall,tokens_per_second=tokens/wall,speedup_vs_ar8=aws/wall,speedup_vs_native8=nws/wall,accepted_draft_tokens=accepted,verification_iterations=steps,acceptance_length=1+accepted/steps if steps else None))
 result=dict(status='corrected cross-size revalidation complete',contract=manifest,rows=table,sources=sources,limitations=['128 previously inspected prompts; one timing pass per mapper','Reused corrected AR8/native8 controls from separate allocations; no repeated-run significance claim','Exact output agreement on this workload is not a universal numerical guarantee','This 128-prompt revalidation does not validate historical 512-prompt claims'])
 budget=json.loads((ROOT/'turing_budget.json').read_text())
 jobs=json.loads((R/'setup/jobs.json').read_text());ids={x['slurm_job_id'] for x in jobs if x['stage'].startswith('revalidate_')}
 usage=[x for x in budget['usage_records'] if x['slurm_job_id'] in ids]
 result['revalidation_gpu_hours']=sum(x['charged_gpu_hours'] for x in usage);result['accounting']=usage
 (R/'results/revalidated_mappers.json').write_text(json.dumps(result,indent=2)+'\n')
 def replace_summary(path,rows):
  archive=path.parent/'superseded';archive.mkdir(exist_ok=True)
  dest=archive/(path.stem+'_before_revalidation.json')
  if not dest.exists():shutil.copy2(path,dest)
  path.write_text(json.dumps({**result,'rows':rows,'historical_training_and_cost_records':str(dest.relative_to(ROOT))},indent=2)+'\n')
 replace_summary(R/'results/summary.json',table)
 def md(rows):
  lines=['| Pipeline | Tokens/s | Speedup vs AR8 | Speedup vs native8 | Acceptance length | Exact AR match |','|---|---:|---:|---:|---:|---:|']
  for x in rows:
   a=f"{x['acceptance_length']:.3f}" if x['acceptance_length'] is not None else '—'
   lines.append(f"| {x['name']} | {x['tokens_per_second']:.2f} | {x['speedup_vs_ar8']:.3f}× | {x['speedup_vs_native8']:.3f}× | {a} | 128/128 |")
  return '\n'.join(lines)
 common='Corrected evaluation: the same 128 NuminaMath prompts, 2,048-token output cap, thinking disabled, greedy BF16 vLLM on L40S. Every pipeline agrees with AR8 on all 128 token sequences and finish reasons (124,899 output tokens). Existing checkpoint weights were retained. Native target operators, batch invariance, synchronous scheduling, FULL CUDA graphs and compilation mode 0. This uses the paper’s greedy settings, with declared backend/hardware/dataset/timing differences.\n\nSpeedup is the ratio of summed request wall times; values above 1 favor the row. Acceptance length is pooled 1 + accepted draft tokens / verification steps, including the bonus-token convention. Warmup and discarded cold retries are excluded. AR8/native8 are the saved corrected controls, not fresh concurrent reruns.\n\n'
 suffix='\n\nOne timing pass per mapper on previously inspected prompts; differences across allocations and run-to-run variability remain unmeasured. Historical reports and derived numbers are archived under `experiments/dflash_ablation_20260906_r2/results/superseded/`; raw generations are retained. Earlier differing-output speed claims are superseded. Full provenance and metrics: `experiments/dflash_ablation_20260906_r2/results/revalidated_mappers.json`. LoRA and live naive transfer are excluded.\n'
 sweep=[x for x in table if x['name'] not in ('mapped512','mapped4096')]
 (ROOT/'experiment_logs/2026-09-06_dflash_reduced_ablation.md').write_text('# Reduced DFlash cross-size ablation — corrected evaluation\n\n'+common+'Training unchanged: 17 interface fits forming 18 pipelines; 4,096 response-token cap, 25% persisted feature sampling, three epochs, final checkpoint, no dev selection. Original main training/evaluation cost: 5.117 GPU-hours. Revalidation cost across all 20 mapper pipelines: '+f"{result['revalidation_gpu_hours']:.3f}"+' GPU-hours.\n\n'+md(sweep)+suffix)
 legacy=[x for x in table if x['name'] in ('ar8','native8','mapped512','mapped4096')]
 family=ROOT/'experiments/dflash_rollout_length_20260905'
 replace_summary(family/'results/summary.json',legacy)
 (ROOT/'experiment_logs/2026-09-05_dflash_rollout_length.md').write_text('# Rollout length increase study — corrected evaluation\n\n'+common+'Training unchanged: 16,384 problems; 512 versus 4,096 response-token caps, 32 feature positions per example. The 4k generation produced 19,779,373 output tokens; fitting took 131.71 seconds (768 steps). The original study used 6.533333 GPU-hours.\n\n'+md(legacy)+suffix)
 pilot=[x for x in legacy if x['name']!='mapped4096']
 confirm=ROOT/'experiments/dflash_transfer_confirm512_20260905/results/summary.json'
 if confirm.exists():
  dest=confirm.parent/'superseded';dest.mkdir(exist_ok=True)
  old=dest/'summary_before_revalidation.json'
  if not old.exists():shutil.copy2(confirm,old)
  confirm.write_text(json.dumps(dict(status='Historical 512-prompt claims withdrawn; only saved mapper revalidated on 128 prompts',corrected_128_rows=pilot,historical_summary=str(old.relative_to(ROOT))),indent=2)+'\n')
 family=ROOT/'experiments/dflash_transfer_cost_pilot_20260905'
 replace_summary(family/'results/pilot_summary.json',pilot)
 (ROOT/'experiment_logs/2026-09-05_dflash_transfer_cost_pilot.md').write_text('# Qwen3 transfer pilot — artifact revalidation\n\n'+common+'The original 16,384-example, 512-token-training-cap C-only mapper is `mapped512`. Five linear context maps are folded into the original fusion; the target and source drafter remain frozen. Original best dev loss: 0.306424; original allocated cost including cancellations: 3.766667 GPU-hours. The table below evaluates that saved artifact under the corrected 2,048-token protocol; it does not retroactively describe the original 512-token evaluation. Historical 4B/naive measurements were not rerun.\n\n'+md(pilot)+suffix)
 (ROOT/'experiment_logs/2026-09-05_dflash_transfer_confirm512.md').write_text('# DFlash transfer: historical 512-prompt confirmation\n\nThe original 512-prompt speed claims are withdrawn pending an identical-output evaluation at that size. The same saved mapper has now been revalidated on 128 prompts only; this is not a 512-prompt rerun. Original raw files and report are retained.\n\n'+common+md(pilot)+suffix)
 print(json.dumps({'pipelines':len(manifest['scope']),'exact_match':'128/128 each','gpu_hours':result['revalidation_gpu_hours']},indent=2))
if __name__=='__main__':main()
