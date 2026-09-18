"""One study report; paired GPU-stratified timing comparisons, no accuracy labels."""
import json,hashlib,math,subprocess,time
from pathlib import Path
import numpy as np
R=Path('/tmp/yashas.kotre/spec_decode/experiments/dflash_rollout_length_20260905');P=R.with_name('dflash_transfer_cost_pilot_20260905')
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def compare(a,b):
 assert [x['group_id'] for x in a]==[x['group_id'] for x in b]
 at=np.array([x['wall_seconds'] for x in a]);bt=np.array([x['wall_seconds'] for x in b]);an=np.array([x['output_tokens'] for x in a]);bn=np.array([x['output_tokens'] for x in b]);labels=np.array([x['worker_index'] for x in a]);groups=[np.where(labels==w)[0] for w in [0,1]];rng=np.random.default_rng(42);ws=[];ns=[]
 for _ in range(5000):
  ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);ratio=at[ix].sum()/bt[ix].sum();ws.append(ratio);ns.append(ratio*bn[ix].sum()/an[ix].sum())
 return dict(wall_ratio=float(at.sum()/bt.sum()),wall_ci95=np.quantile(ws,[.025,.975]).tolist(),token_normalized_ratio=float(at.sum()/bt.sum()*bn.sum()/an.sum()),token_normalized_ci95=np.quantile(ns,[.025,.975]).tolist(),exact_output_agreement=sum(x['output_ids']==y['output_ids'] for x,y in zip(a,b)))
def main():
 modes=['native8','mapped512','mapped4096'];data={};summaries={};stats={}
 for mode in modes:
  data[mode]=[]
  for w in [0,1]:
   base=R/'evaluation'/('worker_'+str(w));a=rows(base/(mode+'-r0.jsonl'));s=read(base/(mode+'-r0.summary.json'));assert len(a)==64 and all(x['timing_valid'] for x in a);assert [x['index'] for x in a]==list(range(w,128,2));data[mode]+=a;summaries[f'{mode}_{w}']=s
  data[mode].sort(key=lambda x:x['index']);a=data[mode];sec=sum(x['wall_seconds'] for x in a);tokens=sum(x['output_tokens'] for x in a)
  stats[mode]=dict(prompts=len(a),request_seconds=sec,output_tokens=tokens,tokens_per_second=tokens/sec,truncation_fraction=sum(x['finish_reason']=='length' for x in a)/len(a),mean_output_tokens=tokens/len(a))
 for w in [0,1]:assert len({summaries[f'{m}_{w}']['gpu_after'][0]['device_uuid'] for m in modes})==1
 comparisons={'old512_over_new4096':compare(data['mapped512'],data['mapped4096']),'native_over_new4096':compare(data['native8'],data['mapped4096']),'native_over_old512':compare(data['native8'],data['mapped512'])}
 rollout_stats={}
 for split in ['train','dev']:
  a=[x for p in sorted((R/'common/rollouts'/split).glob('*.jsonl')) for x in rows(p)];assert len(a)==(16384 if split=='train' else 256)
  rollout_stats[split]=dict(problems=len(a),output_tokens=sum(len(x['output_ids']) for x in a),mean_output_tokens=float(np.mean([len(x['output_ids']) for x in a])),truncation_fraction=sum(x['finish_reason']=='length' for x in a)/len(a))
 # Stream checksums; full new features and tokens remain retained for retraining.
 files=[]
 for folder in ['features','common/rollouts']:
  for p in sorted((R/folder).rglob('*')):
   if p.is_file() and p.suffix in ['.pt','.jsonl','.json']:
    with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    files.append(dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=digest))
 (R/'features/retention_manifest.json').write_text(json.dumps(dict(files=files,no_cleanup=True,durable_backup=False,positions_per_sequence=32),indent=2))
 jobs=read(R/'setup/jobs.json');raw=subprocess.check_output(['sacct','-n','-P','-j',','.join(x['slurm_job_id'] for x in jobs),'--format=JobID,State,ElapsedRaw'],text=True);acc=[]
 for line in raw.splitlines():
  jid,state,secs,*_=line.split('|')
  if '.' not in jid:acc.append(dict(job_id=jid,state=state,elapsed_seconds=int(secs),charged_gpu_minutes=math.ceil(int(secs)/60)))
 result=dict(status='complete',config=read(R/'config.json'),stats=stats,comparisons=comparisons,rollout_stats=rollout_stats,fit=read(R/'variants/context_linear_16k/summary.json'),export=read(R/'variants/context_linear_16k/export.json'),worker_summaries=summaries,accounting=acc,total_gpu_hours=sum(x['charged_gpu_minutes'] for x in acc)/60,limitations=['128 previously inspected eval problems; exploratory comparison','BF16 output disagreement, no task accuracy equivalence claim','32 uniformly sampled positions span longer sequences','Intervals reflect prompt sampling, not training seed variance'])
 (R/'evaluation/summary.json').write_text(json.dumps(result,indent=2))
 lines=['# Rollout length increase study','','Training cap: 4096 versus previous512; identical16384 training problems,256 dev, C-only mapper,32 feature positions. Evaluation:128 prompts,16384-token cap, thinking disabled, vLLM, ordinary EOS. Native and both mapper checkpoints compared on the same GPU per prompt. No AR reruns.','','| Pipeline | Tokens/s | Mean output length | Truncated |','|---|---:|---:|---:|']
 for m,s in stats.items():lines.append(f'| {m} | {s["tokens_per_second"]:.2f} | {s["mean_output_tokens"]:.1f} | {s["truncation_fraction"]:.1%} |')
 lines+=['','Ratios above1 favor the denominator pipeline:']
 for k,v in comparisons.items():lines.append(f'- {k}: wall {v["wall_ratio"]:.4f}×,95% CI {v["wall_ci95"]}; token-normalized {v["token_normalized_ratio"]:.4f}×.')
 lines+=['','Run: '+str(R), 'Jobs: '+', '.join(x['slurm_job_id'] for x in jobs), 'Charged GPU-hours: '+str(result['total_gpu_hours']), '', 'Source/config/hashes, validation, full rollouts, paired sparse features, raw evaluation outputs and telemetry are retained in this family. See summary.json for exact provenance and timing. New captured vectors persist for retraining; scratch retention is not a durable backup.','','Limitations: '+ '; '.join(result['limitations'])+'.']
 (R/'evaluation/report.md').write_text('\n'.join(lines)+'\n');(R/'state.json').write_text(json.dumps({'phase':'complete','summary':'evaluation/summary.json'},indent=2))
if __name__=='__main__':main()
