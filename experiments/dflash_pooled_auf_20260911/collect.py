"""Aggregate only complete, exact workloads; preserve inherited controls explicitly."""
from pathlib import Path
import json,numpy as np
R=Path(__file__).resolve().parent
fit=json.loads((R/'modules/full/fusion_r56/summary.json').read_text());assert fit['optimizer_steps']==6000
router=json.loads((R/'setup/router_fit.json').read_text())
for policy in ['oracle','learned']:
 inherited=json.loads((R/'setup'/f'inherited_{policy}.json').read_text());metrics=[];comparisons=[]
 for rep in range(2):
  refs=json.loads((R/'setup'/f'requests_{policy}_trial{rep}.json').read_text())['full'];fresh={}
  for mode in ['pooled','ar']:
   x=json.loads((R/'measurements'/f'trial{rep}_full_{policy}_{mode}_c12.json').read_text())
   assert x['complete'] and not x['disagreements'] and x['jit_events_during_measurement']==0 and len(x['rows'])==384
   assert x['after']['worker'][0]['device']=='NVIDIA L40S'
   for ref,row in zip(refs,x['rows']):assert (ref['domain'],ref['group_id'],ref['reference_ids'],ref['reference_finish'])==(row['selected_domain'],row['group_id'],row['output_ids'],row['finish_reason'])
   m={'repeat':rep,'mode':mode,'measurement':'new','seconds':x['elapsed_seconds'],'tokens':sum(len(r['output_ids']) for r in x['rows']),'tau':None,'accepted_proposed':None,'survival':None,'allocated_GiB':x['after']['worker'][0]['allocated_bytes']/2**30}
   m['tokens_per_second']=m['tokens']/m['seconds']
   if mode=='pooled':
    a=x['after']['counts'];b=x['before']['counts'];A=a['num_accepted_tokens']-b['num_accepted_tokens'];V=a['num_drafts']-b['num_drafts'];P=a['num_draft_tokens']-b['num_draft_tokens'];pos=np.array(a['num_accepted_tokens_per_pos'])-b['num_accepted_tokens_per_pos'];assert A==sum(pos)
    m.update(tau=1+A/V,accepted_proposed=A/P,accepted=A,proposed=P,iterations=V,survival=(pos/V).tolist())
   for key in ['seconds','ttft_seconds','tpot_seconds','route_seconds','render_seconds']:
    for q in [.5,.95]:m[key+'_p'+str(int(q*100))]=float(np.quantile([r[key] for r in x['rows']],q))
   m['per_source_domain']=[{'domain':d,'requests':sum(r['source_domain']==i for r in refs),'summed_latency':sum(z['seconds'] for r,z in zip(refs,x['rows']) if r['source_domain']==i),'output_tokens':sum(len(z['output_ids']) for r,z in zip(refs,x['rows']) if r['source_domain']==i)} for i,d in enumerate(['math','kicad','nanocoder'])]
   fresh[mode]=m;metrics.append(m)
  old={m['mode']:m for m in inherited['metrics'] if m['repeat']==rep}
  assert fresh['pooled']['tokens']==fresh['ar']['tokens']==old['native']['tokens']==old['mapped']['tokens']
  comparisons.append({'repeat':rep,'pooled_vs_fresh_AR':fresh['pooled']['tokens_per_second']/fresh['ar']['tokens_per_second'],'pooled_vs_inherited_native':fresh['pooled']['tokens_per_second']/old['native']['tokens_per_second'],'pooled_vs_inherited_separate':fresh['pooled']['tokens_per_second']/old['mapped']['tokens_per_second'],'inherited_separate_vs_fresh_AR':old['mapped']['tokens_per_second']/fresh['ar']['tokens_per_second'],'inherited_native_vs_fresh_AR':old['native']['tokens_per_second']/fresh['ar']['tokens_per_second']})
 out={'complete':True,'policy':policy,'exact_new_requests':1536,'metrics':metrics,'comparisons':comparisons,'pooled_fit':fit,'router_reused':router,'inherited':inherited,'limitations':'Native/three-separate controls are inherited, not contemporaneously timed. All request files/orders/caps unchanged. Router is unchanged source-domain classifier. Pooled schedule matches per-domain exposures/LR, shared AdamW state is intentionally different. No accuracy improvement inferred.'}
 (R/'results'/f'{policy}.json').write_text(json.dumps(out,indent=2)+'\n')
 title='Explicit-ID mixture' if policy=='oracle' else 'Learned target router'
 lines=['# Pooled AUF mapper: '+title,'','One fusion-r56 alpha56 shared across GSM8K,KiCad,NanoCoder; target LoRAs active. Native and three-separate controls inherited from dflash_auf_serving_20260911, unchanged exact request manifests. New pooled and AR measurements:12clients,128requests/domain,2repeats,greedy/nonthinking,caps2048/8192/2048. Router reused without training.','',
 'Train on the exact union:4096 unique examples/domain,4096 response cap,dense feature cache with8 sampled anchors and15 mask labels. AUF L=sum(m*w*CE)/sum(m*w), detached strict-prefix correctness including first failure. Same native random-A/zero-B initialization,860160 parameters; target/body/norm/embed/head frozen. Round-robin domain-homogeneous global batches8 on2GPUs,microbatch2,accum2. Preserve per-domain shuffle/anchor seeds. Each domain gets2000 updates/16000presentations; pooled optimizer takes6000steps/48000presentations. Each triplet shares the original domain learning rate:100 warmup then cosine over2000 domain steps,peak1e-4;AdamW(.9,.999),eps1e-8,wd0,clip1. Shared optimizer history differs intentionally. Final checkpoint folded into BF16 fusion, no routing overhead for the pooled draft correction.','',
 f"Pooled training: {fit['training_seconds']/60:.2f} wall minutes on2GPUs, {fit['training_gpu_hours']:.4f}GPU-hours. Separate mapper fitting inherited: math3.83,KiCad10.51,NanoCoder4.54 minutes on2GPUs. Router fitting inherited0.944CPU seconds; no refit. Data generation/capture excluded from fit times.",'','| Repeat | Mode | Tokens/s | Acceptance length | Speed vs fresh AR | Fit wall min (2 GPUs) |','|---|---|---:|---:|---:|---:|']
 for rep in range(2):
  ar=next(m for m in metrics if m['repeat']==rep and m['mode']=='ar')['tokens_per_second']
  for mode in ['native','mapped','pooled','ar']:
   m=next(m for m in (inherited['metrics'] if mode in ['native','mapped'] else metrics) if m['repeat']==rep and m['mode']==mode)
   label={'native':'native (inherited)','mapped':'three separate (inherited)','pooled':'one pooled','ar':'AR'}[mode];tau='—' if m.get('tau') is None else f"{m['tau']:.4f}"
   cost={'native':'—','mapped':'3.83 /10.51 /4.54','pooled':f"{fit['training_seconds']/60:.2f}",'ar':'—'}[mode]
   lines.append(f"| {rep} | {label} | {m['tokens_per_second']:.2f} | {tau} | {m['tokens_per_second']/ar:.4f} | {cost} |")
 lines+=['','All1536 new outputs and finish reasons match existing selected-target AR references; AR mode has no draft model. Throughput includes workload drain; load/warmup/JIT excluded and retained separately. Counters,full15-position survival,TTFT/TPOT/latency/memory,source-domain router accuracy and per-domain latency are in results/'+policy+'.json. Cross-trial ratios using inherited controls are not paired hardware-repeat estimates. Equal requests are not equal tokens/compute.','',json.dumps(comparisons,indent=2)]
 name='2026-09-11_dflash_pooled_'+('mixture' if policy=='oracle' else 'target_router')+'.md'
 (R/'results'/name).write_text('\n'.join(lines)+'\n')
 log=R.parents[1]/'experiment_logs';log.mkdir(exist_ok=True);(log/name).write_text('\n'.join(lines)+'\n')
(R/'results/COMPLETE.json').write_text(json.dumps({'complete':True,'exact_new_requests':3072,'pooled_training_updates':6000,'router_retrained':False},indent=2)+'\n')
print('COMPLETE pooled/AR explicit and learned deployment',flush=True)
