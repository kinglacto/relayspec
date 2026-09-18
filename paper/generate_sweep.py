"""Freeze the Sept12–13 study into auditable LaTeX tables; never launch jobs."""
from pathlib import Path
import json,hashlib,statistics,re,math
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'paper';G=P/'generated/sweep';D=P/'data/sweep';G.mkdir(parents=True,exist_ok=True);D.mkdir(parents=True,exist_ok=True)
sources={}
def read(rel):
 p=ROOT/rel;sources[rel]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
def esc(v):
 s=str(v)
 for a,b in [('\\',r'\textbackslash{}'),('_',r'\_'),('%',r'\%'),('&',r'\&'),('#',r'\#')]:s=s.replace(a,b)
 return s
names={'maps_full':'Five W','maps':'Five W','body_r128':'Body r128','body':'Body r128','fusion_delta':r'Fusion $\Delta F$','maps_r28':'Five BA-28','maps_r56':'Five BA-56','maps_r128':'Five BA-128','joint':'Joint W','ar':'AR','native':'DFlash','mapped':'Five W','eagle3':'EAGLE-3','eagle_ar':'EAGLE AR'}
dom={'math':'GSM8K','kicad':'KiCad','nanocoder':'NanoCoder','codealpaca':'CodeAlpaca'}
def num(x,n=2):return '' if x is None else f'{x:.{n}f}'
def table(file,caption,headers,rows,cols=None):
 cols=cols or 'l'+'r'*(len(headers)-1)
 s=r'\begingroup\scriptsize\setlength{\tabcolsep}{3pt}'+'\n'+r'\begin{longtable}{'+cols+'}\n'+r'\caption{'+caption+r'}\\'+'\n'+r'\toprule'+'\n'+' & '.join(headers)+r' \\ \midrule'+'\n'+r'\endfirsthead'+'\n'+r'\toprule'+'\n'+' & '.join(headers)+r' \\ \midrule'+'\n'+r'\endhead'+'\n'
 for row in rows:s+=' & '.join(str(v) for v in row)+r' \\'+'\n'
 s+=r'\bottomrule\end{longtable}\endgroup'+'\n';(G/file).write_text(s)
base=read('experiments/dflash_transformers_20260912/results/rerun_table.json');ce=read('experiments/dflash_decay32_20260912/results/table.json');joint=read('experiments/dflash_jointw32_20260912/results/table.json')
abl=[]
for x in base:
 if x['method'] in ['ar','native']:continue
 if not x['complete']:continue
 abl.append(dict(domain=x['domain'],loss='AUF',arch=x['method'],tps=x['tokens_per_second'],gain=100*(x['tps_speedup_vs_native']-1),ar=x['tps_speedup_vs_ar'],accept=x['mean_acceptance_length'],params=x['trainable_parameters'],fit=x['original_fit_seconds'],gpuh=x['original_fit_gpu_hours']))
for x in ce+joint:
 kind=x['architecture'];isjoint=kind.startswith('joint');abl.append(dict(domain=x['domain'],loss='AUF' if kind=='joint_auf' else 'Decay',arch='joint' if isjoint else kind,tps=x['mean_rollout_tps'],gain=x['speedup_pct_vs_native'],ar=1+x['speedup_pct_vs_ar']/100,accept=x['acceptance_length'],params=x['trainable_parameters'] if 'trainable_parameters' in x else (163840000 if isjoint else next(y['trainable_parameters'] for y in base if y['method']==kind)),fit=x['training_seconds'],gpuh=x['training_gpu_hours']))
assert len(abl)==42 and len({(x['domain'],x['loss'],x['arch']) for x in abl})==42
for d in dom:
 if d=='codealpaca':continue
 rows=[]
 for loss in ['AUF','Decay']:
  for x in sorted([a for a in abl if a['domain']==d and a['loss']==loss],key=lambda x:-x['gain']):rows.append([loss,names[x['arch']],num(x['tps']),num(x['gain']),num(x['ar'],3),num(x['accept'],3),num(x['params']/1e6,3),num(x['fit']/60),num(x['gpuh'],4)])
 table('ablation_'+d+'.tex',dom[d]+': all matched architecture/loss cells. Gain is percent over native DFlash; parameters are millions of fitted parameters; fitting excludes cache construction.', ['Loss','Architecture','TPS','Gain (\%)',r'$\times$ AR',r'$\tau$','M params','Fit min','GPU h'],rows,'llrrrrrrr')
rows=[]
for d in ['math','kicad','nanocoder']:
 xs={x['method']:x for x in base if x['domain']==d}
 rows.append([dom[d],num(xs['ar']['tokens_per_second']),num(xs['native']['tokens_per_second']),num(xs['native']['mean_acceptance_length'],3),num(xs['native']['tps_speedup_vs_ar'],3)])
table('controls.tex','Standalone Transformers controls on128 prompts per domain. No adaptation fitting.', ['Domain','AR TPS','DFlash TPS',r'DFlash $\tau$',r'DFlash $\times$ AR'],rows)
rows=[]
for d in ['math','kicad','nanocoder']:
 a={(x['loss'],x['arch']):x for x in abl if x['domain']==d}
 rows.append([dom[d]]+[num(a[(l,k)]['gain']) for l,k in [('AUF','maps_full'),('Decay','maps_full'),('AUF','body_r128'),('Decay','body_r128'),('AUF','fusion_delta')]]+[num(a[('AUF','maps_full')]['fit']/60)])
table('main_arch.tex','Matched32-anchor,one-epoch results: gain (percent) over native DFlash. All use4,096 training examples. Body r128 is a genuine competing baseline.', ['Domain','W/AUF','W/Decay','Body/AUF','Body/Decay',r'$\Delta F$/AUF','W fit min'],rows)
scale=read('experiments/dflash_scaling_decay_20260913/results/paired_analysis.json')['rows'];assert len(scale)==96
for d in ['math','kicad','nanocoder']:
 rows=[]
 for x in sorted([x for x in scale if x['domain']==d],key=lambda x:(x['loss'],x['architecture'],x['examples'],x['anchors'])):
  b=next(y for y in base if y['domain']==d and y['method']=='ar')
  rows.append([x['loss'].replace('decay7','Decay'),names[x['architecture']],str(x['examples']),str(x['anchors']),num(x['mean_rollout_tps']),num(x['speedup_pct_vs_native']),num(x['mean_rollout_tps']/b['tokens_per_second'],3),num(x.get('acceptance',x.get('acceptance_length')),3),num(x['training_seconds']/60),num(x['training_gpu_hours'],4)])
 table('scaling_'+d+'.tex',dom[d]+': complete anchor/data scaling. One epoch;4,096-by32 cells are reused. Parameters:32.768M (W) or36.700M (body).', ['Loss','Arch.','Examples','Anchors','TPS','Gain (\%)',r'$\times$ AR',r'$\tau$','Fit min','GPU h'],rows,'llrrrrrrrr')
serv=read('experiments/dflash_portable_deployment_20260913/results/comparison.json')
assert len([x for x in serv if x['size']=='qwen8b'])==24
for size in ['qwen4b','qwen8b']:
 ss=[dict(x) for x in serv if x['size']==size]
 rr=[];op=[]
 for x in sorted(ss,key=lambda x:(x['policy'],x['concurrency'],x['method'])):
  fit=('2.66/5.32/2.76' if size=='qwen4b' else '4.06/4.02') if x['method']=='mapped' else '0'
  rr.append([x['policy'],str(x['concurrency']),names[x['method']],num(x['mean_request_tps']),num(x['gain_pct_vs_native']),num(None if x['gain_pct_vs_ar'] is None else 1+x['gain_pct_vs_ar']/100,3),num(x.get('acceptance',x.get('acceptance_length')),3),fit])
  op.append([x['policy'],str(x['concurrency']),names[x['method']],num(x['aggregate_serving_tps']),num(x['mean_latency_seconds'],3),num(1000*x['mean_ttft_seconds']),num(1000*x['mean_tpot_seconds']),num(x['reserved_bytes']/2**30),num(x['workload_seconds']/60)])
 table('serving_'+size+'.tex',size.replace('qwen','Qwen3-')+' serving: primary per-request throughput. Fit times are per-domain minutes, not one pooled fitting cost. Explicit capacity32 except the4B12-client reference (capacity12); router capacity12.', ['Routing','Clients','Method','Mean TPS','Gain (\%)',r'$\times$ AR',r'$\tau$','Fit min/domain'],rr,'lrlrrrrl')
 table('operational_'+size+'.tex','Serving operational metrics. TTFT/TPOT in milliseconds; memory is allocator reserved GiB, not peak model size. Fitting costs are in the preceding table.', ['Routing','Clients','Method','Aggregate TPS','Latency s','TTFT ms','TPOT ms','GiB','Eval min'],op,'lrlrrrrrr')
rows=[]
for size in ['qwen4b','qwen8b']:
 for c in [1,4,8,16,32]:
  x=next(x for x in serv if x['size']==size and x['policy']=='oracle' and x['concurrency']==c and x['method']=='mapped')
  n=next(x for x in serv if x['size']==size and x['policy']=='oracle' and x['concurrency']==c and x['method']=='native')
  rows.append([size[-2:].upper(),str(c),num(x['gain_pct_vs_native']),num(n['aggregate_serving_tps']),num(x['aggregate_serving_tps']),num(100*(x['aggregate_serving_tps']/n['aggregate_serving_tps']-1))])
table('main_serving.tex','Optimized five-map explicit-ID serving, one L40S. Mean-request gain and aggregate gain differ; outputs are not equal across methods. Same fits at every concurrency (4B:2.66/5.32/2.76min;8B:4.06/4.02min).', ['Target','Clients','Mean gain (\%)','Native agg. TPS','W agg. TPS','Agg. gain (\%)'],rows,'lrrrrr')
eight=read('experiments/dflash_qwen8b_20260913/results/standalone.json');assert len(eight)==10
rows=[[dom[x['domain']],names[x['method']],num(x['mean_rollout_tps']),num(100*(x['speedup_vs_native']-1)),num(x['speedup_vs_ar'],3),num(x.get('acceptance',x.get('acceptance_length')),3),num(x['mapper_training_seconds']/60),num(x['trainable_parameters']/1e6,3)] for x in eight]
table('eight_standalone.tex','8B standalone. EAGLE uses its own AR companion. Five-W has83.886M fitted parameters.', ['Domain','Method','TPS','Gain (\%)',r'$\times$ AR',r'$\tau$','Fit min','M params'],rows,'llrrrrrr')
eagle=[]
for size,ds in [('qwen4b',['math','kicad','nanocoder']),('qwen8b',['math','codealpaca'])]:
 for d in ds:
  a=read(f'experiments/dflash_ready_20260913/measurements/{size}_{d}_eagle_ar_full_part0.json');b=read(f'experiments/dflash_ready_20260913/measurements/{size}_{d}_eagle3_full_part0.json');assert a['complete'] and b['complete']
  at=statistics.mean(len(v['output_ids'])/v['seconds'] for v in a['rows']);bt=statistics.mean(len(v['output_ids'])/v['seconds'] for v in b['rows']);acc=sum(v['accepted_new_tokens_upstream'] for v in b['rows'])/sum(v['verification_steps'] for v in b['rows']);eagle.append([size[-2:].upper(),dom[d],num(at),num(bt),num(bt/at,3),num(acc,3),'0'])
table('eagle.tex','EAGLE-3 standalone and its AR companion. Published draft weights; no adaptation fit. Tree60/depth7/top-k10 differs from vLLM\'s3 speculative-token configuration.', ['Size','Domain','AR TPS','EAGLE TPS',r'$\times$ AR',r'$\tau$','Fit min'],eagle,'llrrrrr')
probes=read('experiments/dflash_ready_20260913/results/probes.json');probes=[x for x in probes if x['domain']!='kicad']
fits={'math':2.66262655,'nanocoder':2.75611042};aliases={}
pt=read('experiments/dflash_ready_20260913/setup/probe_tasks.json')
for t in pt['tasks']:
 if t.get('stage')=='intervention':aliases[t['name']]=t
# Dynamic decompositions require dynamic endpoints. Preserve source summaries;
# derive paper-only metrics and paired intervals from the original request rows.
import numpy as np
for d in ['math','nanocoder']:
 hooks={aliases[x['intervention']]['options']['hook']:x for x in probes if x['domain']==d and 'hook' in aliases.get(x['intervention'],{}).get('options',{})}
 raw={}
 for mode,x in hooks.items():
  requests={}
  for rel in x['source_files']:
   measurement=read('experiments/dflash_ready_20260913/'+rel)
   for row in measurement['methods']['probe']:
    assert row['group_id'] not in requests
    requests[row['group_id']]=row
  assert len(requests)==128
  assert math.isclose(sum(v['seconds'] for v in requests.values()),x['total_seconds'],rel_tol=1e-12)
  raw[mode]=requests
 ids=sorted(raw['native'])
 assert all(set(v)==set(ids) for v in raw.values())
 t0=np.array([raw['native'][i]['seconds'] for i in ids]);tf=np.array([raw['full'][i]['seconds'] for i in ids])
 ind=np.random.default_rng(42).integers(0,len(ids),(2000,len(ids)))
 bden=(t0-tf)[ind].sum(1);valid=bden>0
 for mode,x in hooks.items():
  t=np.array([raw[mode][i]['seconds'] for i in ids])
  x['source_static_reference_metrics']={k:x[k] for k in ['gain_pct_vs_native','retained_latency_reduction','retention_ci95','bootstrap_positive_denominator_fraction']}
  x['reference_group']='dynamic hook native/full'
  x['gain_pct_vs_native']=100*(x['mean_rollout_tps']/hooks['native']['mean_rollout_tps']-1)
  x['retained_latency_reduction']=float((t0-t).sum()/(t0-tf).sum())
  ratios=(t0-t)[ind].sum(1)[valid]/bden[valid]
  x['retention_ci95']=np.quantile(ratios,[.025,.975]).tolist()
  x['bootstrap_positive_denominator_fraction']=float(valid.mean())
for d in ['math','nanocoder']:
 rr=[]
 for x in sorted([x for x in probes if x['domain']==d],key=lambda x:x['intervention']):
  repeat=re.match(re.escape(d)+r'_repeat(\d+)_(.*)',x['intervention'])
  key=repeat.group(2) if repeat else x['intervention']; t=aliases.get(key)
  fit=fits[d]
  if t:
   cmd=t['export'];name=cmd[cmd.index('--kind')+1];fit=float(cmd[cmd.index('--training-seconds')+1])/60
   name+=' '+', '.join(f'{k}={v}' for k,v in t.get('options',{}).items())
  else:name=key.removeprefix(d+'_')
  native=key.endswith('1_native')
  if repeat:name+=f' (repeat {repeat.group(1)})'
  rr.append([esc(name),num(x['mean_rollout_tps']),num(x['gain_pct_vs_native']),num(x.get('acceptance',x.get('acceptance_length')),3),num(x['retained_latency_reduction'],3),num(x['retention_ci95'][0],3)+'--'+num(x['retention_ci95'][1],3),num(0 if native else fit)])
 table('probes_'+d+'.tex',dom[d]+': every completed live intervention. Hook rows use dynamic native/full references for gain and retention; static rows use static references, and repeat rows their own round. Retention is a fraction (1 means 100\%). Intervals resample prompts, not timing runs. Static variants use dense fusion; fitted interventions inherit32.768M parameters.', ['Intervention','TPS','Gain (\%)',r'$\tau$','Retention','95\% CI','Fit min'],rr,'p{0.31\\linewidth}rrrrlr')
# Keep source hashes and every underlying metric (not only rounded printed numbers).
snapshot=dict(ablation=abl,scaling=scale,serving=serv,eight_standalone=eight,probes=probes,sources=sources,exclusions=['KiCad probes','all scaling repeat measurements'],deferred=['A100','DGX Spark'])
(D/'evidence.json').write_text(json.dumps(snapshot,indent=2));(D/'source_hashes.json').write_text(json.dumps(sources,indent=2))
print('Evidence:',len(abl),'ablation,',len(scale),'scaling,',len(serv),'serving,',len(probes),'probes')
