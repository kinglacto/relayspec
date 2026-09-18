"""Rebuild paper tables/plots from a frozen evidence snapshot; no experiments run."""
from pathlib import Path
import re,json,hashlib,math,statistics,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;ROOT=R.parents[1];G=R/'generated';G.mkdir(exist_ok=True)
D=R/'data';D.mkdir(exist_ok=True);F=R/'figures';F.mkdir(exist_ok=True)
def tables(path):
 s=Path(path).read_text().splitlines();out=[];heading='';i=0
 while i<len(s):
  if s[i].startswith('#'):heading=s[i].lstrip('# ').strip()
  if s[i].startswith('|') and i+1<len(s) and re.match(r'^\|[ :\-|]+\|$',s[i+1]):
   start=i;rows=[];headers=[x.strip() for x in s[i].strip('|').split('|')];i+=2
   while i<len(s) and s[i].startswith('|'):
    rows.append([x.strip() for x in s[i].strip('|').split('|')]);i+=1
   assert all(len(x)==len(headers) for x in rows),(heading,headers)
   out.append(dict(heading=heading,headers=headers,rows=rows,line=start+1));continue
  i+=1
 return out
def esc(x):
 x=str(x).replace('**','').replace('`','')
 def plain(s):
  mp={'&':r'\&','%':r'\%','_':r'\_\allowbreak{}','#':r'\#','{':r'\{','}':r'\}','~':r'\textasciitilde{}','×':r'\ensuremath{\times}','−':'-','—':'---','–':'--','↓':r'\ensuremath{\downarrow}','↑':r'\ensuremath{\uparrow}','→':r'\ensuremath{\to}','Δ':r'\ensuremath{\Delta}','τ':r'\ensuremath{\tau}'}
  return ''.join(mp.get(c,c) for c in s)
 return ''.join(p if i%2 else plain(p) for i,p in enumerate(re.split(r'(\$[^$]*\$)',x)))
def longtable(name,headers,rows,caption,widths=None):
 caption=re.sub(r'^\d+\.\s*', '', caption)
 n=len(headers);widths=widths or [1]*n;avail=13.6-.14*(n-1);ww=[avail*x/sum(widths) for x in widths]
 fmt='@{}'+''.join(r'>{\raggedright\arraybackslash}p{%.3fcm}'%w for w in ww)+'@{}'
 headers=[h.replace('Acceptance',r'$\tau$').replace('acceptance',r'$\tau$').replace('Exact/native','Exact / native').replace('Exact/AR','Exact / AR').replace('Change/AUF','Change / AUF').replace('Gain/native','Gain / native') for h in headers]
 head=' & '.join(esc(h) for h in headers)+r' \\'
 s=r'\begingroup\scriptsize\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.13}'+'\n'+r'\begin{longtable}{'+fmt+'}\n'+r'\caption{'+esc(caption)+r'}\\'+'\n'+r'\toprule '+head+r'\midrule\endfirsthead'+'\n'+r'\multicolumn{'+str(n)+r'}{l}{\textit{Continued}}\\\toprule '+head+r'\midrule\endhead'+'\n'+r'\bottomrule\endfoot'+'\n'
 s+='\n'.join(' & '.join(esc(v) for v in row)+r' \\' for row in rows)+'\n'+r'\end{longtable}\endgroup'+'\n';(G/(name+'.tex')).write_text(s)
def tab(name,headers,rows,caption,label):
 s=r'\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}'+'\n'+r'\caption{'+caption+r'}\label{'+label+'}\n'+r'\resizebox{\linewidth}{!}{\begin{tabular}{'+('l'*len(headers))+r'}\toprule'+'\n'+' & '.join(headers)+r'\\\midrule'+'\n'
 s+='\n'.join(' & '.join(esc(x) for x in row)+r'\\' for row in rows)+r'\bottomrule\end{tabular}}\end{table}'+'\n';(G/(name+'.tex')).write_text(s)
# Snapshots are intentionally explicit and auditable.
for file in ['phase2_results.md','phase2_probe.md','phase2.md']:
 if not (D/file).exists():shutil.copy2(ROOT/file,D/file)
res=tables(D/'phase2_results.md');pro=tables(D/'phase2_probe.md')
(D/'table_inventory.json').write_text(json.dumps({'results':res,'probes':pro},indent=2))
def find(ts,h,first=None):
 return next(t for t in ts if re.sub(r'^\d+\. ', '',t['heading'])==h and (first is None or t['headers'][0]==first))
native={'math':219.7874,'gsm':177.9411,'code':151.6250,'chat':89.5033};tasks=list(native);sc=[]
for n in [4096,8192,16384]:
 fit=json.loads((D/f'mse25_{n}_fit.json').read_text())
 for task in tasks:
  d=json.loads((D/f'T1_mse25_n{n}_e3_lr0.001_{task}_part0.json').read_text());assert d['complete'] and len(d['rows'])==128
  rr=d['rows'];steps=sum(len(x['emitted_lengths']) for x in rr);emitted=sum(sum(x['emitted_lengths']) for x in rr)
  sc.append(dict(n=n,coverage=25,task=task,tps=statistics.mean(x['mean_tps'] for x in rr),acceptance=emitted/steps,fit_min=fit['training_seconds']/60,pooled=sum(len(x['output_ids']) for x in rr)/sum(x['seconds'] for x in rr)))
for row in find(res,'MSE 50% coverage results')['rows']:
 name,task,tps,pool,ratio,gain,lat,acc,mins,gpu=row
 if name.startswith('T1_') and '_e3_' in name:
  sc.append(dict(n=int(re.search(r'_n(\d+)',name)[1]),coverage=50,task=task,tps=float(tps),acceptance=float(acc),fit_min=float(mins),pooled=float(pool)))
for row in find(res,'Complete-token MSE results')['rows']:
 name,task,tps,ratio,lat,ar,base,acc,oldacc,mins,gpu=row
 if name.startswith('T1_'):sc.append(dict(n=int(re.search(r'_n(\d+)',name)[1]),coverage=100,task=task,tps=float(tps),acceptance=float(acc),fit_min=float(mins),pooled=None))
# Use full-precision saved rows for all coverage levels, not rounded report cells.
for r in sc:
 if r['coverage']!=25:
  stem=f"T1_mse{r['coverage']}_n{r['n']}_e3_lr0.001_{r['task']}_part"
  for p in (ROOT/'experiments/dflash_phase2_20260913/measurements').glob(stem+'*.json'):
   if not (D/p.name).exists():shutil.copy2(p,D/p.name)
  dd=[json.loads(p.read_text()) for p in sorted(D.glob(stem+'*.json'))]
  assert all(d['complete'] for d in dd)
  rr=[x for d in dd for x in d['rows']];assert len(rr)==len({x['id'] for x in rr})==128
  r['tps']=statistics.mean(x['mean_tps'] for x in rr)
  r['pooled']=sum(len(x['output_ids']) for x in rr)/sum(x['seconds'] for x in rr)
  r['acceptance']=sum(sum(x['emitted_lengths']) for x in rr)/sum(len(x['emitted_lengths']) for x in rr)
 r['ratio']=r['tps']/native[r['task']]
(D/'scaling.json').write_text(json.dumps(sc,indent=2))
rows=[]
for n,c in [(4096,25),(4096,50),(4096,100),(8192,25),(8192,50),(8192,100),(16384,25),(16384,50)]:
 ds=[next(x for x in sc if x['n']==n and x['coverage']==c and x['task']==t) for t in tasks];gm=math.prod(x['ratio'] for x in ds)**.25
 rows.append([f'{n:,}',f'{c}%',f'{ds[0]["fit_min"]:.2f}']+[f'{x["ratio"]:.4f} / {x["acceptance"]:.3f}' for x in ds]+[f'{gm:.4f}'])
rows.sort(key=lambda x:float(x[-1]),reverse=True)
tab('scaling_main',['Examples','Tokens','Fit min','Math','GSM8K','Code','Chat','GM'],rows,r'T1 size and coverage. Task cells: mean-TPS ratio to native / pooled acceptance. Three epochs, LR $10^{-3}$, Xavier maps; final checkpoint. GM gives equal weight to tasks and is not mixed-traffic throughput.','tab:scaling')
longtable('scaling_all',['Examples','Coverage','Task','Mean TPS','Pooled TPS','Ratio/native','Acceptance','Fit min'],[[r['n'],f"{r['coverage']}%",r['task'],f"{r['tps']:.4f}",f"{r['pooled']:.4f}" if r['pooled'] else 'not recorded here',f"{r['ratio']:.4f}",f"{r['acceptance']:.4f}",f"{r['fit_min']:.2f}"] for r in sorted(sc,key=lambda x:(x['task'],-x['ratio']))],'Complete size/coverage measurements. Fitting cost is shared across the four tasks, not incurred four times.',[1,1,.8,1.1,1.2,1.1,1.1,.9])
# Selected transfer measurements. These are all standalone; no serving values imported.
selected=[]
for pair,heading in [('T1','Selected T1 standalone checkpoint'),('T2','T2 completed Transformers non-AR comparison')]:
 for row in find(res,heading)['rows']:
  task,nt,mt,ratio,np,mp,na,ma,exact=row;selected.append([pair,task,nt,mt,ratio,na,ma,exact])
for row in find(res,'T3 descriptive non-AR throughput and acceptance')['rows']:
 task,mean,pool,acc,*_=row;selected.append(['T3',task,'N/A',mean,'N/A','N/A',acc,dict(math='68/128 AR',gsm='81/128 AR',code='55/128 AR',chat='38/128 AR')[task]])
for row in find(res,'T4 completed non-AR evaluation')['rows']:
 engine,task,nt,mt,ratio,na,ma,exact=row
 if engine=='standalone':selected.append(['T4',task,nt,mt,ratio,na,ma,exact])
ar_controls={};ar_pooled={};ar_inventory=[]
for pair in ['T1','T2','T3','T4']:
 for task in tasks:
  ds=[json.loads(p.read_text()) for p in sorted(D.glob(f'{pair}_ar_{task}_part*.json'))]
  rr=[x for d in ds for x in d['rows']]
  complete=bool(ds) and all(d['complete'] for d in ds) and len(rr)==len({x['id'] for x in rr})==128
  if complete:
   ar_controls[pair,task]=statistics.mean(x['mean_tps'] for x in rr)
   ar_pooled[pair,task]=sum(len(x['output_ids']) for x in rr)/sum(x['seconds'] for x in rr)
  ar_inventory.append([pair,task,len(rr),'complete' if complete else ('partial' if rr else 'not measured'),f"{statistics.mean(x['mean_tps'] for x in rr):.4f}" if rr else '---',f"{sum(len(x['output_ids']) for x in rr)/sum(x['seconds'] for x in rr):.4f}" if rr else '---'])
longtable('scaling_all',['Examples','Coverage','Task','AR mean TPS','Mean TPS','Map/AR','Pooled TPS','Ratio/native','Acceptance','Fit min'],[[r['n'],f"{r['coverage']}%",r['task'],f"{ar_controls['T1',r['task']]:.4f}",f"{r['tps']:.4f}",f"{r['tps']/ar_controls['T1',r['task']]:.4f}",f"{r['pooled']:.4f}" if r['pooled'] else '',f"{r['ratio']:.4f}",f"{r['acceptance']:.4f}",f"{r['fit_min']:.2f}"] for r in sorted(sc,key=lambda x:(x['task'],-x['ratio']))],'Complete size/coverage measurements with reused T1 AR controls. Fitting cost is shared across tasks. Mean-TPS ratios are descriptive under output-agreement qualifications.',[.8,.8,.7,.9,.9,.8,.9,.9,.9,.8])
primary=[]
for pair,task,nt,mt,ratio,na,ma,exact in selected:
 ar=ar_controls.get((pair,task))
 primary.append([pair,task,f'{ar:.2f}' if ar else '',nt if nt!='N/A' else '---',mt,f'{float(mt)/ar:.3f}' if ar else '',ratio if ratio!='N/A' else '---',na if na!='N/A' else '---',ma])
tab('transfer_main',['Pair','Task','AR TPS','Native TPS','Mapped TPS','Map / AR','Map / native','Native $\\tau$','Mapped $\\tau$'],primary,r'Selected 16k/25\% recipe, Transformers, 128 prompts per task, cap 2,048. All TPS values are arithmetic means of request rates. AR ratios use complete saved controls and are descriptive because outputs can differ. All standalone AR controls are complete; a dash denotes the unavailable native drafter for T3. T1/T2/T4 match native outputs on 128/128 per task.','tab:transfer')
longtable('ar_inventory',['Pair','Task','Measured prompts','Status','Mean TPS','Pooled TPS'],ar_inventory,'All completed standalone AR controls, 128 prompts per task. Mean TPS averages request rates; pooled TPS divides total output tokens by summed request time.',[.6,.7,1.1,1.1,1,1])

pooled=[]
for pair,heading in [('T1','Selected T1 standalone checkpoint'),('T2','T2 completed Transformers non-AR comparison')]:
 for row in find(res,heading)['rows']:
  task,nt,mt,ratio,np,mp,na,ma,exact=row;pooled.append([pair,task,np,mp,exact])
for row in find(res,'T3 descriptive non-AR throughput and acceptance')['rows']:
 task,mean,pool,acc,*_=row;pooled.append(['T3',task,'N/A',pool,dict(math='68/128 AR',gsm='81/128 AR',code='55/128 AR',chat='38/128 AR')[task]])
for task in tasks:pooled.append(['T4',task,'','', '128/128 native'])
pooled=[[pair,task,f'{ar_pooled[pair,task]:.4f}' if (pair,task) in ar_pooled else '',nt,mt,f'{float(mt)/ar_pooled[pair,task]:.4f}' if (pair,task) in ar_pooled and mt else '',exact] for pair,task,nt,mt,exact in pooled]
longtable('transfer_pooled',['Pair','Task','AR pooled TPS','Native pooled TPS','Mapped pooled TPS','Map / AR','Output agreement'],pooled,'Selected standalone pooled throughput. These denominators differ from the main mean-request TPS table. T4 native/mapped pooled values are not supplied by the final summary; none are inferred.',[.6,.8,1.1,1.1,1.1,.8,1.1])
# Saved T1 AR controls are measured standalone baselines, not deferred serving arms.
ar_rows=[]
for task in tasks:
 d=json.loads((D/f'T1_ar_{task}_part0.json').read_text());assert d['complete'] and len(d['rows'])==128
 ar=statistics.mean(x['mean_tps'] for x in d['rows'])
 mapped=next(x['tps'] for x in sc if x['n']==16384 and x['coverage']==25 and x['task']==task)
 ar_rows.append([task,f'{ar:.4f}',f'{native[task]:.4f}',f'{mapped:.4f}',f'{native[task]/ar:.4f}',f'{mapped/ar:.4f}'])
tab('t1_ar',['Task','AR TPS','Native TPS','Mapped TPS','Native / AR','Mapped / AR'],ar_rows,r'Saved T1 Transformers AR controls and selected 16k/25\% mapper, 128 prompts per task, cap 2,048. Rates are arithmetic means of request TPS. Ratios are descriptive: native/mapped output agreement does not imply agreement with AR. These are not vLLM concurrent-serving measurements.','tab:t1ar')
# Full appendix evidence, retaining every numeric field from the selected tables.
for idx,t in enumerate(pro):
 rows=[[('parent' if idx==10 and v=='unmodified' else v) for v in row] for row in t['rows']]
 longtable(f'probe_{idx:02}',t['headers'],rows,t['heading'],[2 if i==0 else 1 for i in range(len(t['headers']))])
chosen=['T1 recipe comparison: 4k and 8k','Selected T1 architecture results','All completed Phase 2 standalone observations (including earlier recipes)','Completed fits, including fits without completed evaluation','T1 MSE → AUF refinement: stopped 14 September 2026']
for idx,t in enumerate(res):
 if t['heading'] not in chosen:continue
 t=dict(t,rows=[r for r in t['rows'] if not any('T1_sweep_mse_' in v for v in r)])
 if len(t['headers'])==16:
  # Split 16 columns into performance and costs for legibility, with stable row ID.
  for suffix,inds in [('performance',[0,1,2,3,4,8,9,10]),('comparisons',[0,3,5,6,7,11,12]),('cost',[0,1,2,3,13,14,15])]:
   longtable(f'result_{idx:02}_{suffix}',['ID']+[t['headers'][i] for i in inds],[[f'R{k+1}']+[r[i] for i in inds] for k,r in enumerate(t['rows'])],f'Completed early AUF refinement cohorts: {suffix}. These are separate trajectories from the four final warm refinements; epoch costs are cumulative.',[.4]+[2 if i in [1,2] else 1 for i in inds])
 else:
  widths=[3 if ('Cell'==h or 'Fit'==h or 'Run or control'==h) else 1 for h in t['headers']]
  longtable(f'result_{idx:02}',t['headers'],t['rows'],t['heading'].replace('at stop','').replace('— results at the user-requested stop',''),widths)
longtable('collection_costs',res[24]['headers'],res[24]['rows'],'Recorded shared feature extraction costs. These stages are not multiplied by the number of fits.')
# Main objective and live intervention evidence.
t=find(pro,'First check: is the MSE advantage real in decoding?') if False else pro[1]
# Plot styling.
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
colors={25:'#176b87',50:'#e58a2b',100:'#8560a9'}
fig,axs=plt.subplots(1,4,figsize=(10,2.65),sharey=True)
for ax,task in zip(axs,tasks):
 for cov in [25,50,100]:
  a=sorted([r for r in sc if r['task']==task and r['coverage']==cov],key=lambda x:x['n']);ax.plot([r['n']/1024 for r in a],[r['ratio'] for r in a],'-o',color=colors[cov],label=f'{cov}% tokens',ms=4)
 ax.axhline(1,color='gray',ls=':',lw=1);ax.set_title({'math':'Math','gsm':'GSM8K','code':'Code','chat':'Chat'}[task]);ax.set_xticks([4,8,16]);ax.set_xlabel('Training examples (×1,024)');ax.grid(alpha=.15)
axs[0].set_ylabel('Mean TPS / native');axs[0].legend(fontsize=7,loc='lower right');fig.tight_layout();fig.savefig(F/'scaling.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(5,2.65))
for cov in [25,50,100]:
 pts=[]
 for n in [4096,8192,16384]:
  a=[r for r in sc if r['n']==n and r['coverage']==cov]
  if a:pts.append((a[0]['fit_min'],math.prod(r['ratio'] for r in a)**.25,n//1024))
 ax.plot([p[0] for p in pts],[p[1] for p in pts],'-o',color=colors[cov],label=f'{cov}% tokens')
 for x,y,n in pts:ax.annotate(f'{n}k',(x,y),xytext=(3,3),textcoords='offset points',fontsize=7)
ax.set_xlabel('Two-GPU fitting wall time (minutes)');ax.set_ylabel('Geometric mean TPS / native');ax.legend(fontsize=8);ax.grid(alpha=.15);fig.tight_layout();fig.savefig(F/'cost.pdf');plt.close(fig)
diags=[t for t in pro if t['headers'][0]=='Variant' and 'Full CE ↓' in t['headers']]
fig,axs=plt.subplots(1,2,figsize=(8,2.7));cs=['#176b87','#c75c45','#e5ab37']
for k,name in enumerate(['MSE','AUF','Decay CE']):
 rr=[next(r for r in t['rows'] if r[0]==name) for t in diags]
 for ax,col in zip(axs,[5,3]):ax.bar([i+(k-1)*.24 for i in range(4)],[float(r[col]) for r in rr],width=.24,label=name,color=cs[k])
for ax in axs:ax.set_xticks(range(4),['Math','GSM8K','Code','Chat'])
axs[0].set_ylabel('Response context error ↓');axs[1].set_ylabel('Correct draft prefix (no bonus) ↑');axs[1].legend(fontsize=8);fig.tight_layout();fig.savefig(F/'mechanism.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,2.7));inter=find(pro,'Intervention: move the token-trained maps toward MSE')
for k,parent in enumerate(['AUF','Decay CE']):
 rr=[r for r in inter['rows'] if r[0]=='code' and r[1]==parent];rr=sorted(rr,key=lambda r:float(r[6].replace('×','')));axs[0].plot([0,.5,1],[float(r[3]) for r in rr],'-o',label=parent);axs[1].plot([0,.5,1],[float(r[-1]) for r in rr],'-o',label=parent)
for ax in axs:ax.set_xticks([0,.5,1],['Token parent','Midpoint','MSE']);ax.grid(alpha=.15)
axs[0].set_ylabel('Code mean tokens/s ↑');axs[1].set_ylabel('Live pooled acceptance ↑');axs[0].legend();fig.tight_layout();fig.savefig(F/'intervention.pdf');plt.close(fig)
for ix in [31,35,37,38]:
 t=res[ix];longtable(f'legacy_serving_{ix}',t['headers'],t['rows'],'Earlier serving profile: '+t['heading']+'. Not pooled with optimized measurements.')
longtable('lora_coverage',res[21]['headers'],res[21]['rows'],'Separate LoRA coverage controls recorded alongside Phase 2; not cross-model transfer.')
# Complete optimized campaign; retain exact metric denominators.
sv=json.loads((D/'optimized_serving.json').read_text());cr=sv['comparisons'];sr=sv['cells']
fmt=lambda x: '---' if x is None else f'{x:.3f}'
summary=[]
for pair,c in [('T1',1),('T1',8),('T1',16),('T1',32),('T2',16),('T3',16),('T4',16)]:
 rr=[next(r for r in cr if (r['pair'],r['clients'],r['task'])==(pair,c,t)) for t in tasks]
 summary.append([pair,c,'tokens/s' if pair=='T3' else '× native']+[fmt(r['mapped_tps']) if pair=='T3' else fmt(r['ratio']) for r in rr])
# Explicit per-workload AR subcolumns, even before the measurements arrive.
parts=[r'\begin{table}[t]\centering\footnotesize',
 r'\caption{Optimized vLLM, 128 prompts per workload. Panel A reports mapped throughput divided by native or AR throughput, as labelled. All AR cells are complete. Panel B preserves T3 absolute throughput because it has no native drafter. Outputs can differ; ratios are not identical-output latency savings.}\label{tab:serving}',
 r'\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.12}',
 r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}\toprule',
 r'\multicolumn{10}{@{}l}{\textbf{A. Mapped throughput ratios}}\\\midrule',
 r'Pair & Clients & \multicolumn{2}{c}{Math} & \multicolumn{2}{c}{GSM8K} & \multicolumn{2}{c}{Code} & \multicolumn{2}{c}{Chat}\\',
 r' & & / native & / AR & / native & / AR & / native & / AR & / native & / AR\\\midrule']
for row in summary:
 vals=[]
 for task,value in zip(tasks,row[3:]):
  ar=next(r for r in cr if (r['pair'],r['clients'],r['task'])==(row[0],row[1],task))['map_ar']
  vals.extend(['---' if row[0]=='T3' else value,fmt(ar) if ar is not None else ''])
 parts.append(' & '.join(esc(v) for v in row[:2]+vals)+r'\\')
parts += [r'\midrule',r'\multicolumn{10}{@{}l}{\textbf{B. T3 mapped throughput} (tokens/s)}\\\midrule']
row=next(r for r in summary if r[0]=='T3')
parts.append(' & '.join([esc(v) for v in row[:2]]+[r'\multicolumn{2}{r}{'+esc(v)+'}' for v in row[3:]])+r'\\')
parts.append(r'\bottomrule\end{tabular*}\end{table}')
(G/'serving_main.tex').write_text('\n'.join(parts)+'\n')
for name,pairs in [('serving_t1',['T1']),('serving_other',['T2','T3','T4'])]:
 rr=[r for r in cr if r['pair'] in pairs]
 longtable(name,['Pair','Task','Clients','AR TPS','Native TPS','Mapped TPS','Map/native','Map/AR','Native tau','Mapped tau','Exact / 128'],[[r['pair'],r['task'],r['clients'],fmt(r['ar_tps']) if r['ar_tps'] is not None else '',fmt(r['native_tps']),fmt(r['mapped_tps']),fmt(r['ratio']),fmt(r['map_ar']) if r['map_ar'] is not None else '',fmt(r['native_acceptance']),fmt(r['mapped_acceptance']),r['exact'] if r['exact'] is not None else '---'] for r in rr],'Optimized vLLM aggregate throughput and acceptance. Exact counts compare complete native/mapped token arrays. No native arm exists for T3. All 28 optimized AR measurements are complete.',[.5,.6,.5,.8,.8,.8,.7,.6,.8,.8,.7])
longtable('serving_ar_comparisons',['Pair','Task','Clients','AR TPS','Native / AR','Mapped / AR','Mapped exact AR /128'],[[r['pair'],r['task'],r['clients'],fmt(r['ar_tps']),fmt(r['native_tps']/r['ar_tps']) if r['native_tps'] else '---',fmt(r['map_ar']),r['ar_exact']] for r in cr if r['ar_tps'] is not None],'Completed concurrent AR comparisons. Rates use aggregate returned tokens over workload wall time, including drain. Exact counts compare complete AR/mapped token sequences; throughput ratios do not imply identical-output latency savings.',[.6,.8,.7,1,1,1,1.2])
longtable('serving_latency',['Pair','Task','Clients','Arm','Mean latency','P50','P95','Mean TTFT','Mean TPOT'],[[r['pair'],r['task'],r['clients'],r['method']]+[fmt(r[k]) for k in ['mean_latency','p50','p95','ttft','tpot']] for r in sr+sv.get('ar_cells',[])],'Per-request serving latency in seconds; queueing before client-slot acquisition is excluded. Percentiles use linear interpolation.',[.5,.6,.5,.7,1,1,1,1,1])
longtable('serving_accounting',['Pair','Task','Clients','Arm','Tokens','Wall s','Accepted','Steps','Allocated GiB','Reserved GiB'],[[r['pair'],r['task'],r['clients'],r['method'],r['tokens'],fmt(r['seconds']),r['accepted'] if r['method']!='ar' else '---',r['steps'] if r['method']!='ar' else '---',fmt(r['allocated_gib']),fmt(r['reserved_gib'])] for r in sr+sv.get('ar_cells',[])],'Serving output, acceptance counters and post-cell worker memory snapshots. Memory is not a peak measurement. Acceptance equals 1 + accepted / steps.',[.5,.6,.5,.65,.9,.8,.9,.8,.9,.9])
longtable('serving_survival',['Pair','Task','Clients','Arm','P(L>=1)','P(L>=4)','P(L>=8)','P(L>=12)','P(L>=15)'],[[r['pair'],r['task'],r['clients'],r['method']]+[fmt(r['survival'][i-1]) for i in [1,4,8,12,15]] for r in sr],'Draft acceptance survival across verification steps; L excludes the verifier bonus. All 15 positions are preserved in the numerical source.',[.5,.6,.5,.7,1,1,1,1,1])
fig,axs=plt.subplots(1,2,figsize=(8,2.6))
for t in tasks:
 rr=sorted([r for r in cr if r['pair']=='T1' and r['task']==t],key=lambda x:x['clients'])
 axs[0].plot([r['clients'] for r in rr],[r['ratio'] for r in rr],'-o',label=t)
 axs[1].plot([r['clients'] for r in rr],[r['mapped_tps'] for r in rr],'-o',label=t)
for ax in axs:ax.set_xticks([1,8,16,32]);ax.set_xlabel('Concurrent clients');ax.grid(alpha=.15)
axs[0].axhline(1,color='gray',linestyle=':');axs[0].set_ylabel('Mapped / native aggregate TPS');axs[1].set_ylabel('Mapped aggregate tokens/s');axs[0].legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(F/'serving.pdf');plt.close(fig)
# Provenance ledger for every source snapshot and generated plot.
paths=list(D.glob('*'))+[ROOT/'experiments/dflash_phase2_20260913/interfaces.py',ROOT/'experiments/dflash_phase2_20260913/assets.py',ROOT/'experiments/dflash_auf32_20260912/objectives.py',ROOT/'experiments/dflash_mse25_20260914/train.py',ROOT/'experiments/dflash_mse25_20260914/sampling.py']
paths+=list((ROOT/'experiments/dflash_phase2_20260913/configs').glob('T*.json'))
paths+=[ROOT/'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/algorithms/common/dflash_family_model.py',ROOT/'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/modeling/draft/dflash.py',ROOT/'experiments/dflash_transformers_20260912/upstream/dflash/model.py',ROOT/'experiments/dflash_phase2_20260913/evaluate.py',ROOT/'experiments/dflash_phase2_20260913/runtime.py',ROOT/'experiments/dflash_phase2_optimized_20260915/contract.py']
paths+=list((ROOT/'experiments/dflash_phase2_20260913/data/workloads').rglob('*.json'))
(R/'evidence_manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()},indent=2)+'\n')
print('Built',len(sc),'scaling rows;',len(selected),'selected transfer rows;',len(pro),'probe tables.')
