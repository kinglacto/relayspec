"""Generate the appendix from preserved measurements; never launch experiments."""
from pathlib import Path
import json,re,hashlib,statistics,shutil
P=Path(__file__).resolve().parent;R=P.parent;G=P/'generated';G.mkdir(exist_ok=True)
manifest={}; output=[];table_data={}
def read(rel):
 p=R/rel;manifest[rel]=hashlib.sha256(p.read_bytes()).hexdigest();return p.read_text()
def js(rel):return json.loads(read(rel))
def tables(rel):
 lines=read(rel).splitlines();out=[];h='';i=0
 while i<len(lines):
  if lines[i].startswith('#'):h=lines[i].lstrip('# ')
  if lines[i].startswith('|') and i+1<len(lines) and re.fullmatch(r'[| :\-]+',lines[i+1]):
   heads=[z.strip() for z in lines[i].strip('|').split('|')];rows=[];i+=2
   while i<len(lines) and lines[i].startswith('|'):rows.append([z.strip() for z in lines[i].strip('|').split('|')]);i+=1
   out.append(dict(heading=h,headers=heads,rows=rows));continue
  i+=1
 return out
# Rendered captions for tables whose source heading is a lab-notebook section title (data unchanged).
CAPTIONS={'loramse':'LoRA-target MSE fits at full position coverage (Qwen3-4B LoRA targets; ratios against the unadapted drafter).',
 'mlp1':'Nonlinear-branch and EAGLE comparison, first study, separate saved timing measurement. Linear and nonlinear fits share data, loss and schedule; the AUF cross-transfer comparator uses 8K rather than 16K examples.',
 'mlp2':'Nonlinear-branch and EAGLE comparison, second study, separate saved timing measurement. Linear and nonlinear fits share data, loss and schedule; the AUF cross-transfer comparator uses 8K rather than 16K examples.',
 'mlpcost1':'Fit-only costs of the nonlinear-branch comparison, first study.','mlpcost2':'Fit-only costs of the nonlinear-branch comparison, second study.',
 'ranklow':'Low-rank truncation of the whole map rather than of its correction from the identity.',
 'shiftcos':'Cosine between each prompt\'s learned correction and its own versus shuffled fused-context shifts.',
 'shiftenergy':'Share of correction energy along the fused-context direction, and error of the linearized RMSNorm.',
 'crossprobe13':'Cross-transfer with rectangular-identity initialization (T1).','crossprobe6':'Cross-transfer supervision probes on Code.',
 'crossprobe14':'Qwen3-8B $\\leftarrow$ Qwen3-4B (T1) fits from Xavier and from rectangular-identity initialization, for reconstruction with 25% of positions supervised, AUF and decaying cross-entropy.',
 'crossprobe15':'Fit cost of the rectangular-identity cross-transfer fits (two GPUs).',
 'direction':'Radial versus directional components of the fused-context change (dynamic controls).',
 'rescale':'Rescaling the fused-context output instead of changing its direction.'}
def arch_label(c):
 m=re.match(r'T1_selected_(\w+?)_(auf|decay7)_n8192_e3$',c)
 if not m:return {'T1_native_EAGLE3':'Native EAGLE-3 drafter'}.get(c,c)
 a,l=m.groups();l={'auf':'AUF','decay7':'decay CE'}[l]
 if a.startswith('ba'):return f'Rank-{a[2:]} factorized maps -- {l}'
 return {'body128':'Native-drafter body LoRA (rank 128)','fusion':'Fusion update $\\Delta F$','joint':'Joint map on concatenated streams'}[a]+' -- '+l
CAPTIONS.update({'ownbanks':'Reference points for the LoRA-target probes: unadapted drafter and full map correction per task (retained latency reduction is 0% and 100% by definition).',
 'rankhigh':'Rank-truncated corrections $W_i-I$ at higher ranks (retained latency reduction relative to the full correction).',
 'crossprobe2':'Normalized fused-context reconstruction error of each cross-transfer objective (T1, 64 training trajectories).',
 'crossprobe3':'Per-stream feature reconstruction error and cosine to the original target for each cross-transfer objective (T1).',
 'crossprobe4':'Held-out frozen-drafter prediction diagnostics for cross-transfer fits on MATH.','crossprobe5':'Held-out frozen-drafter prediction diagnostics for cross-transfer fits on GSM8K.',
 'crossprobe6':'Held-out frozen-drafter prediction diagnostics for cross-transfer fits on Code.','crossprobe7':'Held-out frozen-drafter prediction diagnostics for cross-transfer fits on Chat.'})
CAPTIONS['scalinglora']='Training-example and anchor sweeps of the five maps behind Figure~\\ref{fig:scaling-main} (AUF). The 4,096-example, 32-anchor points are the first of the three fits averaged in Table~\\ref{tab:main}.'
CAPTIONS['smalllora']='Small-data LoRA-target scaling of the five maps (AUF, one epoch, 32 anchors). Gain is over the unadapted drafter.'
CAPTIONS['crossarch']='Architecture controls for T1 (Qwen3-8B $\\leftarrow$ Qwen3-4B drafter), 8K examples, three epochs. Ratios are against the native Qwen3-8B DFlash drafter; the body-LoRA control adapts the native drafter itself, a different backbone.'
NATURAL={'crossprobe14','smalllora','scalinglora'}
UNADAPTED={'mlp1','smalllora','scalinglora','ablation','loramse','ownbanks','ranklow','rankhigh','strength','rescale','direction','caps6','caps7'}
def esc(s):
 s=str(s).replace('**','').replace('`','');s=re.sub(r'\[([^\]]+)\]\([^)]*\)',r'\1',s)
 mp={'%':r'\%','&':r'\&','_':r'\_\allowbreak{}','#':r'\#','×':r'$\times$','≥':r'$\geq$','—':'--','–':'--','−':'-','→':r'$\to$','↓':r'$\downarrow$','↑':r'$\uparrow$'}
 s=s.replace('ERC > ','ERC $>$ ');return ''.join(mp.get(c,c) for c in s).replace('NanoCoder', r'Nano\-Coder').replace('Mapped/AR', 'Mapped / AR')
def tab(name,heads,rows,caption):
 assert rows and all(len(r)==len(heads) for r in rows),name
 table_data[name]={'headers':heads,'rows':rows,'caption':caption}
 caption=CAPTIONS.get(name,caption)
 if name=='scalinglora':rows=[[r[0]]+r[2:] for r in rows if r[1]=='maps'];heads=[heads[0]]+heads[2:]  # authors: body-LoRA rows omitted from the PDF
 if name=='smalllora':rows=[r[:3]+r[4:] for r in rows];heads=heads[:3]+heads[4:]  # the 'Evaluated' column is 128/128 in every row
 if name=='crossarch':rows=[[arch_label(r[0]).replace('Five-W','Five maps')]+r[1:] for r in rows]
 if name in UNADAPTED:rows=[[('unadapted' if c=='native' else 'DFlash unadapted' if c=='DFlash native' else c) for c in r] for r in rows]
 if name in UNADAPTED:heads=[h.replace('dynamic native','dynamic unadapted').replace('native','unadapted') for h in heads]
 n=len(heads);weights=[max(5,min(18,max(len(str(r[i])) for r in [heads]+rows))) for i in range(n)];avail=13.9-.14*(n-1)
 if name in NATURAL:  # tables shown in the PDF: natural column widths, two-line headers, normal row spacing
  # reader-facing names for workloads, objectives and columns (the saved data keep their original labels)
  VAL={'math':'GSM8K','kicad':'KiCad','nanocoder':'NanoCoder','Math':'MATH','MSE25':'Reconstruction','Decay CE':'Decaying CE'}
  HEAD={'crossprobe14':['Workload','Objective','Xavier TPS','Identity TPS','TPS change',r'Xavier $\tau$',r'Identity $\tau$',r'$\tau$ change'],
        'scalinglora':['Workload','Examples','Anchors','TPS',r'$\times$unadapted',r'$\tau$','Fit time (s)'],
        'smalllora':['Workload','Examples','Fit time (s)','TPS','Gain over unadapted',r'$\tau$','Mean output tokens']}
  assert len(HEAD[name])==len(heads),(name,heads)
  heads=HEAD[name];rows=[[VAL.get(c,c) for c in r] for r in rows]
  rows=[[re.sub(r'^-(?=\d)','$-$',c) if isinstance(c,str) else c for c in r] for r in rows]  # true minus signs
  if name=='scalinglora':rows.sort(key=lambda r:(['GSM8K','KiCad','NanoCoder'].index(r[0]),int(r[1]),int(r[2])))  # LoRA, then examples, then anchors
  num=lambda s:bool(re.fullmatch(r'[-+]?[\d.,]+%?|\d+/\d+|[-+]?[\d.,]+%',str(s).strip()))
  fmt='@{}'+''.join('r' if all(num(r[i]) for r in rows) else 'l' for i in range(n))+'@{}'
  def two(h):
   w=str(h).split(' ')
   if len(w)<2:return esc(h)
   k=min(range(1,len(w)),key=lambda j:abs(len(' '.join(w[:j]))-len(' '.join(w[j:]))))
   return r'\hd{'+esc(' '.join(w[:k]))+r'\\'+esc(' '.join(w[k:]))+'}'
  head=' & '.join(two(h) for h in heads)+r'\\'
  if name=='crossprobe14':  # short table: an ordinary float, not a page-breaking longtable
   text=r'\begin{table}[!htbp]\centering\caption{'+esc(caption)+r'}\label{tab:audit-'+name+'}\n'+r'\scriptsize\setlength{\tabcolsep}{4pt}\begin{tabular}{'+fmt+r'}\toprule'+'\n'+head+r'\midrule'+'\n'
   text+='\n'.join(' & '.join(map(esc,row))+r'\\' for row in rows)+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n'
   (G/(name+'.tex')).write_text(text);return '\\input{generated/'+name+'}\n'
  text=r'\begingroup\scriptsize\setlength{\tabcolsep}{4pt}'+'\n'+r'\begin{longtable}{'+fmt+'}\n'+r'\caption{'+esc(caption)+r'}\label{tab:audit-'+name+r'}\\\toprule'+'\n'+head+r'\midrule\endfirsthead'+'\n'+r'\multicolumn{'+str(n)+r'}{l}{\textit{Continued}}\\\toprule '+head+r'\midrule\endhead\bottomrule\endfoot'+'\n'
  text+='\n'.join(' & '.join(map(esc,row))+r'\\' for row in rows)+'\n'+r'\end{longtable}\endgroup'+'\n'
  (G/(name+'.tex')).write_text(text);return '\\input{generated/'+name+'}\n'
 fmt='@{}'+''.join(r'>{\raggedright\arraybackslash}p{%.3fcm}'%(avail*w/sum(weights)) for w in weights)+'@{}'
 head=' & '.join(map(esc,heads))+r'\\'
 text=r'\begingroup\scriptsize\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.12}'+'\n'+r'\begin{longtable}{'+fmt+'}\n'+r'\caption{'+esc(caption)+r'}\label{tab:audit-'+name+r'}\\\toprule'+'\n'+head+r'\midrule\endfirsthead'+'\n'+r'\multicolumn{'+str(n)+r'}{l}{\textit{Continued}}\\\toprule '+head+r'\midrule\endhead\bottomrule\endfoot'+'\n'
 text+='\n'.join(' & '.join(map(esc,row))+r'\\' for row in rows)+'\n'+r'\end{longtable}\endgroup'+'\n'
 (G/(name+'.tex')).write_text(text);return '\\input{generated/'+name+'}\n'
def mdtab(name,t,caption=None,cols=None,select=None):
 heads=t['headers'];rows=t['rows'];rows=rows if select is None else [r for r in rows if select(r)]
 if cols is not None:heads=[heads[i] for i in cols];rows=[[r[i] for i in cols] for r in rows]
 return tab(name,heads,rows,caption or t['heading'])
def find(ts,heading):return next(t for t in ts if t['heading']==heading)
def f(v,n=3):return '--' if v is None else f'{v:.{n}f}'
E=js('paper/data/sweep/evidence.json');small=tables('small_scaling.md');p2=tables('phase2_results.md');wp=tables('wmech.md');pr=tables('phase2_probe.md')
# Main raw throughput table, all controls and exact selected runs.
rr=js('experiments/dflash_transformers_20260912/results/rerun_table.json')
output.append(r'\section{Complete values and recipes behind the main paper}\label{app:audit-main}'+'\n')
output.append('Tables below distinguish arithmetic mean request TPS from pooled TPS, and use the original controls of each measurement pass. The tables in this subsection are the original single-fit measurements, each with its own controls; they are the original fit among the three averaged in Table~\\ref{tab:main} (Appendix~\\ref{app:expansion}), except that the KiCad rows here use an 8,192-token cap. No external-paper speedup is treated as a matched baseline.\n')
rows=[]
for z in rr:
 if z['method'] in ['ar','native','maps_full']:
  rows.append([z['domain'],z['method'],f(z['tokens_per_second']),f(z['aggregate_tokens_per_second']),f(z['mean_acceptance_length']) if z['method']!='ar' else '--',f(z['tps_speedup_vs_native'],4),f(z['tps_speedup_vs_ar'],4),f(z['original_fit_seconds'],2)])
output.append(tab('main4b',['Domain','Method','Mean TPS','Pooled TPS','Length','vs ref','vs AR','Fit s'],rows,'Original single-fit Qwen3-4B LoRA results with their own controls (KiCad at an 8,192-token cap); 128 requests per row. Fit time excludes generation and feature capture.'))
rows=[]
for z in E['eight_standalone']:
 rows.append([z['domain'],z['method'],f(z['mean_rollout_tps']),f(z['acceptance']),f(z['speedup_vs_native'],4),f(z['speedup_vs_ar'],4),f(z['mapper_training_seconds'],2),f(z['evaluation_seconds'],2)])
output.append(tab('main8b',['Domain','Method','Mean TPS','Length','vs ref','vs AR','Fit s','Eval s'],rows,'Qwen3-8B LoRA controls and fitted interfaces, including the EAGLE controls; 128 requests, cap 2,048.'))
# Reuse self-contained generated transfer table with unique labels.
s=read('paper/phase2/generated/transfer_main.tex').replace('tab:transfer','tab:audit-transfer');(G/'transfer.tex').write_text(s);output.append('\\input{generated/transfer}\n')
output.append(mdtab('transferfits',find(p2,'Selected T1–T3 recipe: completed training and non-AR evaluation'),'Selected transfer fitting costs and final minibatch diagnostics. T4 uses the same 16,384/25% three-epoch recipe; its tokenizer bridge remains active at evaluation.'))
output.append(r'\subsection{Recipes and placement ablation}\label{app:audit-recipes}'+'\n')
output.append(read(P.name+'/sections/recipe_detail.tex'))
# Ablation all cells behind main placement/objective.
output.append(r'\subsection{Objective comparison}\label{app:audit-ablation}\label{app:objective}'+'\n'+'\\input{sections/objectives_table}\n')
rows=[]
for z in E['ablation']:
 rows.append([z['domain'],z['loss'],z['arch'],f(z['tps'],2),f(1+z['gain']/100,4),f(z['accept']),f(z['params']/1e6,3),f(z['fit'],2)])
output.append(tab('ablation',['Domain','Loss','Architecture','TPS','vs ref','Length','M params','Fit s'],rows,'Complete LoRA placement/objective grid. All rows: 4,096 rollouts, one epoch, 32 anchors, LR 1e-4; MSE coverage controls are separate below.'))
for name,heading,cols in [('loramse','LoRA MSE coverage results — completed 14 September',[0,1,2,3,7,8,9]),('crossarch','Selected T1 architecture results',None)]:
 t=find(p2,heading)
 if name=='crossarch':cols=[0,1,2,3,6,7]
 output.append(mdtab(name,t,cols=cols))
output.append('The harmonic mean is $H=m/(\\sum_{d=1}^m1/S_d)$, with $S_d$ a throughput ratio, not a percentage gain. The low-rank controls replace the entire map; they are not identity-preserving residuals. The main MSE50 comparison uses the paired-feature recipe below, not sampled-anchor CE.\n')
for phase in [1,2]:
 ts=tables(f'new_phase{phase}.md')
 output.append(mdtab(f'mlp{phase}',find(ts,'Results: grouped by dataset and drafter family, descending throughput'),f'Phase {phase} nonlinear/EAGLE comparison, separate saved timing measurement. Same data/loss/schedule for linear and MLP; the old AUF cross-transfer comparator uses 8k rather than 16k.',select=lambda r:'EAGLE' not in r[1]))
 output.append(mdtab(f'mlpcost{phase}',find(ts,'Fitting cost'),f'Phase {phase} extension fit-only costs.'))
# Compact linear-vs-MLP table for Appendix D.2, from the same two studies as mlp1/mlp2.
def _num(s):return float(re.sub(r'[^0-9.]','',s))
_ml={}
for _n in ['mlp1','mlp2']:
 for r in table_data[_n]['rows']:_ml[(_n,r[0],r[1])]=(_num(r[4]),float(r[5]))
_lines=[];_trail=0
for _n,lin,mlp,ws,grp in [('mlp1','5W AUF','MLP AUF',[('GSM8K','GSM8K'),('KiCad','KiCad'),('NanoCoder','NanoCoder')],r'LoRA targets'),
                          ('mlp2','5W MSE25','MLP MSE25',[('Math','MATH'),('GSM8K','GSM8K'),('Code','Code'),('Chat','Chat')],r'Qwen3-8B $\leftarrow$ Qwen3-4B')]:
 for i,(k,w) in enumerate(ws):
  a,b2=_ml[(_n,k,lin)],_ml[(_n,k,mlp)];_trail+=b2[0]<a[0]
  bf=lambda x,y,d:(r'\textbf{'+f'{x:.{d}f}'+'}' if x>=y else f'{x:.{d}f}')
  _lines.append((grp if i==0 else '')+f' & {w} & {bf(a[0],b2[0],3)} & {bf(b2[0],a[0],3)} & {bf(a[1],b2[1],2)} & {bf(b2[1],a[1],2)}'+r'\\'+(r'\midrule' if _n=='mlp1' and i==len(ws)-1 else ''))
assert _trail==5,_trail
(G/'mlp_main.tex').write_text(r'\begin{table}[!htbp]\centering'+'\n'+r'\caption{Linear maps versus maps with a nonlinear branch, same data, loss and schedule (single fits with their own timing measurement, so throughput differs slightly from Table~\ref{tab:audit-scalinglora}, while $\tau$ matches). Throughput ratio is to the unadapted drafter for the LoRA targets and to the native drafter for Qwen3-8B $\leftarrow$ Qwen3-4B.}\label{tab:mlp-main}'+'\n'
 +r'\footnotesize\begin{tabular}{@{}llrrrr@{}}\toprule'+'\n'+r'&&\multicolumn{2}{c}{Throughput ratio}&\multicolumn{2}{c}{$\tau$}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}'+'\n'
 +r'Setting&Workload&Linear&MLP&Linear&MLP\\\midrule'+'\n'+'\n'.join(_lines)+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n')
# Scaling all plotted data and full coverage matrix.
output.append('\\FloatBarrier\n'+r'\subsection{Cross-model supervision scaling}\label{app:scaling}'+'\n'+'\\input{sections/scaling_cross}\n')  # place the I.1/I.2 tables before I.3
output.append(r'\subsection{LoRA-target supervision scaling}\label{app:audit-scaling}'+'\n')
output.append('Each fit starts independently and uses its final checkpoint. Lines connect observed points; neither a power law nor a monotonic trend is fitted. Small-data subsets are nested. More training examples change optimizer steps as well as data exposure. GSM8K repeats after 4,096 compatible unique cached records; KiCad repeats above 15,366; NanoCoder has enough distinct records. Quarter-coverage points and half-coverage points are explicitly separated.\n')
output.append(mdtab('smalllora',small[1],'Small-data LoRA AUF scaling; 1 epoch, 32 anchors, LR 1e-4, same original caps and native controls.'))
output.append(mdtab('smallcross',small[2],'Small-data T1 MSE25 scaling; 3 epochs, LR 1e-3, cap 2,048. One fit supplies all four task rows; fit time is not multiplied by four.'))
rows=[]
for z in E['scaling']:
 if z['loss']!='AUF':continue
 rows.append([z['domain'],z['architecture'],z['examples'],z['anchors'],f(z['mean_rollout_tps'],2),f(1+z['speedup_pct_vs_native']/100,4),f(z['acceptance']),f(z['training_seconds'],2)])
output.append(tab('scalinglora',['Domain','Object','Examples','Anchors','TPS','vs ref','Length','Fit s'],rows,'Full AUF training-example and anchor sweeps used by Figure 3. Reused anchor-32/4,096 points are the original fit, not an independent replicate.'))
# Dashed lines of Figure 3 (middle): drafter-transformer LoRA anchor sweep, 4,096 rollouts.
_bd={(r[0],int(r[3])):float(r[5]) for r in rows if r[1]=='body' and int(r[2])==4096}
_an=sorted({k[1] for k in _bd})
_bl=[f"{w} & "+' & '.join(f"{_bd[(d,a)]:.3f}" for a in _an)+r'\\' for d,w in [('math','GSM8K'),('kicad','KiCad'),('nanocoder','NanoCoder')]]
(G/'bodylora_main.tex').write_text(r'\begin{table}[!htbp]\centering\caption{Drafter-transformer LoRA (rank 128) instead of maps, the dashed lines in the middle panel of Figure~\ref{fig:scaling-main}. Values are throughput ratios to the unadapted drafter for 4,096 rollouts and the given number of anchors per rollout (AUF).}\label{tab:body-lora}'+'\n'
 +r'\footnotesize\begin{tabular}{@{}l'+'r'*len(_an)+r'@{}}\toprule'+'\n'+'Anchors per rollout & '+' & '.join(str(a) for a in _an)+r'\\\midrule'+'\n'+'\n'.join(_bl)+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n')
output.append('Table~\\ref{tab:body-lora} gives the drafter-transformer LoRA points behind the dashed lines of Figure~\\ref{fig:scaling-main} (middle).\n\\input{generated/bodylora_main}\n')
sc=js('paper/phase2/data/scaling.json')
output.append(tab('scalingcross',['Examples','Coverage %','Task','TPS','Pooled','vs native','Length','Fit min'],[[z['n'],z['coverage'],z['task'],f(z['tps']),f(z['pooled']),f(z['ratio'],4),f(z['acceptance']),f(z['fit_min'],2)] for z in sc],'Complete T1 4k/8k/16k reconstruction-coverage sweep, including non-plotted points.'))
# Eagle full metadata and controls, not only 3 headline numbers.
output.append(r'\subsection{EAGLE AUF and cross-size MSE details}\label{app:audit-eagle}'+'\n')
output.append('LoRA EAGLE uses three identity maps, 4,096 saved examples, one epoch (512 updates), global batch eight, LR $10^{-4}$, up to 32 response anchors and eight recurrent predictions. The custom recurrent AUF path uses its own previous hidden state; teacher tokens occur only on surviving paths. It terminates on out-of-head vocabulary targets without a trainable CE term. The eight example-normalized losses are averaged equally per update. Cross-size EAGLE uses three Xavier rectangular maps and the 16,384-example/25%-position three-epoch MSE recipe. Evaluation uses the original EAGLE tree budget 60, depth 7, top-k 10, two excluded 64-token warmups and one L40S per serial stream. LoRA results retain the raw-tail contract; T1 truncates the returned response prefix while retaining the upstream emitted counter for acceptance. Consequently TPS and acceptance use distinct counts where the upstream tree overshoots.\n')
for i,t in enumerate(tables('eagle_auf_results.md')):
 if len(t['headers'])==2:continue
 output.append(mdtab('eagle'+str(i),t))
ts=tables('new_phase2.md');output.append(mdtab('eaglecross',find(ts,'Results: grouped by dataset and drafter family, descending throughput'),'T1 EAGLE cross-size transfer and its own native controls.',select=lambda r:'EAGLE' in r[1]))
output.append(mdtab('eaglecounts',find(ts,'Token counts and request latency'),'T1 EAGLE returned counts and full latency statistics.',select=lambda r:'EAGLE' in r[1]))
# Serving
output.append(r'\subsection{Serving configuration and full client sweep}\label{app:audit-serving}'+'\n')
output.append(read(P.name+'/sections/serving_detail.tex'))
rows=[]
for z in E['serving']:
 if z['size']=='qwen4b' and z['policy']=='oracle' and z['concurrency'] in [1,4,8,16,32]:
  rows.append([z['concurrency'],z['method'],f(z['aggregate_serving_tps'],2),f(z['mean_request_tps'],2),f(z['workload_seconds'],2),f(z['mean_latency_seconds'],3),f(z['mean_ttft_seconds'],4),f(z['mean_tpot_seconds']*1000,3),f(z['acceptance'],3) if z['method']!='ar' else '--'])
rows.sort(key=lambda x:(x[0],x[1]))
output.append(tab('denseserve',['Clients','Method','Aggregate TPS','Mean TPS','Wall s','Latency s','TTFT s','TPOT ms','Length'],rows,'Dense five-map shared-serving points behind Figure 4. Latency, TTFT and TPOT are client means. Each cell has 384 requests; one L40S engine; AR has no draft acceptance length.'))
output.append(mdtab('crossserve',find(p2,'Optimized vLLM concurrency — complete, 15 September 2026'),'Full optimized concurrent-serving results, including AR and all T1 client counts; aggregate TPS includes workload drain.'))
# Mechanisms with all parent controls
output.append(r'\subsection{Probe endpoints and measurement definitions}\label{app:audit-probes}'+'\n')
output.append('The LoRA probes use the separate five-map AUF mechanism timing pass, not Table 1 timing. Static and dynamic interventions have distinct controls. With summed request times $T_N,T_F,T_I$, retained latency reduction is $(T_N-T_I)/(T_N-T_F)$. It is 0 for native and 1 for full, but can exceed 1 when the denominator is small. TPS ratios, acceptance ratios, and retained time savings are not interchangeable. Dynamic NanoCoder perpendicular-only retains 196.6% of the measured saving because the full dynamic control saves only 9.218 seconds, versus 18.118 seconds for perpendicular-only; its acceptance remains slightly below full. This is not evidence of doubled functional benefit.\n')
for line,name in [(102,'ownbanks'),(130,'ranklow'),(161,'rankhigh'),(178,'rankmismatch'),(245,'strength'),(304,'direction'),(330,'rescale'),(399,'shiftcos'),(414,'shiftenergy')]:
 # table indices from stable content headings, select via original line search
 ls=read('wmech.md').splitlines()
 # use exact original start line to avoid selecting tables sharing headers
 allstarts=[i+1 for i,l in enumerate(ls) if l.startswith('|') and i+1<len(ls) and re.fullmatch(r'[| :\-]+',ls[i+1])]
 t=wp[allstarts.index(line)];output.append(mdtab(name,t))
# Low-rank corrections (Appendix H): share of the full correction's acceptance-length gain kept at rank r.
_own={(r[0],r[1]):float(r[4]) for r in table_data['ownbanks']['rows']}
_rk={}
for _n in ['ranklow','rankhigh']:
 for r in table_data[_n]['rows']:
  _m=re.fullmatch(r'delta_rank rank=(\d+)',r[1])
  if _m:_rk[(r[0],int(_m.group(1)))]=float(r[4])
def _rc(d,rk):
 t0,t1=_own[(d,'native')],_own[(d,'full')]
 v={0:t0,'full':t1}.get(rk,_rk.get((d,rk)))
 return '-- & --' if v is None else f'{v:.3f} & {100*(v-t0)/(t1-t0):.0f}'
_rl=[r'Unadapted (0) & '+_rc('GSM8K',0)+' & '+_rc('NanoCoder',0)+r'\\']
_rl+=[f'{rk:,} & '+_rc('GSM8K',rk)+' & '+_rc('NanoCoder',rk)+r'\\' for rk in sorted({k[1] for k in _rk}-{512,1024,2048})]
_rl+=[r'Full (2,560) & '+_rc('GSM8K','full')+' & '+_rc('NanoCoder','full')+r'\\']
(G/'rank_main.tex').write_text(r'\begin{table}[!htbp]\centering'+'\n'+r"\caption{Best rank-$r$ approximation of each learned correction $W_i-I$ (truncated singular-value decomposition, identity kept) for the Qwen3-4B LoRA targets. $\tau$ is the acceptance length on 128 prompts per task, and ``\% of gain'' is the share of the full correction's gain over the unadapted drafter that the truncated correction keeps. Each map has 2,560 directions.}\label{tab:rank-main}"+'\n'
 +r'\footnotesize\begin{tabular}{@{}lrrrr@{}}\toprule'+'\n'+r'&\multicolumn{2}{c}{GSM8K}&\multicolumn{2}{c}{NanoCoder}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}'+'\n'
 +r'Rank $r$ per map&$\tau$&\% of gain&$\tau$&\% of gain\\\midrule'+'\n'+'\n'.join(_rl)+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n')
bank=wp[8]; own={'GSM8K':179.8310950540008,'NanoCoder':171.73}
output.append(tab('bank',['Target','Foreign bank','TPS','vs unadapted','vs own bank','Length','Retained saving'],[[r[0],r[1].replace('full source_bank=',''),r[2],r[3],f(float(r[2])/own[r[0]],4),r[4],r[5]] for r in bank['rows']],'Foreign banks with both denominators exposed. The target LoRA and prompts are held fixed.'))
output.append('Cross-model reconstruction diagnostics instead use 64 training records and 7,090 sampled positions (2,994 prompt, 4,096 response). Errors pool positions and use a reference-energy denominator floor, whereas training averages within each example and uses additive epsilon. Held-out prediction diagnostics use eight examples and 64 common draft blocks per task: correct-prefix length excludes the verifier bonus and is not live acceptance. The parent MSE comparison is 8k/MSE50; identity-retry MSE is 8k/MSE25. These are distinct controls.\n')
for i,t in enumerate(pr):
 if t['heading'] in ['4. Does MSE actually restore the expected features?','MATH','GSM','CODE','CHAT','10. Does rectangular-identity initialization close the gap?','Old versus identity initialization']:
  output.append(mdtab('crossprobe'+str(i),t))
output.append('The identity retry uses 8,192 trajectories, three epochs, global batch eight and 32 anchors for token objectives or 25% prompt/response positions for MSE. AUF/decay LR increases from $10^{-4}$ to $10^{-3}$ together with initialization; MSE retains $10^{-3}$. Thus token-loss changes are not an initializer-only intervention. MSE has highest acceptance on all four tasks in both comparisons; AUF has highest identity-retry GSM8K TPS despite lower acceptance.\n')
output.append(r'\subsection{Cap, precision and task-score sensitivity}\label{app:audit-caps}'+'\n')
for i,t in enumerate(tables('phase1_recent_results.md')):
 if t['heading'] in ['Response-cap and precision checks','KiCad precision, 128 prompts and 8,192 cap','KiCad publisher ERC scoring']:output.append(mdtab('caps'+str(i),t))
output.append('GSM8K and NanoCoder stop before 2,048 (maxima 470 and 796). Later 8,192-cap timing passes use four rather than eight disjoint evaluation shards, still one GPU per serial request stream. Acceptance is unchanged; their TPS differences do not establish a cap-induced speedup. The BF16/FP32 KiCad runs use the same trained checkpoint and 128 prompts. ERC is the unchanged publisher-v2 netlist structural/electrical-rule heuristic, not complete circuit functional correctness; revision ba1878e0777bf02c22bcef1c3e9b79095181d455. Capped outputs are included. Interrupted 32k retries and incomplete probes are excluded.\n')
# Appendix scope: every table above stays in audit/table_data.json for verification, but the PDF keeps only the
# tables that support a main-text claim (per-fit values live in Appendix C; superseded single-fit, cost-only and
# duplicate tables are omitted).
OMIT=['main4b','main8b','transfer','transferfits','mlpcost1','mlpcost2','smallcross','scalingcross','eagle0','eagle1','eagle2','eagle3','eagle5','eaglecross','eaglecounts','denseserve','crossserve','rankmismatch','strength','shiftenergy','crossprobe15','caps7','caps8',
      # Pruned 2026-09-26: values already shown elsewhere (ownbanks = mlp1 rows; shiftcos = Appendix I text; crossprobe13 is contained in crossprobe14) or diagnostics no text relies on (crossprobe4-7).
      'ownbanks','shiftcos','crossprobe4','crossprobe5','crossprobe6','crossprobe7','crossprobe13',
      # 2026-09-26 (authors): Appendix J keeps only the main ablation results; the full grids and probe tables stay in audit/table_data.json. crossprobe14 is shown in Appendix I.
      'ablation','loramse','crossarch','ranklow','rankhigh','direction','rescale','bank','crossprobe2','crossprobe3','crossprobe14','caps6',
      # 2026-09-26: the nonlinear-branch comparison is shown compactly in Appendix D.2 (generated/mlp_main.tex).
      'mlp1','mlp2']
text='\n'.join(output)
for t in OMIT:
 assert text.count('\\input{generated/'+t+'}\n')==1,t;text=text.replace('\\input{generated/'+t+'}\n','')
intro=next(x for x in output if x.startswith('Tables below distinguish'))
text=text.replace(intro,'',1)
for o,n in [(r'\section{Complete values and recipes behind the main paper}',r'\section{Recipes and ablation results}'),(' Held-out prediction diagnostics use eight examples and 64 common draft blocks per task: correct-prefix length excludes the verifier bonus and is not live acceptance.',''),(r'\subsection{EAGLE AUF and cross-size MSE details}',r'\subsection{EAGLE-3 fitting and evaluation details}'),(r'\subsection{Serving configuration and full client sweep}',r'\subsection{Serving configuration}'),(r'\subsection{Cap, precision and task-score sensitivity}',r'\subsection{Response-cap sensitivity}'),
            (' The BF16/FP32 KiCad runs use the same trained checkpoint and 128 prompts. ERC is the unchanged publisher-v2 netlist structural/electrical-rule heuristic, not complete circuit functional correctness; revision ba1878e0777bf02c22bcef1c3e9b79095181d455. Capped outputs are included. Interrupted 32k retries and incomplete probes are excluded.',' Capped outputs are included; interrupted retries and incomplete probes are excluded.')]:
 assert text.count(o)==1,o[:50];text=text.replace(o,n)
text=text[:text.index(r'\subsection{EAGLE-3 fitting and evaluation details}')]
text=re.sub(r'The harmonic mean is \$H=.*?not sampled-anchor CE\.\n','',text,flags=re.S)
text=re.sub(r'Each fit starts independently and uses its final checkpoint\..*?explicitly separated\.',lambda m:r'Tables~\ref{tab:audit-smalllora} and~\ref{tab:audit-scalinglora} give the LoRA-target points of Figure~\ref{fig:scaling-main} (left and middle), covering 16 to 2,048 training examples at 32 anchors and 4,096 to 16,384 examples or 8 to 128 anchors. Each point is an independent fit evaluated at its final checkpoint.',text,flags=re.S)
text=re.sub(r'\n{3,}','\n\n',text)
(P/'sections/evidence_detail.tex').write_text(re.sub(r'(?<!\\)%', r'\\%', text))
(P/'audit/table_data.json').write_text(json.dumps(table_data,indent=2)+'\n')
for rel in ['experiments/dflash_reconstruction_20260913/objective.py',
            'experiments/dflash_mse50_20260914/train_lora.py',
            'experiments/dflash_phase2_20260913/interfaces.py',
            'experiments/dflash_mse25_20260914/sampling.py',
            'experiments/dflash_mse25_20260914/train.py',
            'experiments/dflash_auf32_20260912/objectives.py']:
 read(rel)
(P/'audit/source_hashes.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Generated',len(table_data),'appendix tables')
