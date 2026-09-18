"""Build figures and complete table appendix solely from frozen report snapshots."""
from pathlib import Path
import json,re,hashlib,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
for entry in json.loads((ROOT/'data/manifest.json').read_text()):
 actual=hashlib.sha256((ROOT/entry['snapshot']).read_bytes()).hexdigest()
 if actual!=entry['sha256']:raise ValueError('Evidence snapshot changed: '+entry['snapshot'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight'})
BLUE='#2369a5';ORANGE='#d17b28';GREEN='#288c74';GRAY='#8e969e'
reports={p.name:p.read_text() for p in (ROOT/'data/reports').glob('*.md')}
def tables(s):
 out=[];ls=s.splitlines();i=0;section='Results'
 while i<len(ls):
  if ls[i].startswith('## '):section=ls[i][3:].strip()
  if ls[i].startswith('### '):section=ls[i][4:].strip()
  if ls[i].startswith('|') and i+1<len(ls) and re.fullmatch(r'[| :\-]+',ls[i+1]):
   head=[c.strip() for c in ls[i].strip().strip('|').split('|')];i+=2;rows=[]
   while i<len(ls) and ls[i].startswith('|'):
    rows.append([c.strip() for c in ls[i].strip().strip('|').split('|')]);i+=1
   assert all(len(x)==len(head) for x in rows)
   out.append({'section':section,'header':head,'rows':rows})
  else:i+=1
 return out
alltables={n:tables(s) for n,s in reports.items()}
(ROOT/'data/table_cells.json').write_text(json.dumps(alltables,indent=2))
def row(name,index,contains):
 return next(r for r in alltables[name][index]['rows'] if contains(r))
def f(x):return float(x.replace('×','').replace('%','').replace(',','').strip())
# Cross-domain single-request throughput gains: matching report-native references only.
rank_index=next(i for i,t in enumerate(alltables['2026-09-07_dflash_lora_rank.md']) if t['header'][0]=='Cohort / target')
names=['Math','KiCad','Subtitles','NanoCoder']
vals=[f(row('2026-09-07_dflash_lora_rank.md',rank_index,lambda r:r[0]=='heldout/adapted' and r[1]=='fusion_r56')[6]),
 f(row('2026-09-08_dflash_kicad_mapping.md',0,lambda r:r[0]=='fusion_r56')[4]),
 f(row('2026-09-08_dflash_workload_transfer.md',next(i for i,t in enumerate(alltables['2026-09-08_dflash_workload_transfer.md']) if t['header'][0]=='Cohort / target'),lambda r:'subtitle' in r[0] and 'base' not in r[0] and r[1]=='subtitle_fusion')[6]),
 f(row('2026-09-09_dflash_nanocoder.md',0,lambda r:'fusion-r56' in r[0])[4])]
domain_gain_values=dict(zip(names,vals))
fig,ax=plt.subplots(figsize=(6.6,2.35));bars=ax.bar(names,np.array(vals)-1,color=[BLUE,BLUE,GRAY,GRAY]);ax.set_ylabel('Gain over native DFlash (%)');ax.set_ylim(0,.33);ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.008,f'{v:.3f}×',ha='center',fontsize=9)
fig.savefig(ROOT/'figures/domain_gain.pdf');fig.savefig(ROOT/'figures/domain_gain.png',dpi=170);plt.close(fig)
# Mechanism probes: exact snapshot JSON, no hand-entered measurements.
mech=json.loads((ROOT/'data/dflash_fusion_interpretability_20260909_summary.json').read_text());domains=[r['domain'] for r in mech]
fig,axs=plt.subplots(1,2,figsize=(6.6,2.85));x=np.arange(len(mech));w=.24
for j,(key,label,color) in enumerate([('own','Full',BLUE),('constant','Training mean',ORANGE),('perpendicular','Perpendicular',GREEN)]):
 retention=[(r['conditions']['native']['ce']-r['conditions'][key]['ce'])/(r['conditions']['native']['ce']-r['conditions']['own']['ce']) for r in mech]
 axs[0].bar(x+(j-1)*w,retention,w,label=label,color=color)
labels=[{'math':'Math','kicad':'KiCad'}[d] for d in domains]
axs[0].set_xticks(x,labels);axs[0].set_ylabel('Fraction of CE reduction retained');axs[0].set_ylim(0,1.12)
for j,(key,label,color) in enumerate([('native','Native',GRAY),('own','Full',BLUE),('constant','Training mean',ORANGE)]):
 ys=[r['conditions'][key]['survival'][-1]*100 for r in mech];axs[1].bar(x+(j-1)*w,ys,w,label=label,color=color)
axs[1].set_xticks(x,labels);axs[1].set_ylabel('All-15 agreement (%)')
for ax in axs:ax.legend(fontsize=6.2,loc='lower center',bbox_to_anchor=(.5,1.02),ncol=3,columnspacing=.7,handlelength=1,frameon=False)
for ax in axs:ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(ROOT/'figures/mechanism.pdf');fig.savefig(ROOT/'figures/mechanism.png',dpi=170);plt.close(fig)
# Paired concurrent serving from the current matched mapper bank.
fig,axs=plt.subplots(1,2,figsize=(6.6,2.5))
for i,(policy,label) in enumerate([('oracle','Explicit ID'),('learned','Learned target')]):
 data=json.loads((ROOT/f'data/auf_serving_{policy}.json').read_text())
 for rep,marker in [(0,'o'),(1,'s')]:
  for mode,color in [('native',GRAY),('mapped',BLUE)]:
   r=next(r for r in data['metrics'] if r['repeat']==rep and r['mode']==mode)
   xx=i+(rep-.5)*.18
   for ax,key in zip(axs,['tokens_per_second','seconds_p95']):
    ax.scatter(xx,r[key],color=color,marker=marker,label=mode.title() if i==rep==0 else None)
for ax in axs:ax.set_xticks([0,1],['Explicit ID','Learned target']);ax.grid(axis='y',alpha=.2);ax.set_xlim(-.4,1.4)
axs[0].set_ylabel('Aggregate output tokens/s');axs[1].set_ylabel('Request latency p95 (s)');axs[0].legend(fontsize=7)
fig.tight_layout();fig.savefig(ROOT/'figures/serving.pdf');fig.savefig(ROOT/'figures/serving.png',dpi=170);plt.close(fig)
# Controlled rank comparison: exact heldout table rows.
rs=alltables['2026-09-07_dflash_lora_rank.md'][rank_index]['rows'];variants=['original','fusion_r56','fusion_svd1_from_r56','fusion_svd2_from_r56','fusion_tail_after2','draft_r3','full_mapper']
y=[f(next(r for r in rs if r[0]=='heldout/adapted' and r[1]==v)[6]) for v in variants]
fig,ax=plt.subplots(figsize=(6.6,2.2));ax.barh(np.arange(len(y)),y,color=[GRAY,BLUE,ORANGE,BLUE,ORANGE,GREEN,GREEN]);ax.set_yticks(np.arange(len(y)),['Original','Fusion rank 56','Keep rank 1','Keep rank 2','Remove top 2','Body rank 3','Five full maps']);ax.invert_yaxis();ax.axvline(1,color='black',lw=.8,ls='--');ax.set_xlim(.94,1.31);ax.set_xlabel('Speedup over original drafter (same heldout set)')
for i,v in enumerate(y):ax.text(v+.003,i,f'{v:.3f}×',va='center',fontsize=8)
fig.tight_layout();fig.savefig(ROOT/'figures/rank.pdf');fig.savefig(ROOT/'figures/rank.png',dpi=170);plt.close(fig)
# Cross-size scaling: retain the separate protocols of the two source tables.
cross=alltables['dflash_cross_size.md'];sizes=[1024,4096,8192,16384]
fig,axs=plt.subplots(1,2,figsize=(6.6,2.6))
for prefix,label,color in [('C,','Context only',BLUE),('C+E+H,','Context + embedding + head',ORANGE)]:
 selected=[r for r in cross[0]['rows'] if r[0].startswith(prefix)]
 assert len(selected)==4
 axs[0].plot(sizes,[f(r[3]) for r in selected],'o-',label=label,color=color)
axs[0].axhline(1,color=GRAY,lw=.8,ls='--');axs[0].set_xscale('log',base=2);axs[0].set_xticks(sizes,['1,024','4,096','8,192','16,384']);axs[0].tick_params(axis='x',labelsize=7)
axs[0].set_xlabel('Training examples');axs[0].set_ylabel('Speedup over native 8B drafter');axs[0].legend(fontsize=6.5,loc='lower right');axs[0].grid(alpha=.2)
rollout_rows=[r for t in cross for r in t['rows'] if r[0] in ['512-token cap, 32 positions','4,096-token cap, 32 positions']]
assert len(rollout_rows)==2
ys=[f(r[1]) for r in rollout_rows];bars=axs[1].bar(['512','4,096'],ys,color=BLUE,width=.55)
axs[1].set_ylim(0,195);axs[1].set_xlabel('Training response cap (tokens)');axs[1].set_ylabel('Evaluation output tokens/s');axs[1].grid(axis='y',alpha=.2);axs[1].set_axisbelow(True)
for b,v in zip(bars,ys):axs[1].text(b.get_x()+b.get_width()/2,v+3,f'{v:.2f}',ha='center',fontsize=8)
fig.tight_layout();fig.savefig(ROOT/'figures/cross_size_scaling.pdf');fig.savefig(ROOT/'figures/cross_size_scaling.png',dpi=170);plt.close(fig)
# New objective figure: every plotted number is a frozen report cell.
nt=alltables['2026-09-09_dflash_nanocoder_objectives.md']
live=next(t for t in nt if t['header'][0]=='Objective' and 'tok/s' in t['header'])
probe=next(t for t in nt if t['header'][0]=='Fit')
labels=['native','uniform','decay7','auf'];display=['Native','Uniform','Decay','AUF']
ce=[f(next(r for r in probe['rows'] if r[0]==k)[1]) for k in labels]
speed=[f(next(r for r in live['rows'] if r[0]==k)[2]) for k in labels]
tau=[f(next(r for r in live['rows'] if r[0]==k)[4]) for k in labels]
fig,axs=plt.subplots(1,3,figsize=(6.6,2.25))
for ax,values,title in zip(axs,[ce,tau,speed],['Ordinary CE (lower better)','Live acceptance length','Speed / native']):
 bars=ax.bar(display,values,color=[GRAY,BLUE,BLUE,ORANGE]);ax.set_title(title,fontsize=8);ax.tick_params(axis='x',labelsize=7,rotation=25);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 ax.set_ylim(0,max(values)*1.18)
 for b,v in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,b.get_height()+max(values)*.025,f'{v:.3f}',ha='center',fontsize=7)
fig.tight_layout();fig.savefig(ROOT/'figures/nanocoder_objectives.pdf');fig.savefig(ROOT/'figures/nanocoder_objectives.png',dpi=170);plt.close(fig)
# Convert Markdown inline notation to LaTeX; no numerical cell changes.
chars={'&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','\\':r'\textbackslash{}',
'×':r'\(\times\)','→':r'\(\to\)','−':'-','–':'--','—':'---','≥':r'\(\ge\)','≤':r'\(\le\)','±':r'\(\pm\)','τ':r'\(\tau\)','μ':r'\(\mu\)','µ':r'\(\mu\)','∥':r'\(\parallel\)','⊥':r'\(\perp\)','∈':r'\(\in\)','…':r'\ldots{}','’':"'",'“':'``','”':"''"}
def esc(s):return ''.join(chars.get(c,c) for c in s).replace(r'\_',r'\_\allowbreak{}').replace('/',r'/\allowbreak{}')
def tex(s):
 chunks=re.split(r'(\$[^$]+\$|`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]*\))',s);out=[]
 for x in chunks:
  if x.startswith('$'):out.append(x)
  elif x.startswith('`'):
   value=x[1:-1]
   out.append(r'\nolinkurl{'+value+'}' if re.fullmatch(r'[0-9a-f]{32,64}',value) else r'\texttt{'+esc(value)+'}')
  elif x.startswith('**'):out.append(r'\textbf{'+tex(x[2:-2])+'}')
  elif x.startswith('[') and '](' in x:out.append(tex(x[1:x.index('](')]))
  else:out.append(esc(x))
 return ''.join(out)
order=['dflash_cross_size.md']+sorted(n for n in reports if n!='dflash_cross_size.md')
out=[r'\section{Complete quantitative results}\label{app:tables}',r'Tables below retain the in-scope numerical evidence from frozen completed-study reports. Study methods above specify inherited fitting costs when a diagnostic table has no new training. Reused controls remain repeated for comparison and are not independent measurements. Screening and heldout cohorts, base and adapted targets, and timing layouts are distinct. A dash or an inherited entry is not an estimate. Completed NanoCoder expansion, dense supervision and objective studies are included. The section placement is provisional for this expanded reading draft. Table values retain reported precision.']
count=0
for n in order:
 title=reports[n].splitlines()[0].lstrip('# ')
 out.append(r'\clearpage\subsection{'+tex(title)+'}'+r'\label{study:'+n.replace('.md','')+'}')
 out.append(r'\noindent '+r'\textit{Evidence snapshot:} '+r'\nolinkurl{'+n+'}'+'.')
 # Include each opening interpretation as context; no operational log history.
 paras=reports[n].split('\n\n');opening=paras[1]
 opening=re.sub(r'\b(before|the|all|All|from|to|by|at|and|exact|falls|rises|contributes|Approximately|rank)(?=\d)',r'\1 ',opening)
 opening=re.sub(r'(?<=[a-z,])(?=128\b)', ' ', opening)
 opening=opening.replace('prompts,17,128','prompts, 17,128')
 out.append(tex(opening))
 for j,t in enumerate(alltables[n]):
  count+=1;head=t['header'];rows=t['rows'];N=len(head)
  # Widths reflect cell lengths; cap long prose influence, keeping minimum numeric widths.
  weights=[]
  for c in range(N):
   median=np.median([len(re.sub(r'\$|\\[a-zA-Z]+','',r[c])) for r in rows]) if rows else 6
   weights.append(min(28,max(7,median,len(head[c])*.48)))
  weights=np.array(weights)/sum(weights)
  widths=[float(w)*(5.5-(N-1)*.045) for w in weights]
  spec='@{}'+''.join('>{\\raggedright\\arraybackslash}p{'+f'{w:.3f}'+'in}' for w in widths)+'@{}'
  size=r'\footnotesize' if N<=5 else r'\scriptsize'
  out.append(r'\begingroup'+size+r'\setlength{\tabcolsep}{1.6pt}\renewcommand{\arraystretch}{1.18}')
  out.append(r'\begin{longtable}{'+spec+'}')
  out.append(r'\caption{'+tex(title)+': '+tex(t['section'])+'.'+r'}\\')
  header=' & '.join(tex(h) for h in head)+r' \\'
  out.extend([r'\toprule',header,r'\midrule\endfirsthead',r'\toprule',header,r'\midrule\endhead',r'\bottomrule\endfoot'])
  out.extend(' & '.join(tex(c) for c in r)+r' \\' for r in rows)
  out.extend([r'\end{longtable}',r'\endgroup'])
(ROOT/'generated/all_results.tex').write_text('\n'.join(out))
(ROOT/'data/asset_audit.json').write_text(json.dumps({'reports':len(reports),'tables':count,'table_rows':sum(len(t['rows']) for ts in alltables.values() for t in ts),'domain_gain':domain_gain_values},indent=2))
(ROOT/'generated/evidence_counts.tex').write_text(r'\newcommand{\CompletedReportCount}{'+str(len(reports))+'}\n'+r'\newcommand{\CompletedTableCount}{'+str(count)+'}\n')
print('Built',len(list((ROOT/'figures').glob('*.pdf'))),'PDF/PNG figures and',count,'complete tables.')
