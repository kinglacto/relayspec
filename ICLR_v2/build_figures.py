"""Reproduce the three scaling panels from the appendix's recorded observations."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
D=json.loads((P/'audit/table_data.json').read_text())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors={'math':'#7fb0da','kicad':'#f2a36b','nanocoder':'#84c49a'};names={'math':'GSM8K','kicad':'KiCad','nanocoder':'NanoCoder'}
plt.rcParams['font.size']=8.5  # Figure 3 panels
fig,ax=plt.subplots(figsize=(2.6,1.70),layout='constrained')
for d in names:
 small=[r for r in D['smalllora']['rows'] if r[0]==d]
 rows=[r for r in D['scalinglora']['rows'] if r[0]==d and r[1]=='maps' and int(r[3])==32]
 points=sorted([(int(r[1].replace(',','')),100+float(r[5].strip('%'))) for r in small]+[(int(r[2]),100*float(r[5])) for r in rows])
 ax.plot(*zip(*points),'-o',ms=2.6,lw=1.1,color=colors[d],label=names[d])
ax.set_xscale('log',base=2);ax.set_xticks([16,128,1024,16384],['16','128','1,024','16,384']);ax.set_xlabel('Training examples');ax.set_ylabel('Throughput /\nunadapted (%)',fontsize=7.4,linespacing=1.0);ax.grid(alpha=.15)
fig.savefig(P/'figures/scaling_examples_corrected.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(2.6,1.70),layout='constrained')
for d in names:
 for obj,style in [('maps','-'),('body','--')]:
  rows=sorted([r for r in D['scalinglora']['rows'] if r[0]==d and r[1]==obj and int(r[2])==4096],key=lambda r:int(r[3]))
  ax.plot([int(r[3]) for r in rows],[100*float(r[5]) for r in rows],style+'o',ms=2.6,lw=1.1,color=colors[d],label=names[d]+(' maps' if obj=='maps' else ' drafter LoRA'))
ax.set_xlabel('Anchors per rollout (4,096 rollouts)');ax.set_ylabel('Throughput /\nunadapted (%)',fontsize=7.4,linespacing=1.0);ax.grid(alpha=.15)
fig.savefig(P/'figures/scaling_anchors_corrected.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(2.6,1.70),layout='constrained')
native={'math':219.7874,'gsm':177.9411,'code':151.6250,'chat':89.5033}
XCOL={'math':'#b7a2d8','gsm':colors['math'],'code':'#e8879c','chat':'#b9a36b'}  # GSM8K shares the left panels' blue
for task,col in XCOL.items():
 a=sorted([(int(r[1].replace(',','')),100*float(r[4])/native[task]) for r in D['smallcross']['rows'] if r[0]==task])
 b=sorted([(int(r[0]),100*float(r[5])) for r in D['scalingcross']['rows'] if r[2]==task and r[1]==25 and int(r[0])>=4096])
 ax.plot(*zip(*(a+b)),'-',lw=1.1,color=col,label={'math':'MATH','gsm':'GSM8K','code':'Code','chat':'Chat'}[task])
 ax.scatter(*zip(*(a+b)),s=8,marker='o',color=col)
ax.set_xscale('log',base=2);ax.set_xticks([16,128,1024,16384],['16','128','1,024','16,384']);ax.set_xlabel('Training examples');ax.set_ylabel('Throughput / native (%)',fontsize=7.4);ax.grid(alpha=.15)
fig.savefig(P/'figures/scaling_transfer_continuous.pdf');plt.close(fig)
# One legend strip for all three Figure 3 panels, printed at full text width.
from matplotlib.lines import Line2D
H=[Line2D([],[],color=c,lw=1.1,marker='o',ms=2.6,label=l) for l,c in [('GSM8K',colors['math']),('KiCad',colors['kicad']),('NanoCoder',colors['nanocoder']),('MATH',XCOL['math']),('Code',XCOL['code']),('Chat',XCOL['chat'])]]
H+=[Line2D([],[],color='#555555',lw=1.1,ls='-',label='maps'),Line2D([],[],color='#555555',lw=1.1,ls='--',label='drafter LoRA')]
fig=plt.figure(figsize=(5.5,0.2));fig.legend(handles=H,loc='center',ncol=len(H),frameon=False,fontsize=7,handlelength=1.8,columnspacing=1.1,handletextpad=.4,borderaxespad=0)
fig.savefig(P/'figures/scaling_legend.pdf')
plt.rcParams['font.size']=10
# Figure 1: three-fitting-subset means from build_expansion.py (audit/expansion_data.json).
X=json.loads((P/'audit/expansion_data.json').read_text())['table1']
# Figure 2 pastel palette: pale fills with a thin darker outline of the same hue.
PAST={'ar':dict(color='#dcdcdc',edgecolor='#a3a3a3',linewidth=.6),'native':dict(color='#a9cbe8',edgecolor='#6f9fcb',linewidth=.6),'relay':dict(color='#f8c59a',edgecolor='#e0975a',linewidth=.6)}
def opening(rows,labels,refname,title,path,ymax):
 fig,ax=plt.subplots(figsize=(3.6,2.28),layout='constrained')
 xs=range(len(rows));w=.26
 ax.bar([x-w for x in xs],[1.0]*len(rows),w,**PAST['ar'],label='AR')
 ax.bar(list(xs),[r['ref_ar'] for r in rows],w,**PAST['native'],label=refname)
 err=[r['ratio_sd']*r['ref_ar'] for r in rows]
 ax.bar([x+w for x in xs],[r['mapped_ar'] for r in rows],w,yerr=err,capsize=2,error_kw={'lw':.8},**PAST['relay'],label='RelaySpec')
 for x,r in zip(xs,rows):ax.text(x+w,r['mapped_ar']+r['ratio_sd']*r['ref_ar']+.12,f"{r['mapped_ar']:.2f}$\\times$",ha='center',va='bottom',fontsize=7.5)
 ax.set_xticks(list(xs),labels);ax.set_ylim(0,ymax);ax.set_ylabel('Speedup over AR ($\\times$)')
 ax.set_title(title,fontsize=9.5);ax.legend(frameon=False,fontsize=7.5,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.02))
 fig.savefig(P/path);plt.close(fig)
opening([r for r in X if r['kind']=='lora' and r['target'].startswith('Qwen3-4B')],['GSM8K','KiCad','NanoCoder'],'Unadapted 4B','(a) LoRA targets','figures/opening_lora.pdf',9.6)
# Right panel: T1 with math-only fits, plus in-domain fits on Code (CodeAlpaca fit on LiveCodeBench) and Chat.
def opening_cross(path):
    rows=[r for r in X if r['kind']=='cross' and r['pair']=='T1']
    E=json.loads((P/'audit/expansion_data.json').read_text())['domain']
    P1=json.loads((P/'audit/sources/p1_summary.json').read_text())['T1']
    lc=P1['lcb_indomain']; code_ar=rows[2]['ar']; chat_ar=rows[3]['ar']
    ind={2:(lc['ratio']*lc['native_tps']/code_ar, lc['ratio_sd']*lc['native_tps']/code_ar),
         3:(E['T1/chat']['fit_ratio']*E['T1/chat']['native_tps']/chat_ar, E['T1/chat']['fit_sd']*E['T1/chat']['native_tps']/chat_ar)}
    # Same-domain fits only: math fit for MATH/GSM8K, code fit (CodeAlpaca) on LiveCodeBench, chat fit on Chat.
    fit=[(r['mapped_ar'],r['ratio_sd']*r['ref_ar']) if x not in ind else ind[x] for x,r in enumerate(rows)]
    fig,ax=plt.subplots(figsize=(3.6,2.28),layout='constrained');w=.26;xs=list(range(4))
    ax.bar([x-w for x in xs],[1.0]*4,w,**PAST['ar'],label='AR')
    ax.bar(xs,[r['ref_ar'] for r in rows],w,**PAST['native'],label='Native 8B')
    ax.bar([x+w for x in xs],[v[0] for v in fit],w,yerr=[v[1] for v in fit],capsize=2,error_kw={'lw':.8},**PAST['relay'],label='RelaySpec, in-domain fit')
    for x,r in zip(xs,rows):
        ax.text(x+w,max(r['ref_ar'],fit[x][0])+.12,f"{fit[x][0]:.2f}$\\times$",ha='center',va='bottom',fontsize=7)
    ax.set_xticks(xs,['MATH','GSM8K','Code','Chat']);ax.set_ylim(0,7.4);ax.set_ylabel('Speedup over AR ($\\times$)')
    ax.set_title('(b) Qwen3-8B $\\leftarrow$ Qwen3-4B',fontsize=9.5);ax.legend(frameon=False,fontsize=6.3,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.02),handlelength=1.2,columnspacing=.8)
    fig.savefig(P/path);plt.close(fig)
    fits=['NuminaMath','NuminaMath','CodeAlpaca','Chat']; works=['MATH','GSM8K','LiveCodeBench','Chat']
    tr=[f"{w} & {fd} & {r['ar']:.2f} & {r['ref_ar']:.2f}$\\times$ & {v[0]:.2f}$\\times${{\\scriptsize$\\pm${v[1]:.2f}}}"+r'\\' for w,fd,r,v in zip(works,fits,rows,fit)]
    (P/'generated/fig2b_table.tex').write_text(r'\begin{table}[!htbp]\centering\caption{Speedups over AR behind Figure~\ref{fig:headline}(b), Qwen3-8B $\leftarrow$ Qwen3-4B with in-domain fitting data. The Code bars are LiveCodeBench with the CodeAlpaca fits. RelaySpec averages three fits ($\pm$ std. dev).}\label{tab:fig2b}'+'\n'
      +r'\footnotesize\begin{tabular}{@{}llrrr@{}}\toprule'+'\n'+r'Workload & Fitting data & AR (tokens/s) & Native drafter & RelaySpec\\\midrule'+'\n'+'\n'.join(tr)+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n')
opening_cross('figures/opening_cross.pdf')

# Figure 4: dense-map shared serving (vLLM, one L40S; same records as Table tab:serving-dense).
E=json.loads((P.parent/'paper/data/sweep/evidence.json').read_text())
SV={(z['method'],z['concurrency']):z for z in E['serving'] if z['size']=='qwen4b' and z['policy']=='oracle'}
CL=[1,4,8,16,32]
fig,axs=plt.subplots(1,2,figsize=(7.4,2.6),layout='constrained')
for ax,metric,title,ylab in [(axs[0],'aggregate_serving_tps','(a) Server throughput','Aggregate tokens/s'),
                             (axs[1],'mean_request_tps','(b) Per-request throughput','Mean per-request tokens/s')]:
    for m,label,mk,st in [('ar','Autoregressive','^',PAST['ar']),('native','Unadapted drafter','s',PAST['native']),('mapped','RelaySpec','o',PAST['relay'])]:
        ax.plot(range(len(CL)),[SV[(m,c)][metric] for c in CL],'-'+mk,lw=1.8,ms=5.5,color=st['edgecolor'],
                markerfacecolor=st['color'],markeredgecolor=st['edgecolor'],label=label)
    ax.set_xticks(range(len(CL)),[str(c) for c in CL]);ax.set_xlabel('Concurrent clients');ax.set_ylabel(ylab)
    ax.set_title(title,fontsize=10);ax.grid(axis='y',alpha=.2);ax.set_ylim(bottom=0)
axs[0].legend(frameon=False,fontsize=8.5,loc='upper left')
fig.savefig(P/'figures/relayspec_serving.pdf');plt.close(fig)
