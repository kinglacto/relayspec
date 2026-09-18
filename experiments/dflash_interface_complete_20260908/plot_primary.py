"""Standalone final scientific figure; no partial results."""
from collect import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 m=json.loads((R/'results/primary_metrics.json').read_text());m={k:v for k,v in m.items() if v['complete']};assert all('math/maps_r'+str(r) in m for r in [2,30,56,112])
 fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained',squeeze=False);ranks=[2,30,56,112]
 for i,domain in enumerate(['math']):
  for j,(field,label) in enumerate([('speedup_native','Speed / original drafter'),('tau','Mean acceptance length (including bonus)')]):
   ax=axes[i,j];ys=[m[f'{domain}/maps_r{r}'][field] for r in ranks];ax.plot(ranks,ys,'o-',label='Five whole replacement maps',color='#3366aa');ax.axhline(m[domain+'/fusion_r50'][field],color='#bb5522',label='Residual fusion rank 50 (matches map rank 30 budget)');ax.axhline(m[domain+'/maps_full'][field],color='#666666',ls='--',label='Five full matrices (32.8M parameters)')
   if field=='speedup_native':ax.axhline(1,color='black',lw=.8,ls=':')
   ax.set_xscale('log',base=2);ax.set_xticks(ranks,labels=[str(r) for r in ranks]);ax.set_xlabel('Rank per replacement map');ax.set_ylabel(label);ax.set_title(domain);ax.grid(alpha=.2)
 handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',fontsize=8)
 dest=R/'results/figures';dest.mkdir(parents=True,exist_ok=True);fig.savefig(dest/'architecture.pdf');fig.savefig(dest/'architecture.png',dpi=200);plt.close(fig)
 with (R/'results/primary_metrics.csv').open('w') as f:
  fields=['configuration','count','tokens','seconds','tokens_per_second','tau','draft_only_tau','accepted','proposed','iterations','acceptance_rate','speedup_native','speedup_ar','caps','exact'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for k,v in m.items():w.writerow({'configuration':k,**{n:v[n] for n in fields[1:]}})
 with (R/'results/acceptance_survival.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['configuration','draft_position','accepted_count','verification_iterations','survival'])
  for k,v in m.items():
   for i,(n,s) in enumerate(zip(v['accepted_by_position'],v['survival']),1):w.writerow([k,i,n,v['iterations'],s])
if __name__=='__main__':main()
