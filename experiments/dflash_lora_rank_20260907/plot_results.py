"""Export standalone research figures from audited results."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    d=json.loads((R/'results/final.json').read_text());v=d['variants']
    fig,axes=plt.subplots(1,3,figsize=(13,3.6),layout='constrained')
    for prefix,label,color in [('fusion_r','Fusion-only LoRA','#2166ac'),('draft_r','Drafter LoRA','#b2182b')]:
        rows=sorted([x for k,x in v.items() if k.startswith(prefix)],key=lambda x:x['trainable_parameters'])
        xx=[x['trainable_parameters']/1e6 for x in rows]
        axes[0].plot(xx,[x['acceptance']['mean_acceptance_length'] for x in rows],'o-',label=label,color=color)
        axes[1].plot(xx,[x['speedup_vs_original'] for x in rows],'o-',label=label,color=color)
    full=v['fusion_full']
    for ax,y in zip(axes[:2],[full['acceptance']['mean_acceptance_length'],full['speedup_vs_original']]):
        ax.axhline(y,color='#333333',ls='--',label='Full fusion (32.77M)');ax.set_xscale('log');ax.set_xlabel('Trainable parameters (millions)');ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean accepted length (bonus included)');axes[1].set_ylabel('Speedup vs original drafter')
    axes[0].legend(fontsize=8)
    s=json.loads((R/'results/spectrum.json').read_text())['variants']
    for k,label in [('full_direct','Direct full fusion'),('full_mapped','Full mapper (folded)')]:
        es=s[k]['energy_by_rank'];xx=[int(k) for k in es];axes[2].plot(xx,list(es.values()),'o-',label=label)
    axes[2].set_xscale('log');axes[2].set_ylim(0,1.02);axes[2].set_xlabel('Truncation rank');axes[2].set_ylabel('Cumulative update energy');axes[2].grid(alpha=.2);axes[2].legend(fontsize=8)
    fig.suptitle('GSM8K LoRA target · 128 exploratory prompts · one training seed',fontsize=11)
    fig.savefig(R/'results/rank_analysis.png',dpi=180);fig.savefig(R/'results/rank_analysis.pdf');plt.close(fig)
if __name__=='__main__':main()
