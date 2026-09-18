"""Publication-exportable views of audited confirmation results."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    fresh=json.loads((R/'results/confirmation.json').read_text())['targets'];extra=json.loads((R/'results/confirmation_compression.json').read_text());summary=json.loads((R/'results/summary.json').read_text());body=json.loads((R/'results/body_compression.json').read_text())
    fig,axs=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    labels=['Original','Rank 1','Rank 2','Remove\ntop 2','Rank 56']
    vals=[fresh['adapted']['original'],extra['fusion_svd1_from_r56'],extra['fusion_svd2_from_r56'],extra['fusion_tail_after2'],fresh['adapted']['fusion_r56']]
    y=[x['acceptance']['mean_acceptance_length'] for x in vals]
    axs[0].bar(labels,y,color=['#999999','#92c5de','#2166ac','#b2182b','#4393c3'])
    for i,v in enumerate(y):axs[0].text(i,v+.07,f'{v:.3f}',ha='center',fontsize=9)
    axs[0].set_ylim(0,6.3);axs[0].set_ylabel('Mean acceptance length (bonus included)');axs[0].set_title('Direction interventions · seed 42',fontsize=11)
    labels=['Fusion rank 56','Fusion compressed rank 2','Drafter LoRA rank 3','Body compressed rank 1','Full mapper']
    keys=['fusion_r56','fusion_svd2_from_r56','draft_r3']
    native=fresh['adapted']['original']['seconds']
    for i,k in enumerate(keys):
        vs=np.array([x['speedup'] for x in summary['three_seed'][k]['per_seed']])
        axs[1].errorbar(vs.mean(),i,xerr=vs.std(ddof=1),fmt='o',color='#2166ac' if k.startswith('fusion') else '#b2182b',capsize=4)
    axs[1].plot(body['speedup_vs_original'],3,'s',color='#b2182b');axs[1].plot(extra['full_mapper']['speedup_vs_original'],4,'s',color='#555555')
    axs[1].set_yticks(range(5),labels);axs[1].invert_yaxis();axs[1].axvline(1,color='#999999',ls=':');axs[1].set_xlim(min(.98,body['speedup_vs_original']-.02),max(1.30,body['speedup_vs_original']+.02))
    axs[1].set_xlabel('Speedup vs original drafter');axs[1].set_title('Three seeds: mean ± SD\nSquares: one-checkpoint controls',fontsize=10)
    for k,label,color in [('fusion_r56','Fusion rank 56','#2166ac'),('draft_r3','Drafter LoRA rank 3','#b2182b')]:
        values=[fresh[t][k]['speedup_vs_original'] for t in ['base','adapted']]
        axs[2].plot(['Base target','LoRA target'],values,'o-',color=color,label=label)
    axs[2].axhline(1,color='#999999',ls=':');axs[2].set_ylim(.99,1.3);axs[2].set_ylabel('Speedup vs each target’s original drafter');axs[2].set_title('Same trained adapters · seed 42',fontsize=11);axs[2].legend(fontsize=8,loc='upper left')
    for ax in axs:ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('128 reserved GSM8K prompts · greedy / 2,048-token cap · vLLM / L40S · exact AR agreement',fontsize=11)
    fig.savefig(R/'results/confirmation.png',dpi=180);fig.savefig(R/'results/confirmation.pdf');plt.close(fig)
if __name__=='__main__':main()
