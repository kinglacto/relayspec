"""Measured Math interventions; no energy-to-speed substitution."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent

def main():
    p=ROOT/'results/probes.json';d=json.loads(p.read_text());assert len(d['rows'])==17 and all(s['complete'] for s in d['status'])
    rows={x['mode']:x for x in d['rows'] if x['mode'] not in ('unmodified','hook_control')}
    names=['delta1','delta2','delta32','delta128','radial','perpendicular','fusion_remove','random_remove','restore0','restore1','restore2','restore3','restore4']
    labels=['Update rank 1','Update rank 2','Update rank 32','Update rank 128','Radial only','Perpendicular only','Leading 32 removed','Random 32 removed','Restore branch 1','Restore branch 2','Restore branch 3','Restore branch 4','Restore branch 5']
    # Per-node controls are already enforced by report_probes.py.
    assert all(rows[n]['exact_outputs']==128 for n in names)
    fig,axes=plt.subplots(1,2,figsize=(11,7.1),sharey=True,gridspec_kw={'wspace':.08})
    colors=['#477eaa']*4+['#c58732']*2+['#42845d']*2+['#9867a8']*5
    y=list(range(len(names)))
    axes[0].barh(y,[rows[n]['acceptance'] for n in names],color=colors)
    axes[1].barh(y,[rows[n]['latency_ratio'] for n in names],color=colors)
    axes[0].set_yticks(y,labels);axes[0].invert_yaxis()
    axes[0].set_xlabel('Pooled emitted tokens / verification\n(includes bonus token)')
    axes[1].set_xlabel('Latency speedup × matching control\n(below1 means slower)')
    axes[1].axvline(1,color='black',lw=1,ls='--')
    axes[1].set_xlim(0,1.18)
    for ax,field in zip(axes,['acceptance','latency_ratio']):
        for i,n in enumerate(names):ax.text(rows[n][field]+(.06 if field=='acceptance' else .012),i,f"{rows[n][field]:.3f}",va='center',fontsize=8)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    axes[0].set_xlim(0,max(rows[n]['acceptance'] for n in names)*1.2)
    fig.suptitle('T1 AUF8k mapper: causal interventions on128 Math prompts',fontsize=13)
    fig.text(.21,.025,'Same-node controls; radial/perpendicular use hook controls. Separate timing passes; one seed.\nBranch labels1–5 correspond to mapper slots0–4. These are parent-relative effects, not native speedup retained.',fontsize=8)
    fig.subplots_adjust(left=.21,right=.97,top=.91,bottom=.19)
    out=ROOT/'results/figures';out.mkdir(exist_ok=True)
    for ext in ('svg','pdf','png'):fig.savefig(out/f'math_interventions.{ext}',dpi=140)
    (out/'math_interventions_provenance.json').write_text(json.dumps({'source':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'cohorts':17,'prompts_per_cohort':128,'reported_metric':'latency_ratio is summed control seconds divided by summed intervention seconds','training_parent':'T1_sweep_auf_n8192_a32_e3'},indent=2)+'\n')
    plt.close(fig)

if __name__=='__main__':main()
