"""Paired fixed-anchor changes from sampled18K to dense18K, no new model calls."""
from pathlib import Path
import json
R=Path(__file__).resolve().parent
a=json.loads((R.parent/'dflash_nanocoder_scale_20260909/results/probe_scale.json').read_text())
b=json.loads((R/'results/probe_dense.json').read_text())
assert len(a['rows'])==len(b['rows'])==128
transitions={k:{'count':0,'ce_reduction':0.} for k in ['wrong_wrong','wrong_correct','correct_wrong','correct_correct']}
lengths={'extended':0,'shortened':0,'unchanged':0};tokens=0
for x,y in zip(a['rows'],b['rows']):
    assert x['group_id']==y['group_id']
    aa=x['conditions']['1.0']['anchors'];bb=y['conditions']['1.0']['anchors'];assert len(aa)==len(bb)
    for u,v in zip(aa,bb):
        assert (u['anchor'],u['label_ids'],u['valid'])==(v['anchor'],v['label_ids'],v['valid'])
        nu=sum(u['prefix_match']);nv=sum(v['prefix_match'])
        lengths['extended' if nv>nu else 'shortened' if nv<nu else 'unchanged']+=1
        for i,valid in enumerate(u['valid']):
            if valid:
                k=('correct' if u['correct'][i] else 'wrong')+'_'+('correct' if v['correct'][i] else 'wrong')
                transitions[k]['count']+=1;transitions[k]['ce_reduction']+=u['ce'][i]-v['ce'][i];tokens+=1
out={'tokens':tokens,'anchors':sum(lengths.values()),'prefix_changes_vs_sampled':lengths,'transitions_vs_sampled':transitions,'mean_ce_reduction':sum(v['ce_reduction'] for v in transitions.values())/tokens}
(R/'results/paired_probe.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
