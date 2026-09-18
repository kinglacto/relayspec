"""Token-weighted fixed-prefix summaries; these are not live acceptance counts."""
from pathlib import Path
import json,csv
R=Path(__file__).resolve().parent

def summarize(rows,key):
 n=0;ce=ok=margin=0.;surv=[0]*15;eligible=[0]*15
 for row in rows:
  for a in row['conditions'][key]['anchors']:
   for k,v in enumerate(a['valid']):
    if v:
     n+=1;ce+=a['ce'][k];ok+=a['correct'][k];margin+=a['target_margin'][k];eligible[k]+=1;surv[k]+=a['prefix_match'][k]
 return dict(tokens=n,ce=ce/n,top1=ok/n,mean_margin=margin/n,survival=[s/e if e else None for s,e in zip(surv,eligible)],eligible=eligible)

def main():
 out=[];transitions={}
 for d in ['math','kicad','rust','cs']:
  x=json.loads((R/f'results/probe_{d}.json').read_text())
  counts={k:0 for k in ['both_correct','rescued','spoiled','both_wrong']};gains={k:0. for k in counts}
  for row in x['rows']:
   if row['split']!='heldout':continue
   for a,b in zip(row['conditions']['0.0']['anchors'],row['conditions']['1.0']['anchors']):
    assert a['anchor']==b['anchor'] and a['label_ids']==b['label_ids']
    for i,v in enumerate(a['valid']):
     if not v:continue
     k=('both_correct' if b['correct'][i] else 'spoiled') if a['correct'][i] else ('rescued' if b['correct'][i] else 'both_wrong')
     counts[k]+=1;gains[k]+=a['ce'][i]-b['ce'][i]
  transitions[d]={'counts':counts,'summed_ce_improvement':gains}
  for split in ['heldout','training_diagnostic']:
   rows=[r for r in x['rows'] if r['split']==split]
   for key in rows[0]['conditions']:
    z=summarize(rows,key);out.append(dict(domain=d,split=split,gamma=key,prompts=len(rows),**z))
 (R/'results/token_transitions.json').write_text(json.dumps(transitions,indent=2))
 (R/'results/fixed_prefix_summary.json').write_text(json.dumps(out,indent=2))
 for x in out:print(x['domain'],x['split'],x['gamma'],'CE',round(x['ce'],4),'top1',round(x['top1'],4),'surv1/4/15',[round(x['survival'][k],4) for k in [0,3,14]])
if __name__=='__main__':main()
