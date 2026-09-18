from pathlib import Path
import json,numpy as np,argparse
R=Path(__file__).resolve().parent;p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='original');a=p.parse_args();raw=json.loads((R/f'results/probe_{a.checkpoint}.json').read_text());stats={};transitions={k:{'count':0,'ce_reduction':0.} for k in ['wrong_wrong','wrong_correct','correct_wrong','correct_correct']};first={'native_failed_anchors':0,'extended_past_native_first_failure':0,'earlier_failure_after_adaptation':0};positions=[]
for mode in ['0.0','1.0']:
 ce=[];ok=[];full=[];lens=[]
 for row in raw['rows']:
  for b in row['conditions'][mode]['anchors']:
   v=np.array(b['valid']);q=np.array(b['correct']);ce.extend(np.array(b['ce'])[v]);ok.extend(q[v]);lens.append(int(np.array(b['prefix_match'])[v].sum()))
   if v.all():full.append(bool(q.all()))
 stats[mode]={'ce':float(np.mean(ce)),'top1':float(np.mean(ok)),'full15_agreement':float(np.mean(full)),'mean_fixed_prefix_accepted_draft':float(np.mean(lens)),'tokens':len(ce),'anchors':len(lens)}
for row in raw['rows']:
 for n,m in zip(row['conditions']['0.0']['anchors'],row['conditions']['1.0']['anchors']):
  assert n['anchor']==m['anchor'] and n['label_ids']==m['label_ids'] and n['valid']==m['valid']
  valid=np.array(n['valid']);nc=np.array(n['correct'])[valid];mc=np.array(m['correct'])[valid];nl=int(np.array(n['prefix_match'])[valid].sum());ml=int(np.array(m['prefix_match'])[valid].sum())
  if nl<len(nc):first['native_failed_anchors']+=1;first['extended_past_native_first_failure']+=int(ml>nl)
  first['earlier_failure_after_adaptation']+=int(ml<nl)
  for j in np.flatnonzero(valid):
   key=('correct' if n['correct'][j] else 'wrong')+'_'+('correct' if m['correct'][j] else 'wrong');transitions[key]['count']+=1;transitions[key]['ce_reduction']+=n['ce'][j]-m['ce'][j]
for k in range(15):
 pairs=[(n,m) for row in raw['rows'] for n,m in zip(row['conditions']['0.0']['anchors'],row['conditions']['1.0']['anchors']) if n['valid'][k]]
 positions.append({'position':k+1,'eligible_anchors':len(pairs),'native_top1':float(np.mean([n['correct'][k] for n,m in pairs])),'mapped_top1':float(np.mean([m['correct'][k] for n,m in pairs])),'native_prefix_survival':float(np.mean([n['prefix_match'][k] for n,m in pairs])),'mapped_prefix_survival':float(np.mean([m['prefix_match'][k] for n,m in pairs]))})
out={'checkpoint':a.checkpoint,'stats':stats,'transitions':transitions,'first_failure':first,'positions':positions,'geometry':raw['geometry'],'scope':'128 fixed held-out prompts; up to8 evenly spaced anchors each; descriptive diagnostics, not live verifier visit distribution'};(R/f'results/analysis_{a.checkpoint}.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='positions'},indent=2))
