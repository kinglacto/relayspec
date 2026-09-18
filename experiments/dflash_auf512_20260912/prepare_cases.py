from common import *
import torch
for domain in ['math','kicad','nanocoder']:
 source=R.parent/'dflash_auf_followup_20260911/features'/domain
 rows=[]
 for path in sorted(source.glob('*.pt')):
  s=torch.load(path,mmap=True,weights_only=True)
  for i,x in enumerate(s['rows']):rows.append((len(x['full_ids'])-len(x['prompt_token_ids']),str(path),i))
 assert len(rows)==4096
 rows.sort();chosen=[rows[round(i*(len(rows)-1)/31)] for i in range(32)]
 data=[];features=[]
 for length,path,i in chosen:
  s=torch.load(path,mmap=True,weights_only=True);data.append(s['rows'][i]);features.append(s['features'][i].clone())
 out=R/'features'/('check_'+domain);out.mkdir(parents=True,exist_ok=True)
 torch.save({'rows':data,'features':features},out/'00000.pt')
 put(R/'validation'/f'{domain}_coverage.json',{'unique_examples':4096,'requested_anchors':512,'effective_anchors_min':min(min(512,max(0,x[0]-1)) for x in rows),'effective_anchors_max':max(min(512,max(0,x[0]-1)) for x in rows),'bounded_lengths':[x[0] for x in chosen]})
