"""Small AUF contract fixtures plus independently persisted live/probe audits."""
from common import *
import argparse,torch,types,subprocess
p=argparse.ArgumentParser();p.add_argument('--phase',choices=['probe','body'],required=True);a=p.parse_args()
if a.phase=='probe':
 samples={}
 for d in ['math','kicad','nanocoder']:
  x=json.loads((R/'validation'/f'probe_{d}.json').read_text());assert x['passed'] and len(x['rows'])==2
  assert max(g['svd_reconstruction_relative_error'] for g in x['geometry'].values())<1e-10
  for row in x['rows']:
   native=row['conditions']['native']
   for kind in ['individual','pooled']:
    for n,z in zip(native['anchors'],row['conditions'][kind+'_zero']['anchors']):
     assert n['prediction_ids']==z['prediction_ids'] and n['ce']==z['ce']
   for cond in row['conditions'].values():
    for block in cond['anchors']:
     assert all(v>=0 for v in block['ce'])
     prefix=1
     for ok,v,survive in zip(block['correct'],block['valid'],block['prefix_match']):
      prefix*=int(ok);assert survive==prefix
   assert row['group_id'] not in x['calibration_ids']
  samples[d]={'rows':[r['group_id'] for r in x['rows']],'svd_errors':{k:g['svd_reconstruction_relative_error'] for k,g in x['geometry'].items()},'seconds':x['seconds']}
 put(R/'validation/probe_release.json',{'passed':True,'domains':samples,'scope':'gate outputs, canonical CE, zero correction and SVD algebra validated; manual sample recorded locally'})
else:
 load_upstream()
 from objectives import configure
 raw=types.SimpleNamespace(draft_model=types.SimpleNamespace(candidate_selector=None),lm_head=torch.nn.Identity(),lk_loss_type='ce',_selector_objective_enabled=False)
 configure(raw,'auf');records=[]
 for name,wrong,eligible in [('all_correct',[],list(range(1,16))),('first_failure',[1],list(range(1,16))),('middle_failure',[7],list(range(1,16))),('last_failure',[15],list(range(1,16))),('masked_anchor',[0],list(range(1,16))),('short_tail',[4],list(range(1,5)))]:
  logits=torch.zeros(1,1,16,3);logits[...,0]=3
  for j in wrong:logits[0,0,j,1]=5
  logits.requires_grad_();labels=torch.zeros(1,1,16,dtype=torch.long);mask=torch.zeros_like(labels,dtype=torch.float);mask[...,eligible]=1
  z=raw._dflash_objective_chunk_terms(logits,labels,mask,labels);first=next((j for j in eligible if j in wrong),eligible[-1]);support=[j for j in eligible if j<=first]
  ce=torch.nn.functional.cross_entropy(logits.flatten(0,2),labels.flatten(),reduction='none');expected=ce[support].mean();actual=z.ce_loss_num/z.loss_den
  assert torch.allclose(actual,expected) and int(z.loss_den)==len(support)
  actual.backward();nonzero=torch.nonzero(logits.grad.abs().sum(-1).flatten()).flatten().tolist();assert nonzero==support
  records.append({'case':name,'included_positions':support,'gradient_positions':nonzero,'manual_loss':float(expected.detach()),'actual_loss':float(actual.detach())})
 summaries={}
 for d in ['math','kicad','nanocoder']:
  v=json.loads((R/'validation'/f'body_check_{d}.json').read_text());assert v['passed']
  refs={x['group_id']:x for x in json.loads((R/'setup'/f'{d}_references.json').read_text())};domain=[]
  for kind,side in [('native','native'),('body','mapped')]:
   x=json.loads((R/'measurements'/f'{d}_gate_{kind}'/(side+'.json')).read_text());assert x['complete']
   for r in x['rows']:
    y=refs[r['group_id']];assert (r['output_ids'],r['finish_reason'])==(y['output_ids'],y['finish_reason'])
    assert r['device'][0]['device_name']=='NVIDIA L40S'
    domain.append({'variant':kind,'group_id':r['group_id'],'output_tokens':len(r['output_ids']),'finish_reason':r['finish_reason'],'seconds':r['seconds']})
  summaries[d]=domain
 put(R/'validation/body_release.json',{'passed':True,'AUF_fixtures':records,'live_domains':summaries,'provenance':{'upstream_revision':json.loads((R/'setup/upstream_contract.json').read_text())['revision'],'upstream_module_sha256':{str(p.relative_to(UP)):sha(p) for p in [UP/'specforge/modeling/draft/dflash.py',UP/'specforge/algorithms/common/dflash_family_model.py']},'AUF_sha256':sha(R/'objectives.py'),'model_sha256':sha(R/'model.py'),'trainer_sha256':sha(R/'train.py')},'manual_audit':'target equality and short/long/stop/length samples reviewed before full release'})
print('RELEASE_VALIDATED',a.phase,flush=True)
