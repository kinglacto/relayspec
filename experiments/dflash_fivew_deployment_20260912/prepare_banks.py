"""Build immutable serving banks from explicitly selected matched checkpoints."""
from pathlib import Path
import argparse,json,torch,hashlib
from safetensors.torch import load_file
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--selection',type=Path,required=True);a=p.parse_args();cfg=json.loads(a.selection.read_text());assert cfg['selection_finalized']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
weights=[];body=[];provenance={}
for d in ['math','kicad','nanocoder']:
 m=cfg['domains'][d]['mapped'];b=cfg['domains'][d]['body']
 for k in ['cohort_sha256','unique_examples','presentations','response_cap','anchors','objective','updates']:
  assert m['recipe'][k]==b['recipe'][k],(d,'unmatched',k)
 assert m['recipe']['objective']=='AUF'
 for mode,x in [('mapped',m),('body',b)]:
  assert sha(x['checkpoint'])==x['checkpoint_sha256'];assert Path(x['summary']).is_file()
  actual=json.loads(Path(x['summary']).read_text());assert actual['optimizer_steps']==x['recipe']['updates'] and actual['anchors_per_example']==x['recipe']['anchors']
  assert x['recipe']['fit_seconds']==actual['training_seconds']
 state=torch.load(m['checkpoint'],weights_only=True,map_location='cpu');assert set(state)=={f'fc.A.{i}' for i in range(5)}
 fusion=load_file(cfg['native_draft_weights'])['fc.weight'].float()
 weight=torch.cat([fusion[:,i*2560:(i+1)*2560]@state[f'fc.A.{i}'].float() for i in range(5)],1).bfloat16()
 exported=load_file(m['export_weights'])['fc.weight']
 relative_error=float((weight.float()-exported.float()).norm()/exported.float().norm().clamp_min(1e-20))
 assert relative_error<1e-4,('Reconstruction differs beyond FP32/BF16 rounding',d,relative_error)
 # Serve the exact already-evaluated export, not its CPU GEMM reconstruction.
 m['reconstruction_relative_error']=relative_error;m['served_export_sha256']=sha(m['export_weights']);weights.append(exported)
 st=torch.load(b['checkpoint'],weights_only=True,map_location='cpu');assert not any(k.startswith('fc.') for k in st);body.append(st);provenance[d]={'mapped':m,'body':b}
bank={'domains':['math','kicad','nanocoder'],'rank':128,'alpha':256,'layers':{}}
for i in range(5):
 bank['layers'][str(i)]={}
 for n in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']:
  group='self_attn' if n in ['q_proj','k_proj','v_proj','o_proj'] else 'mlp';prefix=f'layers.{i}.{group}.{n}'
  vals={l:torch.stack([s[prefix+f'.lora_{l}.default.weight'] for s in body]) for l in ['A','B']}
  assert vals['A'].shape[1]==vals['B'].shape[2]==128
  bank['layers'][str(i)][n]=vals
(R/'setup').mkdir(exist_ok=True);torch.save(bank,R/'setup/body_bank.pt');torch.save({'architecture':'five-W','domains':bank['domains'],'weights':torch.stack(weights)},R/'setup/triple_bank.pt')
(R/'setup/selection.json').write_text(json.dumps(cfg,indent=2));(R/'setup/bank_provenance.json').write_text(json.dumps({'domains':provenance,'bank_hashes':{n:sha(R/'setup'/n) for n in ['body_bank.pt','triple_bank.pt']}},indent=2))
print('BANKS_PREPARED; GPU gates still required')
