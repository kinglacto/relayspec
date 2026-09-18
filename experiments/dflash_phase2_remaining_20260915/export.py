"""Preserve frozen source drafter and E/H; export the selected folded maps."""
from contract import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--pair',required=True);a=p.parse_args();c=config(a.pair)
import torch
from safetensors.torch import load_file,save_file
from assets import tensor
src=resolve(c['source_draft']);source=resolve(c['source_model']);dest=run(a.pair)/'serving_export'
ck=checkpoint(a.pair);summary=read(ck/'summary.json');assert summary['complete']
if a.pair=='T1':assert summary['examples']==16384 and summary['updates']==6144
else:assert summary['recipe']==RECIPE
params={}
for f in sorted(src.glob('*.safetensors')):params.update(load_file(str(f)))
w=load_file(str(ck/'export/overrides.safetensors'));assert set(w)=={'fc.weight'};params.update(w)
params['embed_tokens.weight']=tensor(source,'model.embed_tokens.weight')
params['lm_head.weight']=params['embed_tokens.weight'].clone() if read(source/'config.json').get('tie_word_embeddings') else tensor(source,'lm_head.weight')
cfg=read(src/'config.json');cfg.update(architectures=['Phase2DFlash'],target_hidden_size=read(resolve(c['target_model'])/'config.json')['hidden_size'],tie_word_embeddings=False,block_size=16)
cfg.setdefault('dflash_config',{})['target_layer_ids']=c['target_layers']
assert params['fc.weight'].shape==(c['source_width_expected'],5*c['target_width_expected'])
dest.mkdir(parents=True,exist_ok=True);index={};size=0
for i,g in enumerate([{'fc.weight':params.pop('fc.weight')},{'embed_tokens.weight':params.pop('embed_tokens.weight')},{'lm_head.weight':params.pop('lm_head.weight')},params]):
 name=f'weights-{i}.safetensors';save_file({k:v.contiguous() for k,v in g.items()},str(dest/name))
 for k,v in g.items():index[k]=name;size+=v.numel()*v.element_size()
put(dest/'model.safetensors.index.json',{'metadata':{'total_size':size},'weight_map':index});put(dest/'config.json',cfg)
put(dest/'provenance.json',dict(checkpoint_sha=sha(ck/'export/overrides.safetensors'),fingerprint=fingerprint(a.pair),files={p.name:sha(p) for p in dest.glob('*.safetensors')}))
