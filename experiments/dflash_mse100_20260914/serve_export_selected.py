"""Shard exported mapped draft, source E/H and folded fusion for vLLM."""
import argparse,os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
import torch
from safetensors.torch import load_file,save_file
from common import *
from plan import cell
from assets import tensor

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();c=config(a.config);require_same_tokens(c)
 assert c['pair']=='T1','P5 only T1'
 source=path(c['source_draft']);model=path(c['source_model']);out=HERE/'serving_exports'/'T1_mse50_n8192_e3_lr0.001';out.mkdir(parents=True,exist_ok=True)
 params={}
 for p in sorted(source.glob('*.safetensors')):params.update(load_file(str(p)))
 selected=read(HERE/'selected_recipe.json');assert selected['preferred_fivew_loss']=='mse' and selected['examples']==8192 and selected['mse_token_fraction']==.5
 run=R/'runs'/'T1_mse50_n8192_e3_lr0.001';summary=read(run/'summary.json');assert summary['complete'] and summary['updates']==3072 and summary['contract_sha256']==revision(c)
 overrides=load_file(str(run/'export/overrides.safetensors'));params.update(overrides)
 params['embed_tokens.weight']=tensor(model,'model.embed_tokens.weight')
 cfg=read(model/'config.json');params['lm_head.weight']=params['embed_tokens.weight'].clone() if cfg.get('tie_word_embeddings') else tensor(model,'lm_head.weight')
 draftcfg=read(source/'config.json');draftcfg.update(architectures=['Phase2DFlash'],target_hidden_size=read(path(c['target_model'])/'config.json')['hidden_size'],tie_word_embeddings=False)
 draftcfg.setdefault('dflash_config',{})['target_layer_ids']=c['target_layers']
 groups=[{'fc.weight':params.pop('fc.weight')},{'embed_tokens.weight':params.pop('embed_tokens.weight')},{'lm_head.weight':params.pop('lm_head.weight')},params]
 index={};total=0
 for i,group in enumerate(groups):
  file=f'weights-{i}.safetensors';save_file({k:v.contiguous() for k,v in group.items()},str(out/file))
  for k,v in group.items():index[k]=file;total+=v.numel()*v.element_size()
 put(out/'config.json',draftcfg);put(out/'model.safetensors.index.json',{'metadata':{'total_size':total},'weight_map':index})
 put(out/'provenance.json',{'contract_sha256':revision(c),'code_sha256':code_hashes(),'files':{p.name:sha(p) for p in out.glob('*.safetensors')},'runtime':'custom source E/H ownership; upstream verifier','cell':'T1_mse50_n8192_e3_lr0.001','source_override_sha256':sha(run/'export/overrides.safetensors'),'packer_sha256':sha(Path(__file__))})
 print(out)
if __name__=='__main__':main()
