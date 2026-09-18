"""Custom adapters around pinned upstream DFlash/EAGLE verification."""
import importlib.util,sys
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import *
from modules import Mapper,MLPInference

def setup_mlp(c,export):
 spec=importlib.util.spec_from_file_location('parent_runtime',HERE.parent/'dflash_phase2_20260913/runtime.py');up=importlib.util.module_from_spec(spec);spec.loader.exec_module(up)
 target,wrapped,draft,tok,stops=up.setup(c,'mapped',export)
 state=torch.load(Path(export)/'mapper.pt',weights_only=True,map_location='cuda')
 m=Mapper(state['fusion'],read(path(c['target_model'])/'config.json')['hidden_size'],rank=read(HERE/'config.json')['mlp_bottleneck']).cuda();m.load_state_dict(state)
 draft.fc=MLPInference(m).cuda().eval()
 return target,wrapped,draft,tok,stops,up.dflash_generate

def setup_eagle(c,export):
 sys.path.insert(0,str(ROOT/'experiments/dflash_ready_20260913/compat/EAGLE'))
 from eagle.model.ea_model import EaModel
 from transformers import AutoTokenizer
 # Construct source draft with source embeddings and vocabulary head, then swap ONLY target.
 model=EaModel.from_pretrained(base_model_path=str(path(c['source_model'])),ea_model_path=str(ROOT/'model_staging/eagle3_qwen3_4b'),total_token=60,depth=7,top_k=10,use_eagle3=True,torch_dtype=torch.bfloat16,device_map={'':'cuda'}).eval()
 target_class=type(model.base_model);del model.base_model;torch.cuda.empty_cache()
 model.base_model=target_class.from_pretrained(path(c['target_model']),torch_dtype=torch.bfloat16,device_map={'':'cuda'},local_files_only=True).eval()
 model.config=model.base_model.config;model.hidden_size=read(path(c['target_model'])/'config.json')['hidden_size'];model.base_model_name_or_path=str(path(c['target_model']));model.tokenizer=AutoTokenizer.from_pretrained(path(c['target_model']),local_files_only=True)
 w=load_file(str(Path(export)/'overrides.safetensors'))['fc.weight'].cuda()
 model.ea_layer.fc=nn.Linear(w.shape[1],w.shape[0],bias=False,device='cuda',dtype=torch.bfloat16);model.ea_layer.fc.weight.data.copy_(w)
 assert model.ea_layer.embed_tokens.weight.shape[-1]==2560 and w.shape==(2560,3*4096)
 return model
