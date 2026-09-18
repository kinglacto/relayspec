from pathlib import Path
import sys,json,torch
from accelerate import init_empty_weights
from safetensors import safe_open
R=Path(__file__).resolve().parent;ROOT=R.parents[1];sys.path.insert(0,str(R/'compat/EAGLE'))
from eagle.model.cnets import Model,LlamaAttention
from eagle.model.configs import EConfig
results=[]
for size in [4,8]:
 folder=ROOT/f'model_staging/eagle3_qwen3_{size}b';cfg=EConfig.from_pretrained(folder)
 if (folder/'model.safetensors').exists():
  with safe_open(folder/'model.safetensors',framework='pt') as inp:shapes={k:tuple(inp.get_slice(k).get_shape()) for k in inp.keys()}
 else:shapes={k:tuple(v.shape) for k,v in torch.load(folder/'pytorch_model.bin',weights_only=True,map_location='cpu',mmap=True).items()}
 with init_empty_weights():model=Model(cfg,load_emb=False)
 expected={k:tuple(v.shape) for k,v in model.state_dict().items()}
 missing=set(expected)-set(shapes);extra=set(shapes)-set(expected)
 assert missing=={'embed_tokens.weight'},missing # canonical embedding copied from target by upstream
 assert not extra,extra
 assert all(expected[k]==v for k,v in shapes.items())
 results.append({'size':size,'tensors':len(shapes),'dimensions_pass':True,'missing_expected':['embed_tokens.weight: loaded from target by upstream'],'head_dim':cfg.head_dim,'GPU_validation':False})
(R/'validation').mkdir(exist_ok=True);(R/'validation/eagle_shapes.json').write_text(json.dumps(results,indent=2));print(results)
