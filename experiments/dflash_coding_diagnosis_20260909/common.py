from pathlib import Path
import json,sys,hashlib
R=Path(__file__).resolve().parent;ROOT=R.parents[1];PAIR=ROOT/'model_staging/dflash_qwen3_4b'
OLD=ROOT/'experiments/dflash_lora_pilot_20260906';sys.path.append(str(OLD))
UP=ROOT/'experiments/dflash_lora_objective_20260907/upstream/SpecForge'
DOMAINS=['math','kicad','rust','cs']
FAMILIES=['dflash_lora_objective_20260907','dflash_kicad_mapping_20260908','dflash_coding_lora_20260908','dflash_cs_awq_20260909']
ADAPTERS=[ROOT/'model_staging/qwen3_4b_math_lora_20260906/math_grpo',ROOT/'experiments/dflash_kicad_mechanism_20260908/adapter',ROOT/'experiments/dflash_coding_lora_20260908/adapter',None]
FACTORS=[ROOT/'experiments/dflash_moe_deployment_20260909/setup/math_r56.pt']+[ROOT/'experiments'/f/'modules/full/fusion_r56/final.pt' for f in FAMILIES[1:]]
def put(p,s):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(s,indent=2)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def upstream():
 import types
 sys.path.insert(0,str(UP));import specforge.modeling
 name='specforge.modeling.draft'
 if name not in sys.modules:
  package=types.ModuleType(name);package.__path__=[str(UP/'specforge/modeling/draft')];sys.modules[name]=package
 from specforge.modeling.draft.dflash import DFlashDraftModel
 from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel
 return DFlashDraftModel,OnlineDFlashModel
