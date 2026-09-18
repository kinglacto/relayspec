import json,sys,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
BASE=R.parents[1]
OLD=R.parent/'dflash_lora_pilot_20260906'
PAIR=BASE/'model_staging/dflash_qwen3_4b'
SOURCE=R.parent/'dflash_lora_objective_20260907'
PREV=R
UP=SOURCE/'upstream/SpecForge'
sys.path.append(str(OLD))
def put(path,data):
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load_upstream():
 """Import unchanged concrete upstream modules without unrelated strategy imports."""
 import types
 sys.path.insert(0,str(UP))
 import specforge.modeling
 name='specforge.modeling.draft'
 if name not in sys.modules:
  package=types.ModuleType(name);package.__path__=[str(UP/'specforge/modeling/draft')];sys.modules[name]=package
 from specforge.modeling.draft.dflash import DFlashDraftModel
 from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel,create_dflash_sdpa_mask
 return DFlashDraftModel,OnlineDFlashModel,create_dflash_sdpa_mask

DOMAINS=["math","kicad","rust"]
FAMILIES=["dflash_lora_objective_20260907","dflash_kicad_mapping_20260908","dflash_coding_lora_20260908"]
def domains(bank):
 assert bank in ["pair","triple"]
 return DOMAINS[:2 if bank=="pair" else 3]
