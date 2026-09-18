import json,sys,hashlib,os
from pathlib import Path
R=Path(__file__).resolve().parent
FAMILY=R
OBJECTIVE=os.environ.get('SD_OBJECTIVE','auf')
assert OBJECTIVE in ['auf','ce']
BASE=R.parents[2]
OLD=BASE/'experiments/dflash_lora_pilot_20260906'
PAIR=BASE/'model_staging/dflash_qwen3_4b'
TARGET=Path(os.environ.get('SD_TARGET_PATH',str(PAIR/'target')))
SOURCE=BASE/'experiments/dflash_lora_objective_20260907'
DOMAIN=os.environ.get("SD_DOMAIN","math")
assert DOMAIN in ["math","kicad","nanocoder"]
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
