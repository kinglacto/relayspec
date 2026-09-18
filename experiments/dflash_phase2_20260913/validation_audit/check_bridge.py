"""Execute the co-author's archived bridge audit, with only import plumbing changed."""
import sys,types,importlib.util
from pathlib import Path
from types import SimpleNamespace
import hashlib,json
root=Path('/home/yashas.kotre/spec_decode/phase2_shared_audit');base=Path('/tmp/yashas.kotre/spec_decode')
pkg=types.ModuleType('upstream_bridge');pkg.__path__=[str(root)];sys.modules['upstream_bridge']=pkg
helper=types.ModuleType('upstream_bridge.pilot_data');helper.sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();helper.write=lambda p,x:Path(p).write_text(json.dumps(x,indent=2)+'\n');sys.modules[helper.__name__]=helper
spec=importlib.util.spec_from_file_location('upstream_bridge.vocab_support_audit',root/'vocab_support_audit.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
models=base/'experiments/dflash_phase2_20260913/validation_audit/bridge_models';models.mkdir(exist_ok=True)
for name,path in [('qwen4-source',base/'model_staging/dflash_qwen3_4b/target'),('llama8-source',base/'model_staging/phase2_llama/llama8-source')]:
 if not (models/name).exists():(models/name).symlink_to(path,target_is_directory=True)
mod.main(SimpleNamespace(models=models,bridge=root/'bridge.json',out=base/'experiments/dflash_phase2_20260913/validation_audit/T4_bridge.json'))
