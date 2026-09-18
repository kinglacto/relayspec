"""Use validated vLLM samples with the existing causal feature extractor."""
import sys,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
from contract import *
pair=sys.argv[1];prefix='preflight_vllm_date11_4096' if pair=='T3' else 'preflight_vllm_4096'
spec=importlib.util.spec_from_file_location('causal_capture',HERE/'data.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
original=m.read
def read_redirect(p):
 if Path(p)==run(pair)/'preflight_rollouts/manifest.json':return original(run(pair)/prefix/'manifest.json')
 return original(p)
m.read=read_redirect
m.capture(pair,True)
