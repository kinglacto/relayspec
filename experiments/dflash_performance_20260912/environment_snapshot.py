from pathlib import Path
import importlib.metadata as m,json,hashlib,subprocess,os
R=Path(__file__).resolve().parent
root=Path(m.distribution('vllm').locate_file('vllm'))
files=['config/vllm.py','config/compilation.py','v1/sample/rejection_sampler.py','v1/sample/sampler.py','model_executor/models/qwen3_dflash.py','v1/spec_decode/dflash.py']
x={'versions':{n:m.version(n) for n in ['torch','vllm','transformers','triton','safetensors']},'source_hashes':{f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files if (root/f).exists()},'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader'],text=True),'node':os.uname().nodename,'python':os.sys.version}
(R/'setup/environment.json').write_text(json.dumps(x,indent=2))
