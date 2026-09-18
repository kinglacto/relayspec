import sys,json,subprocess,time,os
from pathlib import Path
r=Path(__file__).resolve().parent/'queue';r.mkdir(exist_ok=True)
name=sys.argv[1];cmd=sys.argv[2:];start=time.time()
# Keep all compiler/model cache writes inside this project on the compute node.
cache=Path(__file__).resolve().parents[2]/'.cache'
env=dict(os.environ)
for key,subdir in {'XDG_CACHE_HOME':'','VLLM_CACHE_ROOT':'vllm','TORCHINDUCTOR_CACHE_DIR':'torchinductor','TRITON_CACHE_DIR':'triton','CUDA_CACHE_PATH':'cuda','HF_HOME':'huggingface'}.items():
 env[key]=str(cache/subdir)
result=subprocess.run(cmd,env=env)
x={'command':cmd,'returncode':result.returncode,'seconds':time.time()-start,'cache_root':str(cache)}
p=r/(name+('.done' if result.returncode==0 else '.failed'));p.write_text(json.dumps(x,indent=2))
sys.exit(result.returncode)
