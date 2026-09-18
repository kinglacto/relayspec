from pathlib import Path
import importlib.metadata as m,json,hashlib,os
R=Path(__file__).resolve().parent;root=Path(m.distribution('vllm').locate_file('vllm'))
files=['lora/request.py','lora/punica_wrapper/punica_gpu.py','v1/worker/lora_model_runner_mixin.py','model_executor/models/qwen3_dflash.py']
for name in files:assert (root/name).is_file(),name
x={'versions':{n:m.version(n) for n in ['vllm','torch','transformers','numpy']},'canonical_source_sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in files},'pooled_export':os.environ.get('SD_POOLED_EXPORT'),'inherited_bank_sha256':hashlib.sha256(Path(os.environ['SD_BATCH_BANK']).read_bytes()).hexdigest(),'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.py')},'job_id':os.environ['SLURM_JOB_ID']}
(R/'setup'/f"runtime_{os.environ['SLURM_JOB_ID']}.json").write_text(json.dumps(x,indent=2)+'\n')
