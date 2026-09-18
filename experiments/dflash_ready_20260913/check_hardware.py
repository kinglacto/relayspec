"""Run inside a future allocation; records actual hardware/software, never infers Spark SKU."""
import json,platform,subprocess,importlib.metadata,torch,sys
from pathlib import Path
x={'machine':platform.machine(),'platform':platform.platform(),'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'devices':[{'name':torch.cuda.get_device_name(i),'capability':torch.cuda.get_device_capability(i),'total_memory':torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())]}
for package in ['transformers','peft','vllm','triton']:
 try:x[package]=importlib.metadata.version(package)
 except importlib.metadata.PackageNotFoundError:x[package]=None
try:x['nvidia_smi']=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,memory.total,power.limit,driver_version','--format=csv'],text=True)
except (FileNotFoundError,subprocess.CalledProcessError):x['nvidia_smi']=None
print(json.dumps(x,indent=2))
