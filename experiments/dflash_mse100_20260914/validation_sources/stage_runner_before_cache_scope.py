import sys,json,subprocess,time
from pathlib import Path
r=Path(__file__).resolve().parent/'queue';r.mkdir(exist_ok=True)
name=sys.argv[1];cmd=sys.argv[2:];start=time.time()
result=subprocess.run(cmd)
x={'command':cmd,'returncode':result.returncode,'seconds':time.time()-start}
p=r/(name+('.done' if result.returncode==0 else '.failed'));p.write_text(json.dumps(x,indent=2))
sys.exit(result.returncode)
