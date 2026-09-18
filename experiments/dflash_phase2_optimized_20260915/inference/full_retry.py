"""Keep compilation-contaminated attempts, repeat only those cells after warmup."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import serving
from contract import read,put,run,sha
original=serving.measure
async def measure(pair,method,n,task,port,small,process=None):
 assert not small
 release=read(run(pair)/"validation/release.json")
 assert release["timing_wrapper_sha"]==sha(__file__)
 out=run(pair)/"serving"/f"{method}_{task}_c{n}.json"
 attempts=[]
 for attempt in range(1,4):
  try:
   await original(pair,method,n,task,port,small,process)
  except RuntimeError as error:
   if not str(error).startswith("JIT occurred during measured workload"):raise
   d=read(out)
   assert d["complete"] and d["jit_events"]>0 and not d["timing_valid"]
   destination=run(pair)/"compilation_contaminated"/f"{method}_{task}_c{n}_attempt{attempt}.json"
   assert not destination.exists()
   destination.parent.mkdir(parents=True,exist_ok=True)
   out.replace(destination)
   attempts.append(dict(attempt=attempt,jit_events=d["jit_events"],elapsed_seconds=d["elapsed_seconds"],artifact=str(destination)))
   print(f"Untimed compilation attempt preserved: {destination}",flush=True)
   if attempt==3:raise
  else:
   d=read(out);d["compilation_attempts_excluded"]=attempts
   d["timing_wrapper_sha"]=sha(__file__)
   put(out,d)
   return
serving.measure=measure
if __name__=="__main__":serving.main()
