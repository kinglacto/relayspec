"""Resume the same study; retry only read-only Slurm status queries."""
from controller_2048 import *
import controller_2048 as original
_base_ssh = original.ssh
def ssh(cmd):
 if not cmd.startswith(("sacct ", "squeue ")):
  return _base_ssh(cmd)
 for attempt in range(12):
  try:
   return subprocess.check_output(["ssh", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2", USER+"@turing.iiit.ac.in", cmd],text=True,timeout=60)
  except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
   if isinstance(e,subprocess.CalledProcessError) and e.returncode!=255:raise
   print("STATUS_QUERY_RETRY",attempt+1,repr(e),flush=True)
   if attempt==11:raise
   time.sleep(10)
original.ssh=ssh
if __name__=="__main__":
 try:pipeline()
 except Exception as e:state("stopped: "+repr(e));raise
