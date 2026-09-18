"""Switch controller only after both current allocations are scheduler-confirmed terminal.
Never clear failed/claimed stages: interruption diagnosis and exact checkpoint resume
remain a separate review. Uses the same single-controller lock as the current runner.
"""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parent
OLD=R.parent/'dflash_mse50_20260914'
terminal={'COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}
lock=(R/'handoff.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not (R/'controller_next_launch.json').exists(), 'Continuation already launched'
def states():
 raw=subprocess.check_output(['sacct','-n','-X','-j','33960,33961','--format=JobIDRaw,State','-P'],text=True)
 return {parts[0]:parts[1].split()[0].rstrip('+') for line in raw.splitlines() if len(parts:=line.split('|'))>=2 and parts[0] in ['33960','33961']}
while True:
 try:
  observed=states()
 except subprocess.CalledProcessError:
  time.sleep(15);continue
 ready=len(observed)==2 and all(x in terminal for x in observed.values())
 (R/'handoff_status.json').write_text(json.dumps({'old_states':observed,'ready':ready,'checked_unix':time.time()},indent=2)+'\n')
 if ready:break
 time.sleep(15)
# Stop only the controller process whose exact command points to the old project script.
# Its Slurm children are already terminal because both allocations are terminal.
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  argv=(p/'cmdline').read_bytes().split(b'\0')
  if str(OLD/'controller.py').encode() in argv:
   os.kill(int(p.name),signal.SIGTERM)
 except (FileNotFoundError,ProcessLookupError,PermissionError):pass
# Acquiring and releasing the existing lock proves the old controller has exited.
with (OLD/'controller.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 fcntl.flock(f,fcntl.LOCK_UN)
with (R/'controller_next.log').open('ab',buffering=0) as log:
 proc=subprocess.Popen(['python3',str(R/'controller_next.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(R/'controller_next_launch.json').write_text(json.dumps({'pid':proc.pid,'old_terminal_states':observed,'allocations':{'node08':'33992','node09':'33993'},'launched_unix':time.time(),'automatic_failed_stage_retry':False},indent=2)+'\n')
