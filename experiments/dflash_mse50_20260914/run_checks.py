"""Small checks only; this script never approves or scales a run."""
import subprocess,sys,json
from pathlib import Path
r=Path(__file__).resolve().parent
node=sys.argv[1]
commands=[]
if node=='node08':
 commands=[[sys.executable,str(r/'capture_phase2.py'),'--pair','T2','--segment','prompt_response','--examples','4096','--preflight'],[sys.executable,str(r/'validate_phase2.py'),'T2'],[sys.executable,str(r/'capture_lora.py'),'--domain','nanocoder','--gate']]
elif node=='node09':
 commands=[[sys.executable,str(r/'capture_phase2.py'),'--pair','T3','--segment','prompt_response','--examples','4096','--preflight'],[sys.executable,str(r/'validate_phase2.py'),'T3'],[sys.executable,str(r/'capture_lora.py'),'--domain','kicad','--gate']]
else:raise ValueError(node)
for command in commands:
 print('CHECK',command,flush=True)
 subprocess.run(command,check=True)
(r/f'checks_{node}_done.json').write_text(json.dumps({'passed':True,'commands':commands},indent=2))
