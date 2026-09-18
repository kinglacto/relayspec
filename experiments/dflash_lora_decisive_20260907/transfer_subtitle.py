from common import *
import control as s
import subprocess,shlex
s.sync();j=s.access()
try:
 folder='model_staging/qwen3_4b_subtitle_lora_20260908'
 cmd='cd '+shlex.quote(s.BASE)+' && tar -xf -'
 tar=subprocess.Popen(['tar','-cf','-','-C',str(BASE),folder],stdout=subprocess.PIPE)
 subprocess.run(['ssh',s.c.USER+'@turing.iiit.ac.in','ssh node12 '+shlex.quote(cmd)],stdin=tar.stdout,check=True);tar.wait();assert tar.returncode==0
finally:s.c.ssh('scancel '+j)
print('Subtitle adapter transferred to node12 spec_decode')
