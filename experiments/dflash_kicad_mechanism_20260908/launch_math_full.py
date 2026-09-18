from launch_math_r2 import *
import json

def main():
 gate=json.loads((R/'validation/math_probe_r2.json').read_text());assert gate['passed'] and gate['manual_audit_complete']
 stages=[]
 for variant,scale in [('original',0),('constant',1),('centered',-1),('full',0)]:
  stages.append(c.shell('math_full_'+variant,f'python math_eval.py --variant {variant} --count 128 --tag full',EXTRA+'\nexport SD_CONTEXT_SCALE='+str(scale)))
 c.c.reconcile();c.sync()
 for stage in stages:c.c.submit(stage,gpus=1,minutes=15)
 c.c.state('math_128_evaluation_submitted')
if __name__=='__main__':main()
