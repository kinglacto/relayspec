"""Untimed target-greedy verifier audit under optimized configuration."""
import os,runpy,sys
from pathlib import Path
r=Path(__file__).resolve().parent
p=r/'validation'/f'{os.environ["SD_DOMAIN"]}_optimized_verifier.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
os.environ['SD_VERIFIER_AUDIT']=str(p)
os.environ['SD_RESULT_SUFFIX']='_verifier_audit'
import verifier_audit
verifier_audit.install()
# Worker subprocesses inherit SD_VERIFIER_AUDIT through sitecustomize.
sys.argv=[str(r/'benchmark.py'),'--side','native','--phase','gate','--profile','optimized']
runpy.run_path(str(r/'benchmark.py'),run_name='__main__')
