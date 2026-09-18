"""Add a fresh AR8 reference using four disjoint 32-prompt workers."""
import json,subprocess,shlex,hashlib
import run_equivalence as e
s=e.s;R=e.R
gate=json.loads((R/'validation/equivalence_gate.json').read_text())
assert gate['passed'] and gate['manually_audited']
original=(R/'benchmark_equivalence_r1.py').read_text()
assert hashlib.sha256(original.encode()).hexdigest()==gate['benchmark_sha256']
expected=original.replace('type=int,choices=[0,1],default=0','type=int,default=0').replace('args=ap.parse_args();label=args.mode;mode=label','args=ap.parse_args();assert 0<=args.worker_index<args.workers;label=args.mode;mode=label')
assert (R/'benchmark_equivalence_r2.py').read_text()==expected
def sync():
 jid=s.access()
 try:
  names=['benchmark_equivalence_r2.py','run_ar128.py']+[str(p.relative_to(R)) for p in (R/'setup').glob('eq_ar128_*.sh')]
  tar=subprocess.Popen(['tar','-cf','-','-C',str(R),*names],stdout=subprocess.PIPE)
  subprocess.run(['ssh',s.c.USER+'@turing.iiit.ac.in','ssh node12 '+shlex.quote('tar -xf - -C '+s.REMOTE)],stdin=tar.stdout,check=True)
  tar.wait();assert tar.returncode==0
 finally:s.c.ssh('scancel '+jid)
s.sync=sync
extra='export VLLM_BATCH_INVARIANT=1\nunset SD_VERIFIER_AUDIT\nunset SD_EQ_EAGER'
stages=[s.shell(f'eq_ar128_{w}',f'python benchmark_equivalence_r2.py ar8 --split eval --count 128 --cap 2048 --tag equivalence_ar128 --worker-index {w} --workers 4',extra) for w in range(4)]
s.c.state('ar128_corrected_runtime_running')
s.tasks(stages)
jid=s.access()
try:
 raw=s.c.remote('from pathlib import Path\nimport json\nprint(json.dumps({str(p):p.read_text() for p in Path("measurements/equivalence_ar128").glob("worker_*/*") if p.is_file()}))')
 for name,txt in json.loads(raw).items():
  p=R/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(txt)
finally:s.c.ssh('scancel '+jid)
s.c.state('ar128_complete_pending_three_way_audit')
