"""Revalidate existing cross-size artifacts; no training, LoRA or new family."""
import sys,json,subprocess,shlex,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'dflash_lora_pilot_20260906'))
import sweep_r3 as s
s.R=R;s.REMOTE='/tmp/yashas.kotre/spec_decode/experiments/'+R.name
s.c.HERE=R;s.c.REMOTE=s.REMOTE
# Import this family's specs without accidentally using LoRA pilot specs.
import importlib.util
spec=importlib.util.spec_from_file_location('cross_size_specs',R/'specs.py')
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
variants=[m.Variant.parse(x) for x in json.loads((R/'setup/frozen_variants.json').read_text())]
labels=[x.id for x in variants]+['mapped512','mapped4096']
sources=['runtime_revalidate_r1.py','benchmark_revalidate_r1.py','worker_revalidate_r1.py','revalidate_r1.py','modules.py','transfer_runtime.py','specs.py','data.py']
def hashes():return {n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in sources}
def sync():
 jid=s.access()
 try:
  names=sources+[str(p.relative_to(R)) for p in (R/'setup').glob('revalidate_*')]+[str(p.relative_to(R)) for p in (R/'validation').glob('revalidate_*')]
  tar=subprocess.Popen(['tar','-cf','-','-C',str(R),*names],stdout=subprocess.PIPE)
  subprocess.run(['ssh',s.c.USER+'@turing.iiit.ac.in','ssh node12 '+shlex.quote('tar -xf - -C '+s.REMOTE)],stdin=tar.stdout,check=True)
  tar.wait();assert tar.returncode==0
 finally:s.c.ssh('scancel '+jid)
s.sync=sync
def fetch(phase):
 jid=s.access()
 try:
  raw=s.c.remote('from pathlib import Path\nimport json\nprint(json.dumps({str(p):p.read_text() for p in Path("measurements/revalidate_'+phase+'").glob("worker_*/*") if p.is_file()}))')
  for n,t in json.loads(raw).items():
   p=R/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(t)
 finally:s.c.ssh('scancel '+jid)
def audit(phase):
 count=4 if phase=='gate' else 128
 out={}
 for label in labels:
  p=R/'measurements'/('revalidate_'+phase)/'worker_0'/(label+'-r0.jsonl')
  rows=[json.loads(l) for l in p.read_text().splitlines()]
  assert len(rows)==count and len({x['group_id'] for x in rows})==count
  assert all(x['exact_ar_match'] and x['timing_valid'] for x in rows)
  summary=json.loads(p.with_suffix('.summary.json').read_text())
  refs=json.loads(p.with_name(label+'-references.json').read_text())
  assert all(x['passed'] for x in refs) and all(x['passed'] for x in summary['attachment_check'])
  out[label]=dict(count=count,seconds=sum(x['wall_seconds'] for x in rows),tokens=sum(x['output_tokens'] for x in rows),accepted=sum(x['accepted_draft_tokens'] for x in rows),steps=sum(x['verification_iterations'] for x in rows),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),references=refs,finish_reasons=sorted(set(x['finish_reason'] for x in rows)))
 result=dict(passed=True,source_sha256=hashes(),pipelines=out)
 s.c.write(R/'validation'/('revalidate_'+phase+'.json'),result)
 print(json.dumps(result,indent=2))
 return result

def launch(phase):
 assert phase in ('gate','full')
 if phase=='full':
  g=json.loads((R/'validation/revalidate_gate.json').read_text())
  assert g['passed'] and g['manually_audited'] and g['source_sha256']==hashes()
 count,cap=(4,256) if phase=='gate' else (128,2048)
 contract=dict(scope=labels,count=count,cap=cap,training=False,lora=False,controls='reuse equivalence_ar128 AR8 and equivalence_full native8',checkpoint='unchanged exported artifacts',backend='vLLM; batch-invariant native verifier; FULL CUDA graphs; compilation mode 0',deviations=['L40S/vLLM instead of upstream H200/Transformers','128 NuminaMath prompts','Custom frozen cross-size draft wrappers; RMS operators captured in CUDA graphs without torch.compile'],source_sha256=hashes())
 s.c.write(R/'setup'/('revalidate_'+phase+'_contract.json'),contract)
 stages=[]
 for i,label in enumerate(labels):
  mode=str(Path(s.REMOTE)/'setup/variants'/f'{label}.json') if label.startswith('C_') else label
  stages.append(s.shell(f'revalidate_{phase}_{i:02}',f'python benchmark_revalidate_r1.py {shlex.quote(mode)} --split eval --count {count} --cap {cap} --tag revalidate_{phase}','export VLLM_BATCH_INVARIANT=1\nunset SD_VERIFIER_AUDIT\nunset SD_EQ_EAGER'))
 s.c.state('revalidating_cross_size_'+phase)
 s.tasks(stages);fetch(phase);audit(phase)
 s.c.state('cross_size_'+phase+'_complete_pending_audit')
if __name__=='__main__':
 if sys.argv[1]=='fetch':fetch(sys.argv[2])
 elif sys.argv[1]=='audit':audit(sys.argv[2])
 else:launch(sys.argv[1])
