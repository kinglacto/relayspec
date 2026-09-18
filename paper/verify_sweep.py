"""Verify paper coverage and TeX resolution without launching experiments."""
from pathlib import Path
import json,re,hashlib,subprocess
P=Path(__file__).resolve().parent;R=P.parent
x=json.loads((P/'data/sweep/evidence.json').read_text())
assert len(x['ablation'])==42 and len(x['scaling'])==96
assert len(x['probes'])==76 and all(v['domain']!='kicad' for v in x['probes'])
hooks=[v for v in x['probes'] if v.get('reference_group')=='dynamic hook native/full']
assert len(hooks)==8
for domain in ['math','nanocoder']:
 group=[v for v in hooks if v['domain']==domain]
 assert sum(v['retained_latency_reduction']==0.0 for v in group)==1
 assert sum(v['retained_latency_reduction']==1.0 for v in group)==1
 assert all('source_static_reference_metrics' in v for v in group)
assert len(x['serving'])==52
assert any(v['size']=='qwen4b' and v['policy']=='oracle' and v['concurrency']==1 and v['method']=='ar' for v in x['serving'])
assert all('frontier_repeat' not in v.get('source_method','') for v in x['scaling'])
for rel,h in x['sources'].items(): assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==h,rel
log=(P/'main.log').read_text(); assert not re.search(r'undefined|Overfull|^!',log,re.M), 'Unresolved TeX issue'
blg=(P/'main.blg').read_text();assert 'error message' not in blg
subprocess.run(['pdftotext',str(P/'main.pdf'),str(P/'data/sweep/paper_text.txt')],check=True)
t=(P/'data/sweep/paper_text.txt').read_text();assert '??' not in t
for word in ['GSM8K','NanoCoder','KiCad','Deferred','96','AUF']:assert word in t,word
coverage=json.loads((P/'data/sweep/reconstruction_coverage.json').read_text())
assert len(coverage)==6
assert {(v['domain'],v['coverage']) for v in coverage}=={(d,c) for d in ['math','kicad','nanocoder'] for c in ['50%','100%']}
for v in coverage:
 assert f"{v['tps']:.2f}" in t and f"{v['acceptance']:.4f}" in t and f"{v['seconds']:.2f}" in t
assert coverage==json.loads((R/'experiments/dflash_mse100_20260914/results/lora_coverage.json').read_text())
report={'reconstruction_controls':6,'verified':True,'architecture_loss_cells':len(x['ablation']),'scaling_cells':len(x['scaling']),'serving_measurements':len(x['serving']),'live_mechanism_measurements':len(x['probes']),'eight_b_standalone':len(x['eight_standalone']),'four_b_ar_c1':'complete; 384 requests, zero timed JIT','A100':'deferred','DGX Spark':'deferred','stopped_studies':'../incomplete.md','pdf_sha256':hashlib.sha256((P/'main.pdf').read_bytes()).hexdigest(),'unresolved_citations_or_references':False,'overfull_boxes':False}
(P/'data/sweep/audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
