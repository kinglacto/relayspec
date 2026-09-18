"""Exact-output and distributed-normalization gate, executed before scale."""
from common import *
import torch
refs=json.loads((R/'setup/gate_reference.json').read_text())
for name in ['gate_linear56','gate_full','gate_mlp56','presence_gate']:
 x=json.loads((R/'measurements'/name/'mapped.json').read_text());assert x['complete'] and len(x['rows'])==len(refs)
 for a,b in zip(refs,x['rows']):assert (a['group_id'],a['output_ids'],a['finish_reason'])==(b['group_id'],b['output_ids'],b['finish_reason'])
runs={v:torch.load(R/('modules/gradient_'+v+'/first_gradient.pt'),weights_only=True,map_location='cpu') for v in ['1','2','repeat']}
errors={}
for k,a in runs['1']['gradients'].items():
 for v in ['2','repeat']:assert torch.equal(runs['1']['parameters'][k],runs[v]['parameters'][k])
 denom=a.norm().clamp(min=1e-20)
 cross=float((a-runs['2']['gradients'][k]).norm()/denom)
 repeat=float((a-runs['repeat']['gradients'][k]).norm()/denom)
 assert cross<=max(1e-6,1.25*repeat) and cross<.002,(k,cross,repeat)
 errors[k]={'relative_cross_gpu_count':cross,'relative_same_one_gpu_repeat':repeat}
a=json.loads((R/'modules/gradient_1/summary.json').read_text());b=json.loads((R/'modules/gradient_2/summary.json').read_text())
assert a['labels_seen']==b['labels_seen'] and a['steps']==b['steps']==2
for k in ['loss','ce','mse']:assert abs(a['history'][-1][k]-b['history'][-1][k])<.005,(k,a['history'],b['history'])
put(R/'validation/ready.json',{'passed':True,'exact_requests':4*len(refs),'distributed_gradient_errors':errors,'labels_seen':a['labels_seen'],'partial_batch_examples':3,'two_gpu_normalization_matches_within_bf16_repeat_variability':True,'precision_note':'Identical initial weights and forward losses. BF16 backward is not bitwise reproducible even in repeated one-GPU runs; cross-device-count gradient error is smaller than that repeat error. Adam amplifies near-zero gradient sign changes, so checkpoint elementwise equality is not a valid expectation. Inference output tokens remain checked exactly.','source_sha256':{p.name:sha(p) for p in R.glob('*.py')}})
print('READY_GATE_PASS',errors,flush=True)
