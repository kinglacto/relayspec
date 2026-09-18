import sys,json
import control_r2 as s
from common import R,OLD,put,sha
from launch import EXTRA
SAFE=EXTRA+f'''
export PYTHONPATH={s.BASE}/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:{s.REMOTE}:{s.BASE}/experiments/dflash_lora_pilot_20260906
export VLLM_CACHE_ROOT={s.BASE}/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR={s.BASE}/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR={s.BASE}/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
unset SD_VERIFIER_AUDIT'''
def check_outputs(tag,count):
 ref={x['group_id']:x['output_ids'] for x in json.loads((OLD/'measurements/full/ar.json').read_text())['rows']}
 result={}
 for kind in ['mapper','lora']:
  data=s.fetch(f'measurements/{tag}_{kind}/mapped.json');assert data['complete'] and len(data['rows'])==count
  errors=[x['group_id'] for x in data['rows'] if x['output_ids']!=ref[x['group_id']]]
  result[kind]={'exact':count-len(errors),'total':count,'differences':errors}
 put(R/'validation'/f'{tag}_tokens.json',result)
 assert all(not v['differences'] for v in result.values()),'Output mismatch: stop, preserve and investigate'
 return result
def main(stage):
 gate=json.loads((R/'validation/training_check.json').read_text());assert gate['passed']
 if stage=='check_native':
  s.tasks([s.shell('capture_native_check','python capture_r2.py --tag check_native --shards 1\npython capture_audit.py',EXTRA)])
  print(s.fetch('validation/capture_audit.json'))
  s.tasks([s.shell('ddp_check_'+k,f'torchrun --standalone --nproc_per_node=2 train_distributed.py --tag check_native --kind {k} --epochs 1 --max-steps 4',EXTRA) for k in ['mapper','lora']],gpus=2)
  for k in ['mapper','lora']:print(s.fetch(f'modules/check_native/{k}/summary.json'))
  s.tasks([s.shell('export_check_'+k,f'python evaluate.py --tag check_native --variant {k} --count 8 --workers 1',SAFE) for k in ['mapper','lora']])
  print('CHECK_NATIVE_PASS',check_outputs('check_native',8))
 elif stage=='capture':
  assert all(v['exact']==v['total']==8 for v in json.loads((R/'validation/check_native_tokens.json').read_text()).values())
  s.tasks([s.shell('capture_full_'+str(w),f'python capture_r2.py --tag full --shards 128 --worker {w} --workers 4',EXTRA) for w in range(4)])
  for w in range(4):print(s.fetch(f'results/capture_full_{w}.json'))
 elif stage=='train':
  s.tasks([s.shell('train_full_'+k,f'torchrun --standalone --nproc_per_node=2 train_distributed.py --tag full --kind {k} --epochs 3',EXTRA) for k in ['mapper','lora']],gpus=2,minutes=90)
  for k in ['mapper','lora']:print(s.fetch(f'modules/full/{k}/summary.json'))
 elif stage=='eval':
  # Small final-export correctness check precedes all 128 prompts.
  s.tasks([s.shell('full_export_check_'+k,f'python evaluate.py --tag full --variant {k} --count 8 --workers 1',SAFE) for k in ['mapper','lora']])
  print(check_outputs('full',8))
  s.tasks([s.shell('full_eval_'+k+'_'+str(w),f'python evaluate.py --tag full --variant {k} --count 128 --worker {w} --workers 2',SAFE) for k in ['mapper','lora'] for w in range(2)])
  for k in ['mapper','lora']:
   for w in range(2):s.fetch(f'measurements/full_{k}/mapped_part{w}.json')
 else:raise ValueError(stage)
if __name__=='__main__':main(sys.argv[1])
