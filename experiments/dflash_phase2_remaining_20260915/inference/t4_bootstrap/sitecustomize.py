"""T4 request-identity bridge repair; other transfers retain the pinned bootstrap."""
import os,runpy,functools
from pathlib import Path
base=Path(__file__).resolve().parents[2]
runpy.run_path(str(base/'bootstrap/sitecustomize.py'))
if os.environ.get('CROSS_BRIDGE')=='1':
 from vllm.v1.worker.gpu.model_runner import GPUModelRunner
 from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
 from experiments.handoff_transfer.cross.bridge import TextBridge
 seeds={};active={};bridges=[]
 add=GPUModelRunner.add_requests
 @functools.wraps(add)
 def add_requests(self,scheduler_output):
  result=add(self,scheduler_output)
  for r in scheduler_output.scheduled_new_reqs:seeds[r.req_id]=list(r.prefill_token_ids)
  return result
 GPUModelRunner.add_requests=add_requests
 remove=GPUModelRunner._remove_request
 @functools.wraps(remove)
 def remove_request(self,req_id):
  seeds.pop(req_id,None)
  for b in bridges:b.histories.pop(req_id,None)
  return remove(self,req_id)
 GPUModelRunner._remove_request=remove_request
 propose=DFlashSpeculator.propose
 @functools.wraps(propose)
 def request_propose(self,*args,**kwargs):
  batch=kwargs.get('input_batch',args[0] if args else None)
  if batch is not None:
   active.clear();active.update(zip(batch.idx_mapping_np[:batch.num_reqs].tolist(),batch.req_ids[:batch.num_reqs]))
  return propose(self,*args,**kwargs)
 DFlashSpeculator.propose=request_propose
 anchor=TextBridge.anchor
 def request_anchor(self,key,positions,tokens,bonus):
  if not any(b is self for b in bridges):bridges.append(self)
  rid=active[key]
  if rid not in self.histories:
   seed=seeds[rid];assert positions and positions[0]<=len(seed),'Unrepresented cached prefix'
   self.histories[rid]=seed[:positions[0]]
  try:return anchor(self,rid,positions,tokens,bonus)
  except ValueError as e:
   raise ValueError(f'{e}; request={rid},slot={key},positions={positions},tokens={tokens},bonus={bonus},history_tail={self.histories[rid][-20:]}') from e
 TextBridge.anchor=request_anchor
