"""Accumulate canonical scheduler statistics outside GPU model computation."""
from vllm.v1.metrics.loggers import StatLoggerBase
from dataclasses import asdict
class CounterLogger(StatLoggerBase):
 totals={}
 def __init__(self,vllm_config,engine_index=0):pass
 def log_engine_initialized(self):pass
 def record(self,scheduler_stats,iteration_stats,mm_cache_stats=None,engine_idx=0):
  if scheduler_stats is None or scheduler_stats.spec_decoding_stats is None:return
  values=asdict(scheduler_stats.spec_decoding_stats)
  for k,v in values.items():
   if isinstance(v,(int,float)):
    if k=='num_spec_tokens':self.totals[k]=v
    else:self.totals[k]=self.totals.get(k,0)+v
   elif isinstance(v,list):
    before=self.totals.setdefault(k,[0]*len(v));assert len(before)==len(v)
    self.totals[k]=[a+b for a,b in zip(before,v)]
