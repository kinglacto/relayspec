"""Storage checks for a full target without dynamically installed target LoRAs."""
from math_metrics import MetricsWorker
class QuantizedWorker(MetricsWorker):
 def sd_assert_sharing(self):
  from vllm.lora.layers.base import BaseLayerWithLoRA
  t=self.model_runner.model;d=self.model_runner.drafter.model
  for module in [d.model.embed_tokens,d.lm_head,t.model.embed_tokens,t.lm_head]:
   assert not isinstance(module,BaseLayerWithLoRA)
  assert d.model.embed_tokens.weight.data_ptr()==t.model.embed_tokens.weight.data_ptr()
  assert d.lm_head.weight.data_ptr()==t.lm_head.weight.data_ptr()
  return {'passed':True,'weight_storage_shared':True,'target_has_dynamic_lora':False,
          'same_embedding_object':d.model.embed_tokens is t.model.embed_tokens,
          'contract':'Full quantized target: direct module sharing is valid; there is no target-only LoRA wrapper to isolate.'}
