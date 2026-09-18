from worker_metrics_r2 import MetricsWorker
class MappedWorker(MetricsWorker):
 def sd_weight_samples(self):
  import torch,hashlib
  target=self.model_runner.model;draft=self.model_runner.drafter.model
  def sample(t):
   z=t[[0,t.shape[0]//2,t.shape[0]-1]].detach().contiguous().cpu()
   return dict(shape=list(t.shape),sha256=hashlib.sha256(z.view(torch.uint8).numpy().tobytes()).hexdigest())
  return dict(target_embedding=sample(target.model.embed_tokens.weight),
   target_head=sample(target.lm_head.weight),draft_embedding=sample(draft.model.embed_tokens.weight),
   draft_head=sample(draft.lm_head.weight),draft_fusion=sample(draft.model.fc.weight),
   draft_head_tied=draft.model.embed_tokens.weight.data_ptr()==draft.lm_head.weight.data_ptr())
