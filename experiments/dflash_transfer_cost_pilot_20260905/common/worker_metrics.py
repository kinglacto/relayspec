class MetricsWorker:
    def sd_stats(self):
        import torch
        d=getattr(self.model_runner,"drafter",None)
        t=getattr(d,"transfer_teacher",None)
        return dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(), teacher_graph_captures=getattr(t,"graph_captures",0), teacher_eager_prefills=getattr(t,"eager_prefills",0))
