"""Custom vLLM transfer extension; upstream verifier and DFlash proposer retained."""
import os,copy
from dataclasses import replace
from pathlib import Path
import torch
from transformers import Qwen3Config
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.config import set_current_vllm_config
from vllm.forward_context import set_forward_context
from safetensors import safe_open

ROOT=Path("/tmp/yashas.kotre/spec_decode")
SOURCE=ROOT/"model_staging/dflash_qwen3_4b/target"
AUX=(2,10,18,26,34)

def source_weights():
    for path in sorted(SOURCE.glob("*.safetensors")):
        with safe_open(path,framework="pt",device="cpu") as f:
            for key in f.keys():
                yield key,f.get_tensor(key)

class NaiveQwen3ForCausalLM(Qwen3ForCausalLM):
    def __init__(self,*,vllm_config,prefix=""):
        super().__init__(vllm_config=vllm_config,prefix=prefix)
        mc=copy.copy(vllm_config.model_config)
        mc.hf_config=Qwen3Config.from_pretrained(str(SOURCE))
        mc.hf_text_config=mc.hf_config
        mc.model=str(SOURCE)
        sc=replace(vllm_config,model_config=mc)
        with set_current_vllm_config(sc):
            self.teacher=Qwen3ForCausalLM(vllm_config=sc,prefix="teacher")
        self.teacher.set_aux_hidden_state_layers(AUX)

    def load_weights(self,weights):
        loaded=super().load_weights(weights)
        loaded.update("teacher."+x for x in self.teacher.load_weights(source_weights()))
        return loaded

class TeacherContext:
    """Independent paged teacher KV; native padded block extension and decode graphs."""
    def __init__(self,proposer,teacher):
        self.p=proposer;self.teacher=teacher
        self.graphs={};self.graph_captures=0;self.eager_prefills=0
        self.names=[m.layer_name for m in teacher.modules()
                    if hasattr(m,"layer_name") and hasattr(m,"kv_cache")]
        self.names=list(dict.fromkeys(self.names))
        assert len(self.names)==36, self.names
        self.group=None

    def metadata(self,cad):
        if self.group is None:
            for groups in self.p.runner.attn_groups:
                for group in groups:
                    if self.names[0] in group.layer_names:
                        self.group=group
            assert self.group is not None
            assert set(self.names).issubset(set(self.group.layer_names))
        attn=self.group.get_metadata_builder().build_for_drafting(
            common_attn_metadata=cad,draft_index=0)
        return {name:attn for name in self.names}

    def call(self,ids,pos,cad):
        meta=self.metadata(cad)
        slots={name:cad.slot_mapping for name in self.names}
        with set_forward_context(meta,self.p.vllm_config,num_tokens=ids.shape[0],
                                 slot_mapping=slots):
            _,aux=self.teacher(ids,pos)
            return torch.cat(aux,dim=-1)

    def __call__(self,ids,pos,cad):
        n=ids.shape[0]
        # Dynamic prefills and multi-request validation use compiled engine kernels.
        # Primary latency benchmark has one request; capture every 1..16 decode shape.
        if cad.num_reqs!=1 or n>16:
            self.eager_prefills+=1
            return self.call(ids,pos,cad)
        key=n
        if key not in self.graphs:
            si=ids.clone();sp=pos.clone()
            fields={}
            for name in ["query_start_loc","seq_lens","block_table_tensor","slot_mapping"]:
                fields[name]=getattr(cad,name).clone()
            sc=replace(cad,**fields,max_seq_len=self.p.max_model_len)
            # Compile and warm outside capture. Writes overwrite the same teacher slots.
            self.call(si,sp,sc);self.call(si,sp,sc)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            meta=self.metadata(sc)
            slots={name:sc.slot_mapping for name in self.names}
            with set_forward_context(meta,self.p.vllm_config,num_tokens=n,slot_mapping=slots):
                with torch.cuda.graph(graph):
                    _,aux=self.teacher(si,sp)
                    output=torch.cat(aux,dim=-1)
            self.graphs[key]=(si,sp,sc,graph,output)
            self.graph_captures+=1
            return output
        si,sp,sc,graph,output=self.graphs[key]
        si.copy_(ids);sp.copy_(pos)
        for name in ["query_start_loc","seq_lens","block_table_tensor","slot_mapping"]:
            getattr(sc,name).copy_(getattr(cad,name))
        graph.replay()
        return output

_INSTALLED=False
def install():
    global _INSTALLED
    if _INSTALLED:return
    _INSTALLED=True
    from vllm import ModelRegistry
    ModelRegistry.register_model("NaiveQwen3ForCausalLM",
                                 "transfer_runtime:NaiveQwen3ForCausalLM")
    from vllm.v1.spec_decode.dflash import DFlashProposer
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
    old_init=DFlashProposer.__init__
    def init(self,vllm_config,device,runner=None):
        old_init(self,vllm_config,device,runner=runner)
        self.runner=runner
    DFlashProposer.__init__=init
    old_load=DFlashProposer.load_model
    old_propose=DFlashProposer.propose
    old_e=SpecDecodeBaseProposer._maybe_share_embeddings
    old_h=SpecDecodeBaseProposer._maybe_share_lm_head

    def share_e(self,target):
        if os.environ.get("SD_TRANSFER_MODE")=="mapped":
            return
        return old_e(self,target)
    def share_h(self,target):
        if os.environ.get("SD_TRANSFER_MODE")=="mapped":
            # Qwen3-4B has tied input/output weights; both draft tensors are loaded.
            self.model.lm_head.weight=self.model.model.embed_tokens.weight
            return
        return old_h(self,target)
    def load(self,target):
        if os.environ.get("SD_TRANSFER_MODE")=="naive":
            old_load(self,target.teacher)
            self.transfer_teacher=TeacherContext(self,target.teacher)
        else:
            old_load(self,target)
    def propose(self,*args,**kwargs):
        if hasattr(self,"transfer_teacher"):
            assert not args, "Pinned GPUModelRunner uses named proposer arguments"
            kwargs["target_hidden_states"]=self.transfer_teacher(
                kwargs["target_token_ids"],kwargs["target_positions"],
                kwargs["common_attn_metadata"])
        return old_propose(self,*args,**kwargs)
    SpecDecodeBaseProposer._maybe_share_embeddings=share_e
    SpecDecodeBaseProposer._maybe_share_lm_head=share_h
    DFlashProposer.load_model=load
    DFlashProposer.propose=propose
