"""Original 4B dense pooling implementation; custom storage integration only.

Math engine contract: lora_objective/capture_r3.py.
KiCad/NanoCoder engine contracts: their original runtime.llm(pool=True).
No replacement hidden-state extractor, merged adapter or Transformers fallback.
"""
import sys
from common import *

def capture_dense(scope,case,records,folder,fingerprint):
    import torch
    os.environ['VLLM_BATCH_INVARIANT']='1'
    original=ROOT/'experiments/dflash_lora_pilot_20260906'
    sys.path.insert(0,str(original))
    # Spawned vLLM workers must resolve the same registered model module.
    os.environ['PYTHONPATH']=str(original)+os.pathsep+os.environ.get('PYTHONPATH','')
    import capture_runtime
    from sampling import key
    index=folder/'capture_index.json'
    write(index,{key(r['full_ids']):dict(boundary=len(r['prompt_token_ids']),group_id=r['id']) for r in records})
    assert len(read(index))==len(records),'Duplicate token sequences in capture batch'
    os.environ['SD_CAPTURE_INDEX']=str(index);os.environ['SD_CAPTURE_DENSE_CHECK']='1'
    capture_runtime.install()
    from vllm import LLM,PoolingParams
    from vllm.lora.request import LoRARequest
    rank=64 if scope=='4b_kicad' else 32
    assert read(resolve(case['adapter'])/'adapter_config.json')['r']<=rank
    assert read(resolve(case['draft'])/'config.json')['dflash_config']['target_layer_ids']==[1,9,17,25,33]
    kwargs=dict(model=str(resolve(case['target'])),dtype='bfloat16',enable_lora=True,
                max_lora_rank=rank,max_loras=1,max_model_len=5120 if scope=='4b_math' else 8192,
                max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.8,
                enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,
                generation_config='vllm',runner='pooling',hf_overrides={'architectures':['CaptureQwen3ForCausalLM']},
                pooler_config={'task':'token_embed'},enable_chunked_prefill=False,
                compilation_config={'mode':0},async_scheduling=False)
    if scope=='4b_nanocoder':kwargs.update(tokenizer=str(resolve(case['tokenizer'])),disable_log_stats=False)
    engine=LLM(**kwargs);request=LoRARequest(scope,1,str(resolve(case['adapter'])))
    write(folder/'capture_engine.json',dict(kwargs=kwargs,adapter=str(resolve(case['adapter'])),
          original_capture_sha256=sha(original/'capture_runtime.py'),dense=True,aux_layers=[2,10,18,26,34]))
    for off in range(0,len(records),8):
        batch=records[off:off+8]
        assert all(len(r['full_ids'])<=kwargs['max_model_len'] for r in batch)
        outputs=engine.encode([{'prompt_token_ids':r['full_ids']} for r in batch],pooling_task='token_embed',
                             pooling_params=PoolingParams(task='token_embed'),lora_request=request,use_tqdm=False)
        assert len(outputs)==len(batch)
        for row,output in zip(batch,outputs):
            h=output.outputs.data.to(dtype=torch.bfloat16,device='cpu').contiguous()
            assert h.shape==(len(row['full_ids']),12800) and torch.isfinite(h).all()
            payload=dict(rows=[dict(group_id=row['id'],prompt_token_ids=row['prompt_token_ids'],
                                   output_ids=row['output_ids'],full_ids=row['full_ids'])],features=[h],fingerprint=fingerprint)
            dest=folder/'features'/f"{digest(row['id'])}_target.pt";dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(dest)
