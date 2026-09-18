"""Bounded actual-INT4-target loader and exact-decoding compatibility check."""
from pathlib import Path
import argparse,json,os,time
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['ar','native'],required=True);a=p.parse_args()
assert os.environ['VLLM_BATCH_INVARIANT']=='1'
from vllm import LLM,SamplingParams
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(R/'target',local_files_only=True)
cases=[('short','Return only the Python expression for an empty dictionary.',32),
       ('algorithm','Implement binary search in Python and explain its time complexity.',128),
       ('debug','Fix this Python function: def add(a, b): return a - b',128),
       ('multi','Explain what a hash collision is. Give a small example.',128),
       ('cap','Implement a complete AVL tree in Python with insertion and deletion.',16)]
kw=dict(model=str(R/'target'),dtype='bfloat16',max_model_len=8192,max_num_seqs=16,
        max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,
        attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',
        async_scheduling=False,compilation_config={'mode':0,'cudagraph_mode':'FULL',
        'cudagraph_capture_sizes':[1,2,4,8,16,32,64]})
if a.mode=='native':
    kw['speculative_config']={'method':'dflash','model':str(R.parents[1]/'model_staging/dflash_qwen3_4b/draft'),'num_speculative_tokens':15}
engine=LLM(**kw)
rows=[]
for key,text,cap in cases:
    messages=[{'role':'user','content':text}]
    ids=tok.apply_chat_template(messages,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
    assert isinstance(ids,list) and all(isinstance(x,int) for x in ids)
    sampling=SamplingParams(temperature=0,top_p=1,top_k=-1,max_tokens=cap,seed=0)
    t=time.perf_counter();out=engine.generate([{'prompt_token_ids':ids}],sampling,use_tqdm=False)[0].outputs[0]
    rows.append(dict(case=key,prompt_token_ids=ids,output_ids=list(out.token_ids),text=out.text,
                     finish_reason=out.finish_reason,stop_reason=out.stop_reason,seconds=time.perf_counter()-t))
result={'mode':a.mode,'target_revision':'613137616b91b93523bfea3ce03e962952e78f69',
        'target_quantization':'compressed-tensors W4A16 asymmetric group128','rows':rows,
        'purpose':'compatibility only; not a performance or task-quality estimate'}
(R/'validation'/f'{a.mode}_probe.json').write_text(json.dumps(result,indent=2)+'\n')
print('PROBE_SAVED',a.mode,flush=True)
