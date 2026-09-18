"""Three fixed-prefix FP32 diagnostics, not generation, ground truth, or approval.
Same stored Qwen weights lifted to FP32; SDPA and TF32 disabled. This deliberately
changes compute precision/backend relative to vLLM and records that distinction.
"""
import sys,json,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import config,R,path,read,put,revision,sha
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
import transformers

def main():
    c=config(R/'configs/T1.json')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tokenizer=AutoTokenizer.from_pretrained(path(c['target_model']),local_files_only=True)
    # Fixed examples: two nonreproduced original events plus one reproduced tie.
    requests=[(1,'99fef0e01c',5),(8,'bca63399d6',51),(4,'af451dd9d2',38)]
    originals={}
    for task,filename in c['eval'].items():
        for row in read(path(filename)):originals[row['id']]=row
    cases=[]
    for clients,prefix,pos in requests:
        ar=read(HERE/'validation_serving'/f'ar_c{clients}.json')
        native=read(HERE/'validation_serving'/f'native_c{clients}.json')
        a=next(x for x in ar['rows'] if x['id'].startswith(prefix))
        b=next(x for x in native['rows'] if x['id']==a['id'])
        assert a['output_ids'][:pos]==b['output_ids'][:pos] and a['output_ids'][pos]!=b['output_ids'][pos]
        row=originals[a['id']]
        prompt=row.get('prompt_token_ids')
        if prompt is None:prompt=tokenizer.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
        ids=prompt+a['output_ids'][:pos]
        cases.append({'id':a['id'],'clients':clients,'position':pos,'input_ids':ids,
                      'ar_token':a['output_ids'][pos],'spec_token':b['output_ids'][pos]})
    model=AutoModelForCausalLM.from_pretrained(path(c['target_model']),torch_dtype=torch.float32,
                                             attn_implementation='sdpa',local_files_only=True).cuda().eval()
    result={'complete':False,'full_serving_approved':False,'contract_sha256':revision(c),
            'code_sha256':sha(Path(__file__)),'transformers_version':transformers.__version__,
            'precision':'FP32 compute on original stored weights; TF32 disabled',
            'backend':'Transformers SDPA, deliberately different from serving vLLM',
            'interpretation':'Numerical sensitivity reference only; does not reproduce original vLLM execution or establish exact ground truth.', 'rows':[]}
    out=HERE/'validation/serving_fp32_reference.json'
    with torch.inference_mode():
        for case in cases:
            ids=torch.tensor([case['input_ids']],device='cuda')
            torch.cuda.synchronize();start=time.perf_counter()
            logits=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            assert torch.isfinite(logits).all()
            top=logits.topk(10);best=top.values[0]
            record={k:v for k,v in case.items() if k!='input_ids'}
            record.update(prefix_tokens=len(case['input_ids']),prefix_sha256=hashlib.sha256(json.dumps(case['input_ids']).encode()).hexdigest(),
                          top_ids=top.indices.tolist(),top_logits=top.values.tolist(),
                          ar_logit=float(logits[case['ar_token']]),spec_logit=float(logits[case['spec_token']]),
                          ar_gap_from_max=float(best-logits[case['ar_token']]),spec_gap_from_max=float(best-logits[case['spec_token']]),
                          seconds=time.perf_counter()-start)
            result['rows'].append(record);put(out,result);print(record,flush=True)
    result['complete']=True;put(out,result)
if __name__=='__main__':main()
