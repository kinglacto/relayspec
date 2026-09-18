import json
from math_pipeline_r1 import R,llm,inputs,request,rows,put
from vllm import SamplingParams
ar=json.loads((R/'measurements/probe/ar.json').read_text())['rows'];sp=json.loads((R/'measurements/probe/native.json').read_text())['rows'];engine=llm(spec=True);ins=inputs(engine,rows('eval')[:8]);checks=[]
for i,(a,b) in enumerate(zip(ar,sp)):
 for j,(x,y) in enumerate(zip(a['output_ids'],b['output_ids'])):
  if x!=y:break
 else:continue
 prefix=ins[i]['prompt_token_ids']+a['output_ids'][:j]
 o=engine.generate([{'prompt_token_ids':prefix}],SamplingParams(temperature=0,max_tokens=1,logprobs=20),lora_request=request(),use_tqdm=False)[0].outputs[0]
 lp=o.logprobs[0];values={str(k):v.logprob for k,v in lp.items()};gap=abs(values[str(x)]-values[str(y)]) if str(x) in values and str(y) in values else None
 checks.append({'index':i,'position':j,'ar_token':x,'spec_token':y,'forced_argmax':o.token_ids[0],'target_logprobs':values,'candidate_logprob_gap':gap})
put(R/'validation/math_disagreements_spec.json',checks);print(json.dumps(checks))
