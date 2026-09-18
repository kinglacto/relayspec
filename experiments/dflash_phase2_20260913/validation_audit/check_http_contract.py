import os,sys,asyncio,json
from pathlib import Path
r=Path('/tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913');sys.path.insert(0,str(r));os.environ['PHASE2_CONFIG']=str(r/'validation_audit/T1.json');os.environ['PHASE2_METHOD']='ar'
import serve_server as s
from fastapi import HTTPException
bad=[{}, {'input_ids':[],'max_tokens':1},{'input_ids':[-1],'max_tokens':1},{'input_ids':[s.TARGET_VOCAB_SIZE],'max_tokens':1},{'input_ids':[True],'max_tokens':1},{'input_ids':['1'],'max_tokens':1},{'input_ids':[1],'max_tokens':True},{'input_ids':[1],'max_tokens':2049},{'input_ids':[1]*8192,'max_tokens':1}]
async def main():
 report=[]
 for x in bad:
  try:await s.generate(x);report.append(False)
  except HTTPException as e:report.append(e.status_code==422)
 valid=await s.generate({'input_ids':[1],'max_tokens':1})
 result={'invalid_cases':len(bad),'all_rejected_422':all(report),'valid_stream_contract':valid.media_type=='application/x-ndjson','passed':all(report) and valid.media_type=='application/x-ndjson'}
 (r/'validation_audit/http_contract.json').write_text(json.dumps(result,indent=2));print(result)
asyncio.run(main())
