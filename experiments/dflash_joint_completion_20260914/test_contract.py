"""ASGI validation tests use the real route without starting a GPU engine."""
from shared import *
import os,asyncio
os.environ.update(PHASE2_CONFIG=str(P/'configs/T1.json'),PHASE2_METHOD='ar')
import httpx
from server import app
async def main():
 tests=[{'input_ids':[],'max_tokens':16},{'input_ids':[-1],'max_tokens':16},{'input_ids':[True],'max_tokens':16},{'input_ids':[1],'max_tokens':0},{'input_ids':[1],'max_tokens':2049},{'input_ids':[1]*8192,'max_tokens':1},{'max_tokens':16}]
 result=[]
 async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
  for body in tests:
   r=await client.post('/generate',json=body);assert r.status_code==422,(r.status_code,r.text)
   result.append({'input_tokens':len(body.get('input_ids',[])),'cap':body['max_tokens'],'status':r.status_code,'detail':r.json()})
 put(HERE/'validation/http_contract.json',dict(passed=True,cases=result,source_hashes=source_hashes(),note='Actual FastAPI validation route; lifespan omitted so malformed requests cannot invoke generation. Valid/EOS/cap cases use the separate live gate.'))
asyncio.run(main())
