"""Diagnostic endpoint on the unchanged serving engine; request top-10 logprobs.
This adds output instrumentation only and is never used for benchmark timing.
Logprob collection may affect scheduling: require reproduction before explaining
an earlier disagreement from these traces.
"""
import importlib
import json
import os
import uuid
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

server = importlib.import_module('serve_graph_eagle_server' if os.environ['PHASE2_METHOD'] == 'eagle3' else 'serve_graph_server')
app = server.app
app.router.routes[:] = [r for r in app.router.routes if getattr(r, 'path', None) != '/generate']

@app.post('/generate')
async def generate(body: dict):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    ids, cap = body.get('input_ids'), body.get('max_tokens')
    if not isinstance(ids, list) or not ids or any(type(i) != int or not 0 <= i < server.TARGET_VOCAB_SIZE for i in ids) or type(cap) != int or not 0 < cap <= 2048:
        raise HTTPException(422, 'Invalid tokens/cap')
    if len(ids) + cap > server.C['max_context']:
        raise HTTPException(422, 'Context capacity exceeded')
    async def stream():
        params = SamplingParams(temperature=0, top_p=1, top_k=-1, seed=0,
                                max_tokens=cap, logprobs=10, output_kind=RequestOutputKind.DELTA)
        async for output in server.engine.generate({'prompt_token_ids': ids}, params, uuid.uuid4().hex):
            o = output.outputs[0]
            probs = [{str(token): {'logprob': value.logprob, 'rank': value.rank}
                      for token, value in position.items()} for position in (o.logprobs or [])]
            yield json.dumps({'ids': list(o.token_ids), 'finish_reason': o.finish_reason,
                              'logprobs': probs}) + '\n'
    return StreamingResponse(stream(), media_type='application/x-ndjson')
