"""Normalize an explicitly audited historical pass; never infer old provenance.

The manifest must supply a reviewed historical contract, exact rendered input
IDs, source hashes and canonical stop-token IDs. Unknown settings block import.
No model is loaded, no generation occurs, and no scientific output is replaced.
"""
import argparse
from common import *

def convert(manifest):
    assert manifest.get('passed') and manifest.get('manual_audit') and manifest.get('provenance_evidence')
    c=manifest['contract'];assert c['timing_pass']==0 and c['cap']==2048 and c['engine']=='transformers'
    assert c['method'] in ['native','mapped']
    for k in ['eval_sha','temperature','seed','sampling_seed_policy','top_p','top_k','precision','attention','versions','artifact_sha256','device_name','timer_contract']:
        assert c.get(k) is not None,('Unresolved historical contract',k)
    prompts=manifest['input_ids_by_id'];assert len(prompts)==128
    rows=[];sources={};stops=set(manifest['stop_token_ids']);assert stops
    for item in manifest['source_files']:
        path=resolve(item['path']);assert sha(path)==item['sha256']
        sources[item['path']]=item['sha256'];raw=read(path)
        if isinstance(raw,dict):
            assert raw.get('complete') is True,'Incomplete historical file requires separate audited extraction'
            for name in ['cap','temperature','top_p','top_k']:
                if raw.get(name) is not None:assert raw[name]==c[name],('Saved contract mismatch',name)
            batch=raw.get('methods',{}).get(item.get('method_key'),raw.get('rows',[]))
        else:batch=raw
        for r in batch:
            if item.get('task') is not None and r.get('task')!=item['task']:continue
            rid=r.get('id',r.get('group_id'));assert rid in prompts
            if r.get('cap') is not None:assert r['cap']==c['cap']
            if r.get('input_ids') is not None:assert r['input_ids']==prompts[rid]
            tokens=r['output_ids'];assert r['seconds']>0 and tokens
            if tokens[-1] in stops:finish='stop'
            elif len(tokens)>=c['cap']:finish='length'
            else:raise ValueError('Historical termination unresolved: '+rid)
            if r.get('finish_reason') is not None:assert r['finish_reason']==finish
            rows.append(dict(id=rid,input_ids=prompts[rid],output_ids=tokens,seconds=r['seconds'],cap=c['cap'],
                finish_reason=finish,acceptance_lengths=r.get('acceptance_lengths',r.get('emitted_lengths',[])),
                ttft=r.get('ttft',r.get('time_to_first_token'))))
    assert len(rows)==128 and {r['id'] for r in rows}==set(prompts),'Require exactly one historical pass, no duplicate/missing prompts'
    return dict(type='audited_historical_timing_import',passed=True,manual_audit=True,contract=c,rows=rows,
                source_sha256=sources,provenance_evidence=manifest['provenance_evidence'],
                qualification='Historical recorded timing; provenance reviewed separately. Never substitute current asset hashes for unknown historical hashes.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    output=Path(a.output);assert not output.exists(),'Refusing to replace an existing historical import'
    write(output,convert(read(a.manifest)))

if __name__=='__main__':main()
