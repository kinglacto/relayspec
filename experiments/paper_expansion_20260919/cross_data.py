"""Explicit paired-feature records, including T1 half-cache → historical quarter sample.

Manifest rows name either a paired_path or target_path/source_path. No implicit
first-N selection. A manifest must carry its declared pair and selected-ID contract.
"""
from common import *
import importlib.util

def pair_record(row):
    import torch
    if 'paired_path' in row:
        r=torch.load(resolve(row['paired_path']),weights_only=True,mmap=True,map_location='cpu')
        assert r['id']==row['id'] and r['segment']=='prompt_response'
        x,y=r['paired_target'],r['paired_source']
        if r['fraction']==.5:
            src=ROOT/'experiments/dflash_mse25_20260914/sampling.py'
            spec=importlib.util.spec_from_file_location('quarter_sampling',src)
            mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
            positions=mod.select_positions(r['token_hash'],r['prompt_length'],r['sequence_length'],'prompt_response')
            lookup={p:i for i,p in enumerate(r['positions'])}
            idx=[lookup[p] for p in positions]
            x,y=x[idx],y[idx]
        else:
            assert r['fraction']==.25
    else:
        assert row['fraction']==.25 and row['segment']=='prompt_response'
        target=torch.load(resolve(row['target_path']),weights_only=True,map_location='cpu')
        source=torch.load(resolve(row['source_path']),weights_only=True,map_location='cpu')
        assert target['id']==source['id']==row['id'], 'Paired feature identity mismatch'
        assert target['fingerprint']==source['fingerprint'], 'Paired feature provenance mismatch'
        for record in [target,source]:
            positions=record['positions']
            assert len(positions)==len(record['features'])
            assert positions==sorted(set(positions)), 'Duplicate or unordered feature positions'
        x,y=target['features'],source['features']
    assert len(x)==len(y)>0 and x.ndim==y.ndim==2
    return x,y

def batch(rows,indices,device='cuda'):
    import torch
    records=[pair_record(rows[i]) for i in indices]
    n=max(len(x) for x,y in records)
    x=torch.zeros(len(records),n,records[0][0].shape[1],device=device)
    y=torch.zeros(len(records),n,records[0][1].shape[1],device=device)
    mask=torch.zeros(len(records),n,device=device)
    for j,(xx,yy) in enumerate(records):
        x[j,:len(xx)]=xx.to(device);y[j,:len(yy)]=yy.to(device);mask[j,:len(xx)]=1
    return x,y,mask
