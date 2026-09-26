"""Join audited reused records and newly collected records without resampling.

CPU only. Missing data and unaudited legacy provenance are explicit dependencies.
The output is a fitting manifest, never a launch or a GPU release.
"""
import argparse
from common import *

def choose_records(selected,old,new):
    ids=[r['group_id'] for r in selected['rows']]
    assert len(ids)==len(set(ids))==selected['examples']
    assert selected['pool_unique']>selected['examples'] and selected['new_vs_original']>0
    missing=[rid for rid in ids if rid not in old and rid not in new]
    if missing:raise ValueError(f'{len(missing)} selected records missing; no substitution permitted')
    return [new[rid] if rid in new else old[rid] for rid in ids]

def main():
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);p.add_argument('--collection',required=True)
    p.add_argument('--reuse-audit',required=True);a=p.parse_args()
    import torch
    from transformers import AutoTokenizer
    from evaluate import resolve_case
    from types import SimpleNamespace
    cross=a.scope.startswith('T');name='cross_shared' if cross else a.scope
    selected={s:read(HERE/'prompt_data'/f'{name}_subset{s}.json') for s in (43,44)}
    reuse=read(resolve(a.reuse_audit));assert reuse['passed'] and reuse['manual_audit'] and reuse['scope']==a.scope
    for seed in (43,44):
        inv=HERE/'cache_inventory'/f'{a.scope}_subset{seed}.json'
        assert reuse['inventory_sha256'][str(seed)]==sha(inv),'Cache inventory changed after provenance audit'
    old=reuse['approved_records'];assert all(r['id']==rid for rid,r in old.items())
    folder=resolve(a.collection);summary=read(folder/'capture_summary.json');contract=read(folder/'contract.json')
    assert summary['complete'] and not summary['preflight'],'Bounded features are not a full training cache'
    assert summary['contract']==digest(contract) and contract['scope']==a.scope
    assert set(contract['selected'])=={s['contract'] for s in selected.values()}
    new={}
    for rid in contract['missing_ids']:
        if cross:
            new[rid]=dict(id=rid,target_path=str(folder/'features'/f'{digest(rid)}_target.pt'),source_path=str(folder/'features'/f'{digest(rid)}_source.pt'),fraction=.25,segment='prompt_response')
        else:new[rid]=dict(id=rid,path=str(folder/'features'/f'{digest(rid)}_target.pt'),row=0)
    case=resolve_case(SimpleNamespace(pair=a.scope if cross else None,size='4b' if cross else a.scope[:2],domain=None if cross else a.scope[3:],task='math',method='mapped'))
    tok=AutoTokenizer.from_pretrained(resolve(case['tokenizer']),local_files_only=True)
    # Text-level exclusions were audited during source selection. Recheck saved
    # evaluation IDs/token prefixes against the exact runtime tokenizer as well.
    evaluations=[read(resolve(case['eval']))]
    if cross:
        cfg=read(ROOT/'experiments/dflash_phase2_20260913/configs'/f'{a.scope}.json')
        evaluations=[read(resolve(path)) for path in cfg['eval'].values()]
    blocked={r.get('group_id',r.get('id')) for group in evaluations for r in group}
    blocked_tokens={digest(r.get('prompt_token_ids') or tok.apply_chat_template(r['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)) for group in evaluations for r in group}
    checked={}
    for seed,s in selected.items():
        items=choose_records(s,old,new)
        for prompt,item in zip(s['rows'],items):
            rid=prompt['group_id'];assert rid==item['id'] and rid not in blocked
            ids=tok.apply_chat_template(prompt['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
            assert digest(ids) not in blocked_tokens
            if rid not in checked:
                if cross:
                    from cross_data import pair_record
                    x,y=pair_record(item)
                    assert x.shape[1]==5*cfg['target_width_expected'] and y.shape[1]==5*cfg['source_width_expected']
                    if rid in new:
                        rollout=read(folder/'rollouts'/f'{digest(rid)}.json')
                        assert rollout['prompt_token_ids']==ids and rollout['contract']==summary['contract']
                    checked[rid]=dict(item)
                else:
                    shard=torch.load(resolve(item['path']),mmap=True,weights_only=True,map_location='cpu')
                    row=shard['rows'][item['row']];h=shard['features'][item['row']]
                    assert row['group_id']==rid and row['prompt_token_ids']==ids
                    assert row['full_ids'][:len(ids)]==ids and len(row['full_ids'])==h.shape[0]
                    assert h.shape[1]==(12800 if a.scope.startswith('4b') else 20480)
                    n=min(len(row['full_ids']),len(ids)+4096);assert n>len(ids)+1
                    checked[rid]=dict(item,length=n,prompt_hash=digest(ids))
        m=dict(subset_seed=seed,items=[checked[r['id']] for r in items],selected_prompt_contract=s['contract'],
               reuse_audit_sha256=sha(resolve(a.reuse_audit)),collection_contract=summary['contract'],
               response_cap=4096,preflight_only=False)
        if cross:m.update(pair=a.scope,fraction=.25)
        else:m.update(size=a.scope[:2],domain=a.scope[3:],presentations=4096,unique_examples=4096,initialization_seed=42,shuffle_seed=42,anchor_seed=42)
        m['contract']=digest(m);write(HERE/'manifests'/f'{a.scope}_subset{seed}.json',m)
    print(a.scope,'bound both exact selected cohorts; no GPU work or release')

if __name__=='__main__':main()
