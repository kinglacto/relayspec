"""CPU integrity audit of full selected-record collection, before fitting."""
import argparse
from common import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--collection',required=True);a=p.parse_args()
    import torch
    torch.set_num_threads(2)
    folder=resolve(a.collection);c=read(folder/'contract.json');s=read(folder/'capture_summary.json');key=digest(c)
    assert s['complete'] and not s['preflight'] and s['contract']==key
    assert not s['skipped'] and s['records']==len(c['missing_ids'])
    expected=set(c['missing_ids']);files=list((folder/'rollouts').glob('*.json'))
    assert len(files)==len(expected)
    seen=set();tokens=0;caps=0;feature_files=0
    for f in files:
        r=read(f);rid=r['id'];assert rid in expected and rid not in seen;seen.add(rid)
        assert r['contract']==key and r['full_ids']==r['prompt_token_ids']+r['output_ids']
        assert 2<=len(r['output_ids'])<=4096 and r.get('cap',4096)==4096
        assert r['finish_reason'] in ['stop','length']
        if r['finish_reason']=='length':assert len(r['output_ids'])==4096
        caps+=r['finish_reason']=='length';tokens+=len(r['output_ids'])
        sides=['target','source'] if c['scope'].startswith('T') else ['target']
        lengths=[]
        for side in sides:
            item=torch.load(folder/'features'/f'{digest(rid)}_{side}.pt',weights_only=True,mmap=True,map_location='cpu')
            assert item['fingerprint']==key
            if c['scope'].startswith('T'):
                assert item['id']==rid
                h=item['features'];assert len(h)==len(item['positions'])>0
            else:
                saved=item['rows'][0];h=item['features'][0]
                assert saved['group_id']==rid and saved['full_ids']==r['full_ids']
                assert saved['prompt_token_ids']==r['prompt_token_ids'] and saved['output_ids']==r['output_ids']
                assert h.shape==(len(r['full_ids']),12800 if c['scope'].startswith('4b') else 20480)
            assert h.dtype==torch.bfloat16 and torch.isfinite(h).all()
            lengths.append(len(h));feature_files+=1
        assert len(set(lengths))==1
    assert seen==expected
    write(folder/'integrity_audit.json',dict(passed=True,contract=key,records=len(seen),response_tokens=tokens,cap_hits=caps,feature_files=feature_files,scope='Full sequence/tensor integrity, not task accuracy or a GPU fitting release'))
    print(c['scope'],'integrity passed',len(seen),'records',tokens,'response tokens',flush=True)

if __name__=='__main__':main()
