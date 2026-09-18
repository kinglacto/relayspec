"""Independent final audit over every scientific comparison in this study."""
from common import *

def read(p):return json.loads(p.read_text())
def main():
    refs={'original':read(OLD/'measurements/full/ar.json')['rows']}
    for target in ['base','adapted']:
        refs[target]=[x for i in range(4) for x in read(R/f'measurements/confirmation_{target}_full_ar/ar_part{i}.json')['rows']]
    refs={k:{x['group_id']:x for x in rows} for k,rows in refs.items()};assert all(len(d)==128 for d in refs.values())
    pairs=[]
    for k in ['fusion_r56','draft_r3','fusion_r112','draft_r6','fusion_r224','draft_r12','fusion_full']:pairs.append((f'measurements/full_{k}/mapped.json','original'))
    for k in ['fusion_svd56','fusion_svd2_from_r56','fusion_svd4_from_r56','fusion_svd56_from_mapper']:pairs.append((f'measurements/compression_full_{k}/mapped.json','original'))
    for target in ['base','adapted']:
        ks=['original','fusion_r56','draft_r3']+(['fusion_svd2_from_r56','full_mapper','fusion_svd1_from_r56','fusion_tail_after2'] if target=='adapted' else [])
        for k in ks:pairs.append((f'measurements/confirmation_{target}_full_{k}/'+('native.json' if k=='original' else 'mapped.json'),target))
    for seed in [43,44]:
        for k in ['fusion_r56','draft_r3','fusion_svd2_from_r56']:pairs.append((f'measurements/repeat_full_adapted_seed{seed}_{k}/mapped.json','adapted'))
    pairs.append(('measurements/body_compression_full_adapted_full_draft_svd1_from_r3/mapped.json','adapted'))
    assert len(pairs)==28
    protocol={'backend':'vllm','compilation_mode':0,'cudagraph_mode':'FULL_DECODE_ONLY','batch_invariant':True,'async_scheduling':False,'cap':2048,'workers':1}
    records=[]
    for p,target in pairs:
        d=read(R/p);rows=d['rows'];by={x['group_id']:x for x in rows};ref=refs[target]
        assert d['complete'] and len(rows)==len(by)==128 and set(by)==set(ref),p
        assert {k:d[k] for k in protocol}==protocol,p
        bad=[key for key,x in by.items() if x['output_ids']!=ref[key]['output_ids'] or x['finish_reason']!=ref[key]['finish_reason']]
        records.append({'path':p,'sha256':sha(R/p),'reference':target,'exact':128-len(bad),'differences':bad,'tokens':sum(len(x['output_ids']) for x in rows)})
    out={'pipelines':len(records),'prompt_comparisons':len(records)*128,'output_tokens_compared':sum(x['tokens'] for x in records),'records':records,'all_exact':all(x['exact']==128 for x in records)}
    put(R/'results/global_token_audit.json',out);assert out['all_exact'],'Quarantine affected comparisons'
    print({k:v for k,v in out.items() if k!='records'})
if __name__=='__main__':main()
