"""Bind the historical 16,384-question cohort for the E3 baseline; CPU only.

No reselection, no generation and no GPU release. Historical cache provenance
is preserved; missing files cause failure rather than reducing the sample count.
"""
import argparse
from common import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--pair',required=True,choices=['T1','T2','T4']);a=p.parse_args()
    source=ROOT/'experiments/dflash_phase2_remaining_20260915/prompts.json'
    data=read(source);rows=data['rows'] if isinstance(data,dict) else data
    assert len(rows)==16384 and len({r['id'] for r in rows})==16384
    config=read(ROOT/'experiments/dflash_phase2_20260913/configs'/f'{a.pair}.json')
    blocked={r.get('id',r.get('group_id')) for path in config['eval'].values() for r in read(resolve(path))}
    assert not blocked&{r['id'] for r in rows}
    folder=(ROOT/'experiments/dflash_mse50_20260914/cache/prompt_response/T1' if a.pair=='T1'
            else ROOT/'experiments/dflash_phase2_remaining_20260915/artifacts'/a.pair/'features')
    items=[]
    for row in rows:
        rid=row['id'];stem=digest(rid)
        if a.pair=='T1':
            path=folder/(stem+'.pt');assert path.is_file(),str(path)
            items.append(dict(id=rid,paired_path=str(path.relative_to(ROOT))))
        else:
            target=folder/(stem+'_target.pt');sourcepath=folder/(stem+'_source.pt')
            assert target.is_file() and sourcepath.is_file(),rid
            items.append(dict(id=rid,target_path=str(target.relative_to(ROOT)),source_path=str(sourcepath.relative_to(ROOT)),fraction=.25,segment='prompt_response'))
    manifest=dict(pair=a.pair,cohort='historical_original',fraction=.25,items=items,
        original_prompt_sha256=sha(source),source_prompt_path=str(source.relative_to(ROOT)),preflight_only=False,
        qualification='All original IDs and feature files present; inherited cache provenance; no new fit or solve release')
    manifest['contract']=digest(manifest)
    write(HERE/'manifests'/f'{a.pair}_canonical.json',manifest)
    print(a.pair,len(items),'original records bound; full solve remains gated')

if __name__=='__main__':main()
