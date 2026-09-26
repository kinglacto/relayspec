"""CPU-only source-pool preparation. Never generates responses or starts jobs.

Reuse pinned source data and historical preprocessing. Output prompt manifests
are NOT feature manifests and cannot be fed directly to a fitting worker.
"""
import argparse
import ast
import collections
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path
from common import ROOT, HERE, read, write, sha, digest

E = ROOT / 'experiments'
OUT = HERE / 'prompt_data'
SEEDS = [43, 44]

def text_key(s):
    return hashlib.sha256(' '.join(s.split()).encode()).hexdigest()

def user_text(row):
    return '\n'.join(m['content'] for m in row['messages'] if m['role'] == 'user')

def question_key(row):
    return text_key(row.get('question', user_text(row)))

def select(pool, n, seed, quotas=None):
    if len(pool) <= n:
        raise ValueError(f'Eligible pool {len(pool)} must exceed fitting size {n}')
    rng = random.Random(seed)
    if quotas is None:
        return rng.sample(sorted(pool, key=question_key), n)
    groups = collections.defaultdict(list)
    for row in pool:
        groups[row['source']].append(row)
    selected = []
    for source, count in sorted(quotas.items()):
        candidates = sorted(groups[source], key=lambda r: r['group_id'])
        if len(candidates) < count:
            raise ValueError(f'Insufficient source stratum: {source}')
        selected += rng.sample(candidates, count)
    rng.shuffle(selected)
    assert len(selected) == n
    return selected

def load_rows(path):
    data = read(path)
    return data['rows'] if isinstance(data, dict) else data

def store_scope(name, pool, original, heldout, n, provenance, quotas=None):
    blocked = {question_key(r) for r in heldout}
    excluded = blocked & {question_key(r) for r in pool}
    unique = {}
    for row in pool:
        k = question_key(row)
        if k not in blocked:
            unique.setdefault(k, row)
    pool = list(unique.values())
    old = {question_key(r) for r in original}
    summary = dict(scope=name, eligible_unique=len(pool), fit_examples=n,
                   original_unique=len(old), new_available=len(set(unique)-old),
                   excluded_heldout=len(excluded),
                   provenance=provenance, subsets=[], gpu_jobs_launched=False)
    if len(pool) <= n:
        summary['status'] = 'skip_subset_repeats_pool_not_larger_than_fit'
        return summary
    write(OUT / f'{name}_pool.json', dict(schema='source_prompts_only', rows=pool,
                                        provenance=provenance))
    prior = [old]
    for seed in SEEDS:
        chosen = select(pool, n, seed, quotas)
        keys = {question_key(r) for r in chosen}
        assert len(keys) == n and not keys & blocked
        if any(keys == previous for previous in prior):
            raise RuntimeError('Seed selected an unchanged cohort; do not release it')
        record = dict(schema='source_prompts_only', scope=name, subset_seed=seed,
                      rows=chosen, examples=n, pool_unique=len(pool),
                      original_overlap=len(keys & old), new_vs_original=len(keys-old),
                      previous_subset_overlap=len(keys & prior[-1]) if len(prior)>1 else None,
                      eval_text_overlap=0, init_shuffle_anchor_seed=42,
                      response_cap=4096, training_ready=False,
                      selection='Python random sample without replacement; sorted question hash; '
                                'cross source strata use sorted group IDs and original train quotas',
                      provenance=provenance)
        record['contract'] = digest(record)
        path = OUT / f'{name}_subset{seed}.json'
        write(path, record)
        summary['subsets'].append({k:v for k,v in record.items() if k not in ['rows','provenance']})
        prior.append(keys)
    summary['status'] = 'prompt_cohorts_prepared_not_gpu_released'
    return summary

def lora_sources():
    import pyarrow.parquet as pq
    p = E/'dflash_lora_pilot_20260906/setup'
    contract = read(p/'math_contract.json')
    def math_rows(split):
        return [dict(group_id=hashlib.sha256(r['question'].strip().encode()).hexdigest(),
                     question=r['question'], messages=[dict(role='user',content=contract['prompt'].format(q=r['question']))])
                for r in pq.read_table(p/'gsm8k'/f'{split}.parquet').to_pylist()]
    math_pool, math_test = math_rows('train'), math_rows('test')
    q8 = E/'dflash_ready_20260913/setup/qwen8b_data'
    scopes = [('4b_math',math_pool,load_rows(p/'math_train.json'),math_test,
               dict(dataset='openai/gsm8k',revision=contract['revision'],source_sha=sha(p/'gsm8k/train.parquet'))),
              ('8b_math',math_pool,load_rows(q8/'math_train.json'),math_test,
               dict(dataset='openai/gsm8k',revision=contract['revision'],source_sha=sha(p/'gsm8k/train.parquet')))]
    kp = E/'dflash_kicad_auf_data_scale_20260910/setup/eligible_train.json'
    scopes.append(('4b_kicad',load_rows(kp),load_rows(E/'dflash_kicad_mapping_20260908/setup/train.json'),
                   load_rows(E/'dflash_kicad_mapping_20260908/setup/quality.json'),
                   dict(dataset='AbijahKaj/kicad-netlist-sft-dataset',inherited_pool=str(kp.relative_to(ROOT)),
                        pool_sha=sha(kp),filter='Historical publisher split and tokenizer filter; direct no-tool prompts')))
    np = E/'dflash_nanocoder_scale_20260909/setup/train.json'
    nano = load_rows(np)
    test_rows=pq.read_table(E/'dflash_nanocoder_20260909/dataset/data/test-00000-of-00001.parquet').to_pylist()
    test=[dict(messages=[dict(role='user',content=r['prompt'])]) for r in test_rows]
    prov=dict(dataset='HuggingFaceH4/CodeAlpaca_20K',revision='798c567f69c8f4b12fc191015e59ee34e9afe00d',
              inherited_pool=str(np.relative_to(ROOT)),pool_sha=sha(np),filter='Historical exact prompt dedup and 3072-token limit')
    scopes.append(('4b_nanocoder',nano,load_rows(E/'dflash_nanocoder_20260909/setup/train.json'),test,prov))
    code=[dict(group_id=r['group_id'].replace('nanocoder/','codealpaca/',1),
               messages=[dict(role='system',content='You are a helpful coding assistant.')]+
                        [m for m in r['messages'] if m['role']!='system']) for r in nano]
    scopes.append(('8b_codealpaca',code,load_rows(q8/'codealpaca_train.json'),test,
                   dict(**prov,prompt='Historical generic 8B coding assistant; 8B runtime tokenization still required')))
    return scopes

def old_group_functions():
    path=E/'dflash_cross_size/src/data/prepare_dataset.py'
    tree=ast.parse(path.read_text())
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['normalize','groupkey']]
    namespace=dict(hashlib=hashlib,re=re,unicodedata=unicodedata)
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['groupkey']

def cross_sources():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    groupkey=old_group_functions()
    tok=AutoTokenizer.from_pretrained(HERE/'sources/qwen_tokenizer',local_files_only=True)
    raw=pq.read_table(HERE/'sources/numina_train_00000.parquet',columns=['problem','source']).to_pylist()
    groups={}
    suffix='\nSolve the problem and put your final answer within \\boxed{}.'
    for i,r in enumerate(raw):
        key=groupkey(r['problem'])
        if key and key not in groups:
            groups[key]=dict(group_id=key,source=r['source'],source_row=i,
                             messages=[dict(role='user',content=r['problem']+suffix)])
    selection=read(E/'dflash_transfer_cost_pilot_20260905/common/dataset/selection.json')
    assert len(groups)==selection['unique_template_groups']
    # Recover the exact historical held-out split using the original algorithm.
    strata=collections.defaultdict(list)
    for r in groups.values():strata[r['source']].append(r)
    total=sum(selection['counts'].values())
    raw_quota={s:total*len(v)/len(groups) for s,v in strata.items()}
    quota={s:int(x) for s,x in raw_quota.items()}
    for s in sorted(raw_quota,key=lambda s:raw_quota[s]-quota[s],reverse=True)[:total-sum(quota.values())]:quota[s]+=1
    lengths={}
    def acceptable(row):
        key=row['group_id']
        if key not in lengths:
            lengths[key]=len(tok.apply_chat_template(row['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False))
        return lengths[key]<=1024
    historical=[]
    for source,rows in sorted(strata.items()):
        ranked=sorted(rows,key=lambda r:hashlib.sha256(('42:'+r['group_id']).encode()).digest())
        accepted=0
        for r in ranked:
            if acceptable(r):historical.append(r);accepted+=1
            if accepted==quota[source]:break
        assert accepted==quota[source]
    historical.sort(key=lambda r:hashlib.sha256(('split42:'+r['group_id']).encode()).digest())
    original=load_rows(E/'dflash_phase2_remaining_20260915/prompts.json')
    assert [r['group_id'] for r in historical[:16384]]==[r['id'] for r in original], 'Old cohort reconstruction mismatch'
    heldout=historical[16384:]
    paths=sorted((E/'dflash_phase2_20260913/data/workloads').glob('*/*.json'))
    # Also block the complete GSM8K test source, which can appear in NuminaMath.
    blocked={r['group_id'] for r in heldout}
    for path in paths:
        for r in load_rows(path):
            txt=user_text(r)
            if txt.endswith(suffix):txt=txt[:-len(suffix)]
            blocked.add(groupkey(txt))
    for row in pq.read_table(E/'dflash_lora_pilot_20260906/setup/gsm8k/test.parquet').to_pylist():
        blocked.add(groupkey(row['question']))
    candidates=[r for r in groups.values() if r['group_id'] not in blocked]
    # Batched fast-tokenizer pass over the pool; never loads a model or CUDA.
    for start in range(0,len(candidates),512):
        batch=[r for r in candidates[start:start+512] if r['group_id'] not in lengths]
        if batch:
            encoded=tok.apply_chat_template([r['messages'] for r in batch],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
            for r,ids in zip(batch,encoded):lengths[r['group_id']]=len(ids)
    pool=[r for r in candidates if acceptable(r)]
    prov=dict(dataset='AI-MO/NuminaMath-CoT',revision=selection['revision'],first_shard_only=True,
              source_sha=sha(HERE/'sources/numina_train_00000.parquet'),
              historical_parser_sha=sha(E/'dflash_cross_size/src/data/prepare_dataset.py'),
              original_cohort_reconstructed_exactly=True,original_dev_eval_excluded=4352,
              workload_exclusion_files=[str(p.relative_to(ROOT)) for p in paths],
              filter='Original numeric-template grouping and Qwen prompt limit 1024; all configured workload cohorts and full GSM8K test excluded',
              quotas=selection['partition_source_counts']['train'])
    # Questions are shared across transfers, but outputs/features are target-specific.
    return pool,original,heldout,prov,selection['partition_source_counts']['train']

def preflight():
    groupkey=old_group_functions()
    assert groupkey('Compute 13 + 4.')==groupkey('Compute 17 + 8.')
    assert groupkey('Compute 13 + 4.')!=groupkey('Factor x squared.')
    assert groupkey(None) is None and groupkey('  ') is None
    assert text_key('a\n b')==text_key('a b')
    fake=[dict(messages=[dict(role='user',content=str(i))]) for i in range(30)]
    assert {question_key(r) for r in select(fake,10,43)}!={question_key(r) for r in select(fake,10,44)}
    assert select(fake,10,43)==select(fake,10,43)
    try:select(fake,30,43)
    except ValueError:pass
    else:raise AssertionError('Identical-cohort repeat allowed')
    scopes=lora_sources()
    for name,pool,original,test,prov in scopes:
        assert len({question_key(r) for r in original})==4096
        assert {question_key(r) for r in original}<={question_key(r) for r in pool}
        assert not {question_key(r) for r in original}&{question_key(r) for r in test}
        print(name,'pool',len(pool),'sample',user_text(pool[0])[:180])
    write(HERE/'validation/prompt_pool_preflight.json',dict(passed=True,code_sha=sha(__file__),
           checks=['same-source original membership','historical parser boundary cases','no replacement',
                   'determinism','different selected sets','pool-size skip','original train/test separation'],
           manual_audit=False))

def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');a=p.parse_args()
    if a.preflight:return preflight()
    receipt=read(HERE/'validation/prompt_pool_preflight.json')
    assert receipt['passed'] and receipt['manual_audit'] and receipt['code_sha']==sha(__file__)
    summaries=[]
    for name,pool,original,test,prov in lora_sources():
        summaries.append(store_scope(name,pool,original,test,4096,prov))
    pool,original,test,prov,quotas=cross_sources()
    summary=store_scope('cross_shared',pool,original,test,16384,prov,quotas)
    summary['pairs']=['T1','T2','T4'];summaries.append(summary)
    write(HERE/'source_pool_inventory.json',dict(date='2026-09-20',policy='larger source pool; overlaps allowed; identical cohorts forbidden',
          scopes=summaries,gpu_jobs_launched=False,feature_binding_complete=False))
    for row in summaries:print(row['scope'],row['eligible_unique'],row['status'])

if __name__=='__main__':main()
