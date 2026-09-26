#!/usr/bin/env python3
"""Write the frozen matched-domain cohorts in the canonical Table-1 row schema (CPU only).

The canonical evaluator (experiments/paper_expansion_20260919/evaluate.py) reads a list of 128 rows
{id, messages, prompt_token_ids, source_row_id} and consumes the stored prompt_token_ids verbatim.
The matched-domain cohorts store one token list per tokenizer family
(experiments/dflash_matched_domain_20260922/data/frozen/<domain>_confirmation.json,
prompt_token_ids_by_family; Qwen: enable_thinking=False, Llama: fixed template date '22 Sep 2026').
This script only re-serialises them, in the frozen order, with the frozen ids:

  data/codealpaca_qwen.json    T1, T2  CodeAlpaca publisher-test cohort
  data/codealpaca_llama.json   T4      same prompts, Llama rendering of the in-domain study
  data/chat_llama_matched.json T4      UltraFeedback Chat cohort, Llama rendering of the in-domain study

T1/T2 Chat needs no file: the Qwen token lists of the matched Chat cohort are identical, in order, to the
Table-1 cohort experiments/dflash_phase2_20260913/data/workloads/qwen/chat_confirmation.json (checked
below), so those arms use the canonical --task chat file unchanged.

Checks: 128 unique rows; token sha256 equals the frozen per-family sha; the ids used at runtime by the
greedy P1 CodeAlpaca runs (p1_code_pairing_20260925/refs/<pair>_codealpaca.json input_ids) equal these
lists; the Llama chat rendering differs from the Table-1 Llama chat cohort only in the template date.
Writes data/cohort_provenance.json.
"""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = ROOT / 'experiments/dflash_matched_domain_20260922/data/frozen'
T1W = ROOT / 'experiments/dflash_phase2_20260913/data/workloads'
P1REF = ROOT / 'experiments/p1_code_pairing_20260925/refs'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen(domain):
    j = json.loads((FROZEN / f'{domain}_confirmation.json').read_text())
    assert j['schema'] == 'relayspec_matched_frozen_v1' and j['domain'] == domain and j['split'] == 'confirmation'
    rows = j['rows']
    assert len(rows) == 128 and len({r['id'] for r in rows}) == 128
    return rows


def convert(rows, family):
    out = []
    for r in rows:
        ids = r['prompt_token_ids_by_family'][family]
        # frozen token hash = sha256 of the compact JSON list (bind_and_validate.token_hash)
        assert hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest() == r['prompt_token_sha256_by_family'][family]
        assert len(ids) == r['prompt_tokens_by_family'][family]
        out.append(dict(id=r['id'], messages=r['messages'], prompt_token_ids=ids, source_row_id=r['source_row_id']))
    return out


def main():
    prov = dict(source_dir=str(FROZEN.relative_to(ROOT)), files={}, checks={})
    ca, chat = frozen('codealpaca'), frozen('chat')
    outputs = {'data/codealpaca_qwen.json': (ca, 'qwen', 'codealpaca'),
               'data/codealpaca_llama.json': (ca, 'llama', 'codealpaca'),
               'data/chat_llama_matched.json': (chat, 'llama', 'chat')}
    for rel, (rows, fam, dom) in outputs.items():
        conv = convert(rows, fam)
        p = HERE / rel
        p.write_text(json.dumps(conv) + '\n')
        prov['files'][rel] = dict(sha256=sha(p), family=fam, domain=dom, rows=len(conv),
                                  source=f'{dom}_confirmation.json', source_sha256=sha(FROZEN / f'{dom}_confirmation.json'),
                                  prompt_tokens_mean=sum(len(r['prompt_token_ids']) for r in conv) / len(conv),
                                  prompt_tokens_max=max(len(r['prompt_token_ids']) for r in conv))
    # 1. Qwen chat == Table-1 chat cohort (so T1/T2 Chat uses the canonical file and its T=1 native passes)
    t1chat = json.loads((T1W / 'qwen/chat_confirmation.json').read_text())
    same = [a['prompt_token_ids_by_family']['qwen'] == b['prompt_token_ids'] and a['source_row_id'] == b['source_row_id']
            for a, b in zip(chat, t1chat)]
    assert len(t1chat) == 128 and all(same)
    prov['checks']['qwen_chat_equals_table1_chat'] = dict(equal_rows=sum(same), table1_file='experiments/dflash_phase2_20260913/data/workloads/qwen/chat_confirmation.json',
                                                          table1_sha256=sha(T1W / 'qwen/chat_confirmation.json'))
    # 2. Llama chat: same messages/source rows as the Table-1 Llama chat cohort; token lists differ (template date)
    t4chat = json.loads((T1W / 'llama/chat_confirmation.json').read_text())
    msg_same = sum(a['messages'] == b['messages'] and a['source_row_id'] == b['source_row_id'] for a, b in zip(chat, t4chat))
    tok_same = sum(a['prompt_token_ids_by_family']['llama'] == b['prompt_token_ids'] for a, b in zip(chat, t4chat))
    ndiff = [sum(x != y for x, y in zip(a['prompt_token_ids_by_family']['llama'], b['prompt_token_ids'])) +
             abs(len(a['prompt_token_ids_by_family']['llama']) - len(b['prompt_token_ids'])) for a, b in zip(chat, t4chat)]
    assert msg_same == 128
    prov['checks']['llama_chat_vs_table1_llama_chat'] = dict(
        same_messages=msg_same, same_token_lists=tok_same, differing_token_positions_per_prompt=sorted(set(ndiff)),
        note="Same prompts. The matched study renders the Llama template with date '22 Sep 2026'; the Table-1 Llama cohort "
             "used an earlier date. Table-1 T4 Chat native passes are therefore NOT reusable for this cohort.")
    # 3. runtime ids of the greedy P1 CodeAlpaca runs (same frozen cohort, matched evaluator with runtime re-render check)
    for pair, rel in [('T1', 'data/codealpaca_qwen.json'), ('T2', 'data/codealpaca_qwen.json'), ('T4', 'data/codealpaca_llama.json')]:
        ref = {r['id']: r['input_ids'] for r in json.loads((P1REF / f'{pair}_codealpaca.json').read_text())['rows']}
        mine = {r['id']: r['prompt_token_ids'] for r in json.loads((HERE / rel).read_text())}
        eq = sum(ref.get(k) == v for k, v in mine.items())
        assert eq == 128, (pair, eq)
        prov['checks'][f'{pair}_codealpaca_equals_p1_runtime_ids'] = eq
    (HERE / 'data/cohort_provenance.json').write_text(json.dumps(prov, indent=1) + '\n')
    for k, v in prov['files'].items():
        print(k, v['sha256'][:16], v['rows'], 'mean tokens %.1f' % v['prompt_tokens_mean'])
    print(json.dumps(prov['checks'], indent=1))


if __name__ == '__main__':
    main()
