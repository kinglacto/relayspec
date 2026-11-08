#!/usr/bin/env python3
"""E2a: write the fresh Chat and CodeAlpaca cohorts in the matched-domain harness format (CPU only).

The paper's same-dataset cells (Chat fit -> Chat, CodeAlpaca fit -> CodeAlpaca) were produced by the
matched-domain harnesses (experiments/dflash_matched_domain_20260922/evaluate_matched.py for T1,
experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py and the seed-extension copy for T4).
Those harnesses read <BASE or HERE>/data/frozen/{domain}_{confirmation,warmup}.json in the frozen schema and
re-render every stored prompt at run time (Qwen: thinking disabled; Llama: date_string "22 Sep 2026").

This script writes matched/data/frozen/{chat,codealpaca}_confirmation.json from the already-selected fresh
cohorts (same prompts, same order as data/qwen/*_fresh.json) and copies the original warmup files
byte-identically. Self-checks: every original matched confirmation row re-renders identically under both
families with the harness's own call, and the fresh rows are rendered with exactly that call.
"""
import hashlib, json, shutil, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ORIG = ROOT / 'experiments/dflash_matched_domain_20260922/data/frozen'
OUT = HERE / 'matched/data/frozen'
LLAMA_DATE = '22 Sep 2026'  # experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    from transformers import AutoTokenizer
    q = AutoTokenizer.from_pretrained(str(ROOT / 'model_staging/dflash_qwen3_8b/target'), local_files_only=True)
    l = AutoTokenizer.from_pretrained(str(HERE / 'sources/llama_tokenizer'), local_files_only=True)

    def render(messages, fam):  # identical keyword sets to the harnesses' prompt_ids()
        if fam == 'qwen':
            return q.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)
        return l.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, date_string=LLAMA_DATE)

    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for domain in ('chat', 'codealpaca'):
        orig = json.loads((ORIG / f'{domain}_confirmation.json').read_text())
        for r in orig['rows']:
            for fam in ('qwen', 'llama'):
                assert render(r['messages'], fam) == r['prompt_token_ids_by_family'][fam], (domain, fam, r['source_row_id'])
        fresh = json.loads((HERE / f'data/qwen/{domain}_fresh.json').read_text())
        assert len(fresh) == 128
        rows = []
        for r in fresh:
            ids = {fam: render(r['messages'], fam) for fam in ('qwen', 'llama')}
            assert ids['qwen'] == r['prompt_token_ids'], r['source_row_id']
            assert max(len(v) for v in ids.values()) <= 3056
            text = r['messages'][0]['content']
            rows.append(dict(id=r['id'], source_row_id=r['source_row_id'], source_split='confirmation', messages=r['messages'],
                             normalized_prompt_sha256=hashlib.sha256(' '.join(unicodedata.normalize('NFKC', text).split()).encode()).hexdigest(),
                             source_reference=None, prompt_token_ids_by_family=ids,
                             prompt_token_sha256_by_family={f: hashlib.sha256(json.dumps(v, separators=(',', ':')).encode()).hexdigest() for f, v in ids.items()},
                             prompt_tokens_by_family={f: len(v) for f, v in ids.items()}))
        record = dict(schema=orig['schema'], domain=domain, split='confirmation', rows=rows)
        (OUT / f'{domain}_confirmation.json').write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n')
        shutil.copyfile(ORIG / f'{domain}_warmup.json', OUT / f'{domain}_warmup.json')
        assert sha(OUT / f'{domain}_warmup.json') == sha(ORIG / f'{domain}_warmup.json')
        report[domain] = dict(confirmation_sha256=sha(OUT / f'{domain}_confirmation.json'),
                              warmup_sha256=sha(OUT / f'{domain}_warmup.json'),
                              original_confirmation_sha256=sha(ORIG / f'{domain}_confirmation.json'),
                              source_cohort=f'data/qwen/{domain}_fresh.json')
        print(domain, 'ok', report[domain]['confirmation_sha256'][:12])
    (HERE / 'matched/provenance.json').write_text(json.dumps(dict(llama_date_string=LLAMA_DATE, files=report), indent=1) + '\n')


if __name__ == '__main__':
    main()
