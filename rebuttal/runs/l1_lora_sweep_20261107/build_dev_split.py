#!/usr/bin/env python3
"""Pre-registered 64-prompt DEV split per LoRA target (CPU only, local; writes data/dev/ only).

No frozen dev split exists for the three Qwen3-4B LoRA targets (searched: setup/*dev*, gate_ids are two
Table-2 prompts). The split therefore continues each target's ORIGINAL evaluation builder:
  math       experiments/dflash_lora_rank_20260907/prepare_confirmation.py   GSM8K test@740312ad (pilot parquet),
             Random(20260907) shuffle, every pilot train/eval question hash excluded, unique stripped-question
             SHA-256, author prompt (Table-2 file sha e0ef0088 = that study's confirmation_eval.json).
  kicad      experiments/dflash_kicad_mapping_20260908/prepare_data.py publisher 2% validation split (seed 42),
             direct/no-tool, prompt not in train, Random(20260908) shuffle -> setup/quality.json; eval = first 128.
  nanocoder  experiments/dflash_nanocoder_20260909/prepare_data.py CodeAlpaca_20K test@798c567f, prompt dedup,
             <=3,072 prompt tokens, Random(20260909) shuffle, prompt not in train; eval = first 128.
Each builder is re-run here and must reproduce the 128 Table-2 prompts (experiments/dflash_auf32_20260912/setup/
<d>_eval.json) exactly, in order. Candidates are the items that follow the 128th Table-2 item in the same order.

Exclusion (fixed before any candidate was looked at): a candidate is skipped if its source ID, template group,
normalized prompt (raw question/prompt and rendered user turn) or rendered prompt-token list appears in ANY
*.json/*.jsonl file of the repository (rebuttal E2a cohorts included), using the E2a scanner's key functions
(rebuttal/runs/e2a_fresh_transfer_20261106/scan_exposure.py, imported unchanged). The only files not counted as
exposure are enumerated candidate lists that were never trained or evaluated as a whole (POOL_FILES).
Selection: the first 64 surviving candidates are the DEV split; the next 64 are a sealed RESERVE that is never
evaluated. The unchanged evaluator requires 128 rows and shards rows[worker::workers]; the file interleaves
dev/reserve so that `--workers 2 --worker 0` evaluates exactly the 64 dev prompts (rows[0::2]).
Outputs: data/dev/<d>_dev.json, data/dev/dev_provenance.json, data/dev/exposure_attribution.json.
"""
import ast
import hashlib
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import ROOT, DOMAINS, sha, write  # noqa: E402

E = ROOT / 'experiments'
OUT = HERE / 'data/dev'
SCANNER = ROOT / 'rebuttal/runs/e2a_fresh_transfer_20261106/scan_exposure.py'
SCANNER_SHA = '0fac17962019556f83aa5442402e55566c2f5aacd13811b65b06eaa9d1506e61'
SKIP_DIRS = {'.git', 'ICLR', 'ICLR_v2', 'wheelhouse', 'model_staging', '__pycache__', 'sections', 'figures'}
POOL_FILES = {  # enumerated candidate lists / raw source data, never trained or evaluated as a whole
    'experiments/dflash_matched_domain_20260922/data/source_manifests/chat_candidates.json',
    'experiments/dflash_matched_domain_20260922/data/source_manifests/codealpaca_candidates.json',
    # KiCad: the builder's own list of all 305 eligible validation prompts and its verbatim copy, and the raw
    # publisher dataset file both splits are drawn from (GSM8K/CodeAlpaca sources are parquet files, which the
    # scanner never reads, so the three targets are treated alike). Genuine exposure (training pools, subsets,
    # probes, other train sets) still excludes a KiCad candidate.
    'experiments/dflash_kicad_mapping_20260908/setup/quality.json',
    'experiments/dflash_kicad_mechanism_20260908/setup/quality.json',
    'experiments/dflash_kicad_mechanism_20260908/data/train.jsonl',
}
EVAL = {d: E / f'dflash_auf32_20260912/setup/{d}_eval.json' for d in DOMAINS}
TOK = {'math': ROOT / 'model_staging/dflash_qwen3_4b/target', 'kicad': ROOT / 'model_staging/dflash_qwen3_4b/target',
       'nanocoder': E / 'dflash_nanocoder_20260909/adapter'}
DEV, RESERVE = 64, 64


def scanner():
    assert sha(SCANNER) == SCANNER_SHA, 'E2a scanner changed'
    spec = importlib.util.spec_from_file_location('e2a_scan_exposure', SCANNER)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def render(tok, messages):
    return tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)


def math_candidates():
    """experiments/dflash_lora_rank_20260907/prepare_confirmation.py (the Table-2 GSM8K prompts, sha e0ef0088 =
    rank study setup/confirmation_eval.json): GSM8K test, Random(20260907) shuffle, exclude every pilot
    train/eval question hash, unique stripped-question SHA-256, author prompt; first 128 = Table 2."""
    import pyarrow.parquet as pq
    p = E / 'dflash_lora_pilot_20260906/setup'
    tree = ast.parse((p / 'math_upstream/eval_gsm8k.py').read_text())
    prompt = next(ast.literal_eval(x.value) for x in tree.body if isinstance(x, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'PROMPT' for t in x.targets))
    excluded = {x['group_id'] for split in ['train', 'eval'] for x in json.loads((p / f'math_{split}.json').read_text())}
    rows = pq.read_table(p / 'gsm8k/test.parquet').to_pylist()
    order = list(range(len(rows))); random.Random(20260907).shuffle(order)   # same permutation as shuffling rows
    chosen, seen = [], set(excluded)
    for i in order:
        x = rows[i]; gid = hashlib.sha256(x['question'].strip().encode()).hexdigest()
        if gid in seen:
            continue
        seen.add(gid)
        chosen.append(dict(group_id=gid, question=x['question'], reference=x['answer'],
                           messages=[dict(role='user', content=prompt.format(q=x['question']))],
                           _row=i, _ids=[f'gsm:{i}'], _texts=[x['question'], prompt.format(q=x['question'])]))
    return chosen, ['group_id', 'question', 'reference', 'messages']


def kicad_candidates():
    q = json.loads((E / 'dflash_kicad_mapping_20260908/setup/quality.json').read_text())
    rows = [dict(r, _row=r['row'], _ids=[], _texts=[m['content'] for m in r['messages'] if m['role'] == 'user']) for r in q]
    return rows, ['group_id', 'messages', 'reference', 'source_url', 'source_seen_in_train', 'row', 'reference_full_tokens']


def nanocoder_candidates(tok):
    import pyarrow.parquet as pq
    system = 'You are NanoCoder, an expert Senior Full-Stack Engineer and debugging agent.'
    splits = {}
    for split in ['train', 'test']:
        data = pq.read_table(E / f'dflash_nanocoder_20260909/dataset/data/{split}-00000-of-00001.parquet').to_pylist()
        out, seen = [], set()
        for i, x in enumerate(data):
            if not isinstance(x['prompt'], str) or not x['prompt'].strip():
                continue
            dg = hashlib.sha256(x['prompt'].strip().encode()).hexdigest()
            if dg in seen:
                continue
            seen.add(dg); messages = [dict(role='system', content=system), dict(role='user', content=x['prompt'])]
            ids = render(tok, messages)
            if len(ids) > 3072:
                continue
            out.append(dict(group_id=f'nanocoder/{split}/{i}', messages=messages, reference=x['completion'], source_index=i,
                            source_split=split, prompt_sha256=dg, prompt_tokens=len(ids), _row=i,
                            _ids=[f'codealpaca/{split}/{i}', f'nanocoder/{split}/{i}'], _texts=[x['prompt']]))
        random.Random(20260909).shuffle(out); splits[split] = out
    train = {x['prompt_sha256'] for x in splits['train']}
    return [x for x in splits['test'] if x['prompt_sha256'] not in train], [
        'group_id', 'messages', 'reference', 'source_index', 'source_split', 'prompt_sha256', 'prompt_tokens']


def files():
    skip = str(HERE)
    for d, dirs, fs in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        if d.startswith(skip):
            dirs[:] = []; continue
        for f in fs:
            if f.endswith(('.json', '.jsonl')):
                yield Path(d) / f


def main():
    from transformers import AutoTokenizer
    sc = scanner()
    toks = {d: AutoTokenizer.from_pretrained(TOK[d], local_files_only=True) for d in DOMAINS}
    built = {'math': math_candidates(), 'kicad': kicad_candidates(), 'nanocoder': nanocoder_candidates(toks['nanocoder'])}
    cand, keys = {}, {}
    for d in DOMAINS:
        rows, fields = built[d]
        ev = json.loads(EVAL[d].read_text())
        assert [r['group_id'] for r in rows[:128]] == [r['group_id'] for r in ev], f'{d}: builder does not reproduce Table-2'
        assert all(rows[i]['messages'] == ev[i]['messages'] for i in range(128)), f'{d}: Table-2 messages differ'
        cand[d] = rows[128:]
        for pos, r in enumerate(cand[d]):
            ids = render(toks[d], r['messages']); r['_prompt_ids'] = ids
            k = dict(ids=set(r['_ids']), groups=set(), exact=set(), tokens={sc.toks(ids)})
            for t in r['_texts']:
                k['groups'].add(sc.groupkey(t)); k['exact'].add(sc.exact(t))
            keys[(d, pos)] = k
        print(d, 'builder reproduces the 128 Table-2 prompts;', len(cand[d]), 'candidates follow', flush=True)
    index = {a: {} for a in ('ids', 'groups', 'exact', 'tokens')}
    for key, k in keys.items():
        for a in index:
            for v in k[a]:
                index[a].setdefault(v, set()).add(key)
    exposed, pooled, errors = {}, {}, []
    for n, path in enumerate(sorted(files())):
        rel = str(path.relative_to(ROOT)); acc = sc.Acc()
        try:
            if path.suffix == '.jsonl':
                with path.open() as fh:
                    for line in fh:
                        if line.strip():
                            try: acc.walk(json.loads(line))
                            except ValueError: pass
            else:
                acc.walk(json.loads(path.read_text()))
        except (ValueError, UnicodeError, OSError) as e:
            errors.append(dict(path=rel, error=str(e)[:200])); continue
        hit = set()
        for a in index:
            for v in getattr(acc, a) & index[a].keys():
                hit |= index[a][v]
        target = pooled if rel in POOL_FILES else exposed
        for key in hit:
            target.setdefault(key, []).append(rel)
        if n % 2000 == 0:
            print('scanned', n, rel, len(exposed), flush=True)
    provenance = dict(rule=__doc__, scanner=str(SCANNER.relative_to(ROOT)), scanner_sha256=SCANNER_SHA,
                      pool_files_not_counted=sorted(POOL_FILES), parse_errors=errors, domains={})
    attribution = {}
    for d in DOMAINS:
        rows, fields = built[d]
        dev, reserve, skipped = [], [], []
        for pos, r in enumerate(cand[d]):
            if (d, pos) in exposed:
                skipped.append(dict(group_id=r['group_id'], files=sorted(exposed[(d, pos)])[:5], n_files=len(exposed[(d, pos)])))
                continue
            (dev if len(dev) < DEV else reserve).append(r)
            if len(reserve) == RESERVE:
                break
        histogram = {}
        for sk in skipped:
            for f in exposed[(d, cand[d].index(next(r for r in cand[d] if r['group_id'] == sk['group_id'])))]:
                histogram[f] = histogram.get(f, 0) + 1
        attribution[d + '_files'] = dict(sorted(histogram.items(), key=lambda x: -x[1]))
        assert len(dev) == DEV and len(reserve) == RESERVE, f'{d}: only {len(dev)}+{len(reserve)} unexposed candidates'
        interleaved = [x for pair in zip(dev, reserve) for x in pair]
        assert [r['group_id'] for r in interleaved[0::2]] == [r['group_id'] for r in dev]
        clean = [{f: r[f] for f in fields} for r in interleaved]
        dest = OUT / f'{d}_dev.json'; write(dest, clean)
        last = cand[d].index(reserve[-1])
        provenance['domains'][d] = dict(
            file=str(dest.relative_to(HERE)), sha256=sha(dest), rows=len(clean), dev_rows='rows[0::2] (evaluate.py --workers 2 --worker 0)',
            reserve_rows='rows[1::2]; sealed, never evaluated', candidates_after_table2=len(cand[d]),
            inspected=last + 1, skipped_exposed=len(skipped), skipped_ids=[s['group_id'] for s in skipped],
            pool_file_mentions=sum(1 for (dd, p) in pooled if dd == d and p <= last),
            dev_ids=[r['group_id'] for r in dev], reserve_ids=[r['group_id'] for r in reserve],
            dev_source_rows=[r['_row'] for r in dev],
            dev_prompt_token_ids={r['group_id']: r['_prompt_ids'] for r in dev},
            dev_prompt_tokens=dict(mean=sum(len(r['_prompt_ids']) for r in dev) / DEV, max=max(len(r['_prompt_ids']) for r in dev)),
            table2_prompt_tokens=dict(mean=sum(len(render(toks[d], r['messages'])) for r in json.loads(EVAL[d].read_text())) / 128),
            overlap_with_table2=0, tokenizer=str(TOK[d].relative_to(ROOT)))
        attribution[d] = skipped
        print(d, 'dev', DEV, 'reserve', RESERVE, 'skipped exposed', len(skipped), 'inspected', last + 1, flush=True)
    write(OUT / 'dev_provenance.json', provenance)
    write(OUT / 'exposure_attribution.json', attribution)
    print('DEV_SPLIT_OK')


if __name__ == '__main__':
    main()
