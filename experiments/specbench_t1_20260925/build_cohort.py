#!/usr/bin/env python3
"""Freeze the Spec-Bench T1 cohort and its four 128-row evaluator shards (CPU only; launches nothing).

Source: data/specbench_question.jsonl = hemingkx/Spec-Bench data/spec_bench/question.jsonl
(480 questions: 80 MT-Bench (8 categories x 10, two turns), 80 each of translation, summarization,
qa, math_reasoning, rag; one turn).  Rendering follows the historical T1 builder
(experiments/dflash_phase2_20260913/t4/upstream/experiments/auf_vllm/build_workload_manifests.py,
reproduced in fresh_cohort_20260925/build_cohort.py:render): the FIRST turn verbatim as a single user
message, no suffix, Qwen3-8B chat template, add_generation_prompt=True, enable_thinking=False,
rendered to text and encoded with add_special_tokens=False.  The canonical evaluator's fallback
path (apply_chat_template(tokenize=True)) is checked to give the same IDs.

The canonical evaluator (experiments/paper_expansion_20260919/evaluate.py, used unchanged) asserts
exactly 128 rows per eval file.  480 = 4 x 120, so the cohort is split into four category-balanced
shards of 120 real questions (20 per category group) plus 8 *pad* rows each.  A pad is an exact copy
(same messages / prompt_token_ids) of a translation or qa question that lives in the NEXT shard,
with id '<id>#pad'.  Pads are excluded from every metric; they serve only as a cross-job greedy
determinism check (the pad output must equal the original's output in the same arm and pass).

The canonical --preflight picks sorted(rows, key=len(json.dumps(row)))[0,18,36,54,72,90,108,127]
from the eval file.  Shard 0 is the preflight file; the within-category shuffle seed is advanced from
SEED until those 8 rows of shard 0 are real (non-pad) rows covering all six category groups.

Outputs: data/specbench_t1_cohort.json (480 frozen records), data/shards/specbench_t1_shard{0..3}.json,
data/cohort_provenance.json, cohort_selection.json.
"""
import argparse, collections, hashlib, json, random, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL = 'experiments/specbench_t1_20260925'
SRC = HERE / 'data/specbench_question.jsonl'
SRC_SHA = '4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04'
SRC_URL = 'https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl'
MT_BENCH = {'writing', 'roleplay', 'reasoning', 'math', 'coding', 'extraction', 'stem', 'humanities'}
GROUPS = ['mt_bench', 'translation', 'summarization', 'qa', 'math_reasoning', 'rag']
SEED = 20260925
SHARDS, PER_GROUP, PADS = 4, 20, 8
PAD_SOURCE = {'translation': 4, 'qa': 4}          # per shard, taken from the next shard
PF_INDEX = [0, 18, 36, 54, 72, 90, 108, 127]       # canonical evaluate.py --preflight selection
CAP = 2048
MAX_CONTEXT_T1 = 8192        # experiments/dflash_phase2_20260913/configs/T1.json:max_context
HIST_PROMPT_RULE = 3056      # historical workload rule (prompt <= 3056 tokens)
HIST = ROOT / 'experiments/dflash_phase2_20260913/data/workloads/qwen'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''): h.update(chunk)
    return h.hexdigest()


def group(category):
    return 'mt_bench' if category in MT_BENCH else category


def pf_rows(rows):  # identical to evaluate.py: sorted by len(json.dumps(r)) then fixed indices
    ordered = sorted(rows, key=lambda r: len(json.dumps(r)))
    return [ordered[i] for i in PF_INDEX]


def stats(v):
    v = sorted(v)
    q = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    return dict(n=len(v), min=v[0], mean=round(statistics.mean(v), 1), median=q(.5), p90=q(.9), p99=q(.99), max=v[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizer', default=str(ROOT / 'model_staging/dflash_qwen3_8b/target'))
    ap.add_argument('--max-attempts', type=int, default=10000)
    a = ap.parse_args()
    assert sha(SRC) == SRC_SHA, 'Spec-Bench question.jsonl hash mismatch'
    import transformers, tokenizers
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)

    def render(text):  # fresh_cohort_20260925/build_cohort.py:render(qwen=True)
        s = tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        return tok.encode(s, add_special_tokens=False)

    def render_eval_fallback(messages):  # evaluate.py ids() fallback when prompt_token_ids is absent
        out = tok.apply_chat_template(messages, tokenize=True, return_dict=False,
                                      add_generation_prompt=True, enable_thinking=False)
        return list(out['input_ids'] if isinstance(out, dict) else out)

    # Template/tokenizer self-check on the historical T1 cohorts (must be byte-identical).
    hist_checked = 0
    for name in ['chat_confirmation', 'math_confirmation', 'gsm_confirmation', 'code_confirmation', 'warmup']:
        for r in json.loads((HIST / f'{name}.json').read_text()):
            assert len(r['messages']) == 1 and r['messages'][0]['role'] == 'user'
            assert render(r['messages'][0]['content']) == r['prompt_token_ids'], (name, r['id'])
            hist_checked += 1

    src = [json.loads(line) for line in SRC.read_text().splitlines() if line.strip()]
    assert len(src) == 480 and len({q['question_id'] for q in src}) == 480
    records, turns_dropped = [], collections.Counter()
    for q in src:
        text = q['turns'][0]
        assert isinstance(text, str) and text.strip()
        if len(q['turns']) > 1: turns_dropped[group(q['category'])] += 1
        messages = [{'role': 'user', 'content': text}]
        ids = render(text)
        assert render_eval_fallback(messages) == ids, q['question_id']
        records.append({'id': f"specbench:{q['question_id']}", 'messages': messages, 'prompt_token_ids': ids,
                        'source_row_id': f"spec_bench/question.jsonl:question_id={q['question_id']}",
                        'question_id': q['question_id'], 'category': group(q['category']),
                        'specbench_category': q['category'], 'num_turns_in_source': len(q['turns'])})
    by_group = collections.defaultdict(list)
    for r in records: by_group[r['category']].append(r)
    assert sorted(by_group) == sorted(GROUPS) and all(len(v) == 80 for v in by_group.values())
    texts = collections.Counter(r['messages'][0]['content'] for r in records)
    duplicates = [t[:80] for t, n in texts.items() if n > 1]
    lengths = [len(r['prompt_token_ids']) for r in records]
    over_context = [r['id'] for r in records if len(r['prompt_token_ids']) + CAP > MAX_CONTEXT_T1]
    assert not over_context, f'prompt + {CAP} exceeds T1 max_context {MAX_CONTEXT_T1}: {over_context}'

    # Shard assignment: per group, seeded shuffle (question_id order first), 20 per shard.
    for attempt in range(a.max_attempts):
        seed = SEED + attempt
        shards = [[] for _ in range(SHARDS)]
        for g in GROUPS:
            items = sorted(by_group[g], key=lambda r: r['question_id'])
            random.Random(f'{seed}:{g}').shuffle(items)
            for s in range(SHARDS): shards[s].extend(items[s * PER_GROUP:(s + 1) * PER_GROUP])
        shards = [sorted(s, key=lambda r: r['question_id']) for s in shards]
        full = []
        for s in range(SHARDS):
            nxt = shards[(s + 1) % SHARDS]
            pads = []
            for g, n in PAD_SOURCE.items():
                for r in [x for x in nxt if x['category'] == g][:n]:
                    pads.append(dict(r, id=r['id'] + '#pad', pad_of=r['id'], category='pad', pad_source_category=g))
            assert len(pads) == PADS
            full.append(shards[s] + pads)
        # Simulate the canonical preflight on shard 0 after a JSON round-trip (what the evaluator reads).
        picks = pf_rows(json.loads(json.dumps(full[0], ensure_ascii=False)))
        if all('pad_of' not in r for r in picks) and {r['category'] for r in picks} == set(GROUPS):
            break
    else:
        raise SystemExit('no shard seed gives full category coverage in the shard-0 preflight')
    for s in full: assert len(s) == 128 and len({r['id'] for r in s}) == 128
    real_ids = [r['id'] for s in full for r in s if 'pad_of' not in r]
    assert sorted(real_ids) == sorted(r['id'] for r in records)

    out = HERE / 'data'; (out / 'shards').mkdir(parents=True, exist_ok=True)
    dump = lambda p, v: p.write_text(json.dumps(v, indent=1, ensure_ascii=False) + '\n')
    dump(out / 'specbench_t1_cohort.json', records)
    shard_paths = []
    for s, rows in enumerate(full):
        p = out / 'shards' / f'specbench_t1_shard{s}.json'; dump(p, rows); shard_paths.append(f'{REL}/data/shards/{p.name}')
    # Re-read and re-simulate on the frozen bytes.
    frozen0 = json.loads((out / 'shards/specbench_t1_shard0.json').read_text())
    picks = pf_rows(frozen0)
    assert all('pad_of' not in r for r in picks) and {r['category'] for r in picks} == set(GROUPS)
    selection = {'pair': 'T1', 'task_placeholder': 'chat', 'shards': shard_paths, 'preflight_shard': 0,
                 'cohort': f'{REL}/data/specbench_t1_cohort.json'}
    (HERE / 'cohort_selection.json').write_text(json.dumps(selection, indent=1) + '\n')
    prov = dict(
        source=dict(url=SRC_URL, repository='hemingkx/Spec-Bench', path='data/spec_bench/question.jsonl',
                    local_copy=f'{REL}/data/specbench_question.jsonl', sha256=SRC_SHA, records=len(src),
                    note='fetched from the main branch (no commit pinned by the URL); the sha256 pins the exact bytes'),
        rendering=dict(builder='experiments/dflash_phase2_20260913/t4/upstream/experiments/auf_vllm/build_workload_manifests.py '
                               '(as reproduced by experiments/fresh_cohort_20260925/build_cohort.py:render, qwen=True)',
                       turns='first turn only; single user message; no system prompt; no suffix',
                       template='Qwen3-8B chat template, add_generation_prompt=True, enable_thinking=False, '
                                'rendered to text then encode(add_special_tokens=False)',
                       tokenizer=a.tokenizer, tokenizer_json_sha256=sha(Path(a.tokenizer) / 'tokenizer.json'),
                       tokenizer_config_sha256=sha(Path(a.tokenizer) / 'tokenizer_config.json'),
                       transformers=transformers.__version__, tokenizers=tokenizers.__version__,
                       historical_rows_rerendered_identically=hist_checked,
                       evaluator_fallback_path_identical=len(records)),
        multi_turn_first_turn_only={'mt_bench_questions': turns_dropped.get('mt_bench', 0),
                                    'second_turns_dropped': sum(turns_dropped.values())},
        categories={g: dict(count=80, specbench_categories=sorted({r['specbench_category'] for r in by_group[g]}),
                            prompt_tokens=stats([len(r['prompt_token_ids']) for r in by_group[g]])) for g in GROUPS},
        prompt_tokens_all=stats(lengths),
        context_check=dict(cap=CAP, t1_max_context=MAX_CONTEXT_T1, model_max_position_embeddings=40960,
                           max_prompt_plus_cap=max(lengths) + CAP, violations=len(over_context),
                           prompts_over_historical_3056_rule=sum(l > HIST_PROMPT_RULE for l in lengths),
                           prompts_over_1024=sum(l > 1024 for l in lengths)),
        duplicate_first_turns=duplicates,
        sharding=dict(seed=SEED, attempt=attempt, shuffle_seed_used=seed, shards=SHARDS, real_per_shard=PER_GROUP * len(GROUPS),
                      per_group_per_shard=PER_GROUP, pads_per_shard=PADS, pad_source=PAD_SOURCE,
                      pad_rule='exact copies of the first 4 translation and 4 qa rows (question_id order) of the next shard; id suffix #pad; excluded from metrics',
                      files={p: dict(sha256=sha(ROOT / p), rows=128,
                                     real_by_category=dict(collections.Counter(r['category'] for r in json.loads((ROOT / p).read_text()) if 'pad_of' not in r)))
                             for p in shard_paths}),
        preflight=dict(file=shard_paths[0], rule='evaluate.py --preflight: sorted by len(json.dumps(row)), indices ' + str(PF_INDEX) +
                       ', caps 1/16/64/64/64/64/64/2048',
                       rows=[dict(index=i, id=r['id'], category=r['category'], prompt_tokens=len(r['prompt_token_ids']),
                                  cap=[1, 16, 64, 64, 64, 64, 64, 2048][k]) for k, (i, r) in enumerate(zip(PF_INDEX, picks))]),
        cohort_file=dict(path=f'{REL}/data/specbench_t1_cohort.json', sha256=sha(out / 'specbench_t1_cohort.json')))
    dump(out / 'cohort_provenance.json', prov)
    print('records', len(records), 'hist re-rendered', hist_checked, 'shard seed', seed, 'prompt tokens', stats(lengths))
    for r in prov['preflight']['rows']: print(' preflight', r)


if __name__ == '__main__':
    main()
