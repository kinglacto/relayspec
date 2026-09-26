#!/usr/bin/env python3
"""Informational overlap of the Spec-Bench cohort with every prompt already used in this repository (CPU only).

Uses the exposure index built by experiments/fresh_cohort_20260925/scan_exposure.py (template group keys,
normalized exact prompts, prompt-token lists of all training / dev / eval / warmup cohorts found in the
repository on 2026-09-25) and the same key functions.  Spec-Bench is a fixed public benchmark, so nothing is
excluded; overlaps are reported per category so that results on exposed questions can be read separately.
Writes data/overlap_check.json.
"""
import collections, json, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FRESH = ROOT / 'experiments/fresh_cohort_20260925'
sys.dont_write_bytecode = True  # do not create __pycache__ inside the fresh_cohort package
sys.path.insert(0, str(FRESH))
from scan_exposure import groupkey, exact, toks  # noqa: E402

index = json.loads((FRESH / 'exposure/exposure_index.json').read_text())
groups, exacts, tokens = set(index['groups']), set(index['exact']), set(index['tokens'])
rows = json.loads((HERE / 'data/specbench_t1_cohort.json').read_text())
per = collections.defaultdict(lambda: collections.Counter())
hits = []
for r in rows:
    t = r['messages'][0]['content']
    g, e, k = groupkey(t) in groups, exact(t) in exacts, toks(r['prompt_token_ids']) in tokens
    c = per[r['category']]; c['rows'] += 1; c['template_group'] += g; c['exact_prompt'] += e; c['prompt_tokens'] += k
    c['any'] += g or e or k
    if g or e or k: hits.append(dict(id=r['id'], category=r['category'], group=g, exact=e, tokens=k))
# Attribute hits to repository files (fixed-string grep on the first 60 characters of each overlapping prompt).
text = {r['id']: r['messages'][0]['content'] for r in rows}
pats = sorted({text[h['id']].split('\n')[0][:60] for h in hits})
with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f: f.write('\n'.join(pats) + '\n')
files = subprocess.run(['grep', '-rlF', '--include=*.json', '--include=*.jsonl', '--exclude-dir=.git', '--exclude-dir=model_staging',
                        f'--exclude-dir={HERE.name}', '-f', f.name, '.'], cwd=ROOT, capture_output=True, text=True).stdout.split()
attribution = {}
for fn in sorted(files):
    body = (ROOT / fn).read_text(errors='ignore')
    ids = [h['id'] for h in hits if text[h['id']].split('\n')[0][:60] in body]
    attribution[fn[2:]] = dict(rows=len(ids), categories=dict(collections.Counter(next(h['category'] for h in hits if h['id'] == i) for i in ids)))
training_like = [fn for fn in attribution if any(w in fn.lower() for w in ('train', 'rollout', 'cohort', 'fit', 'pool', 'capture'))]
out = dict(exposure_index=str((FRESH / 'exposure/exposure_index.json').relative_to(ROOT)),
           exposure_index_totals={k: len(v) for k, v in index.items()},
           note='informational only; Spec-Bench is used in full. Overlap means the question text (or its template group) '
                'appears somewhere in this repository (training pools, eval cohorts or saved outputs).',
           per_category={k: dict(v) for k, v in sorted(per.items())}, total_any=len(hits),
           files_containing_overlaps=attribution, training_like_files=training_like,
           training_like_note='files whose path names suggest training/fit inputs; empty means every overlap is in benchmark or evaluation '
                              'files (upstream EAGLE benchmark data, Sept-14 paired-AR eval manifests, GSM8K test cohorts, serving eval requests)',
           hits=hits)
(HERE / 'data/overlap_check.json').write_text(json.dumps(out, indent=1) + '\n')
for k, v in sorted(per.items()): print(k, dict(v))
print('rows with any overlap:', len(hits), '; files:', len(attribution), '; training-like files:', training_like)
