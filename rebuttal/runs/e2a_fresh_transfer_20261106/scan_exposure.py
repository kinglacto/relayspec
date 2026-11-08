#!/usr/bin/env python3
"""E2a copy of experiments/fresh_cohort_20260925/scan_exposure.py (changes: repository root depth, the September
fresh cohorts are now scanned and therefore count as exposed, and LCB/UltraChat/CodeAlpaca row IDs are recognised).

Inventory every prompt already exposed anywhere in the local repository (CPU only, read-only).

Walks every *.json / *.jsonl file under the repository root (paper/ICLR folders, .git,
model weights and this package excluded) and collects, per file:
  * source IDs  : any string of the form math:<i>, gsm:<i>, sharegpt-derived:<i>
  * group keys  : the Phase-2 template key (extend_data_manifest.groupkey) of every
                  user-facing prompt text, both verbatim and with the fixed MATH/GSM/code
                  instruction suffix removed
  * exact keys  : SHA-256 of the NFKC/whitespace-normalized prompt (matched-domain key)
  * token keys  : SHA-256 of every prompt-token list (prompt_token_ids / input_ids /
                  prompt_token_ids_by_family.qwen)
Candidate pools that were never consumed (listed in POOL_FILES) are recorded separately and
reported, but are not treated as exposure (otherwise the whole UltraFeedback file would be
excluded merely because it was enumerated as a candidate list).
Output: exposure/exposure_index.json (sets) and exposure/exposure_inventory.json (per file).
"""
import hashlib, json, os, re, sys, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / 'exposure'
SKIP_DIRS = {'.git', 'ICLR', 'ICLR_v2', 'wheelhouse', 'model_staging', '__pycache__', 'sections', 'figures'}
SKIP_PREFIX = [str(HERE)]
# Enumerated candidate pools (never trained/evaluated as a whole). Reported, not excluded.
POOL_FILES = {
    'experiments/dflash_matched_domain_20260922/data/source_manifests/chat_candidates.json',
    'experiments/dflash_matched_domain_20260922/data/source_manifests/codealpaca_candidates.json',
}
TEXT_KEYS = {'problem', 'question', 'question_content', 'prompt', 'instruction', 'input_text',
             'prompt_content', 'query'}
SUFFIXES = ['\nSolve the problem and put your final answer within \\boxed{}.',
            '\nWrite a correct Python 3 solution. Return the solution in a Python code block.']
ID_RE = re.compile(r'^((math|gsm|sharegpt-derived|ultrachat-derived):\d+|lcb:[A-Za-z]+:[A-Za-z0-9_.-]+|codealpaca/(test|train)/\d+)$')
TOKEN_KEYS = {'prompt_token_ids', 'input_ids'}


def groupkey(text):  # verbatim copy of experiments/.../auf_vllm/extend_data_manifest.groupkey
    if not isinstance(text, str) or not text.strip(): return None
    text = ' '.join(unicodedata.normalize('NFKC', text).lower().split())
    text = re.sub(r'\d+(?:\.\d+)?', '#', text)
    text = re.sub(r'[^\w#]+', ' ', text)
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()


def exact(text):  # matched-domain normalized_prompt_sha256
    return hashlib.sha256(' '.join(unicodedata.normalize('NFKC', text).split()).encode()).hexdigest()


def toks(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


class Acc:
    def __init__(self): self.ids, self.groups, self.exact, self.tokens = set(), set(), set(), set()

    def text(self, t):
        if not isinstance(t, str) or not t.strip(): return
        variants = {t}
        for s in SUFFIXES:
            if t.endswith(s): variants.add(t[:-len(s)])
        for v in variants:
            g = groupkey(v)
            if g: self.groups.add(g)
            self.exact.add(exact(v))

    def walk(self, x):
        stack = [x]
        while stack:
            v = stack.pop()
            if isinstance(v, dict):
                role = v.get('role', v.get('from'))
                for k, item in v.items():
                    if isinstance(item, str):
                        if k in TEXT_KEYS: self.text(item)
                        elif k in ('content', 'value') and role in ('user', 'human'): self.text(item)
                        if ID_RE.match(item): self.ids.add(item)
                    elif isinstance(item, list):
                        if k in TOKEN_KEYS and item and all(isinstance(i, int) for i in item[:64]):
                            self.tokens.add(toks(item)); continue
                        if k == 'turns': [self.text(s) for s in item if isinstance(s, str)]
                        stack.append(item)
                    elif isinstance(item, dict):
                        if k == 'prompt_token_ids_by_family' and isinstance(item.get('qwen'), list):
                            self.tokens.add(toks(item['qwen']))
                        stack.append(item)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, (dict, list)): stack.append(item)
                    elif isinstance(item, str) and ID_RE.match(item): self.ids.add(item)


def files():
    for d, dirs, fs in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        if any(d.startswith(p) for p in SKIP_PREFIX): dirs[:] = []; continue
        for f in fs:
            if f.endswith(('.json', '.jsonl')): yield Path(d) / f


def main():
    total, pool, inventory, errors = Acc(), Acc(), [], []
    for n, path in enumerate(sorted(files())):
        rel = str(path.relative_to(ROOT)); acc = Acc()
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
        if acc.ids or acc.groups or acc.tokens:
            target = pool if rel in POOL_FILES else total
            for a in ('ids', 'groups', 'exact', 'tokens'): getattr(target, a).update(getattr(acc, a))
            inventory.append(dict(path=rel, pool=rel in POOL_FILES, ids=len(acc.ids), groups=len(acc.groups),
                                  tokens=len(acc.tokens), bytes=path.stat().st_size))
        if n % 1000 == 0: print(n, rel, len(total.ids), len(total.groups), flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / 'exposure_index.json').write_text(json.dumps(dict(
        ids=sorted(total.ids), groups=sorted(total.groups), exact=sorted(total.exact), tokens=sorted(total.tokens))) + '\n')
    (OUT / 'exposure_inventory.json').write_text(json.dumps(dict(
        root=str(ROOT), files_with_exposure=len(inventory), parse_errors=errors,
        totals=dict(ids=len(total.ids), groups=len(total.groups), exact=len(total.exact), tokens=len(total.tokens)),
        pool_files_not_counted=sorted(POOL_FILES), pool_ids=len(pool.ids), files=inventory), indent=1) + '\n')
    print('DONE', len(inventory), 'files;', len(total.ids), 'ids', len(total.groups), 'groups', len(errors), 'errors')


if __name__ == '__main__':
    main()
