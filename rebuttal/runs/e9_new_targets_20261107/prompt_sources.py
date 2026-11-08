"""E9 prompt extraction (filter A8 of select_targets.py and the input of build_prompts.py). CPU, local.

Pre-registered, dataset-independent rules (README section 2.3):
  files      every data file (.json/.jsonl/.parquet/.csv) of the declared dataset at its pinned commit, restricted to the
             subset folder when the adapter card names the subset it was trained on (select_targets.CARD_SUBSET); a
             dataset that has only a loading script (*.py) and no data files fails A7. A file is HELD-OUT if a path component or
             file stem is (or starts/ends with, split by -/_ ) one of test/eval/evaluation/valid/validation/val/
             holdout/heldout/dev, or if the dataset card's `configs` front matter lists it under a config or split
             with such a name (the publisher's own split declaration); every other data file is TRAINING (the fit pool).
  messages   the leading system/user turns up to (excluding) the first assistant turn of `messages` (OpenAI) or
             `conversations` (ShareGPT from/value); else [system?, user=prompt] for rows with `prompt` (+`system`);
             else user = instruction (+ "\n\n" + input) for `instruction`; else user = `question`. No other text is
             added or removed. A row without such a field gives no prompt.
  key        the paper's prepare_prompt_pools.question_key (SHA-256 of the whitespace-normalized user text, or of
             `question` if present) -> de-duplication and train/held-out decontamination.
  eligible   rendered prompt (base Qwen3-4B tokenizer, the paper's apply_chat_template(..., add_generation_prompt=True,
             enable_thinking=False)) has <= 3,072 tokens (NanoCoder rule; also satisfies collect_missing.py's
             len(prompt) + 4,096 <= 8,192 assertion).
  enough     >= 4,097 unique eligible training prompts (store_scope needs a pool larger than 4,096) and 128 unique
             eligible held-out prompts not in the pool; if the held-out files give fewer than 128, the 128 evaluation
             prompts are carved from the pool instead (then the pool needs >= 4,225).
"""
import gzip
import hashlib
import io
import json
import re
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
SRC = PKG / 'sources/datasets'
TOKENIZER = ROOT / 'model_staging/dflash_qwen3_4b/target'
MAX_PROMPT = 3072
POOL_MIN = 4097
EVAL_N = 128
HELDOUT = {'test', 'eval', 'evaluation', 'valid', 'validation', 'val', 'holdout', 'heldout', 'dev'}
DATA_EXT = ('.json', '.jsonl', '.parquet', '.csv', '.jsonl.gz', '.json.gz')


def text_key(s):          # = experiments/paper_expansion_20260919/prepare_prompt_pools.text_key (test_cpu.py checks identity)
    return hashlib.sha256(' '.join(s.split()).encode()).hexdigest()


def user_text(row):       # = prepare_prompt_pools.user_text
    return '\n'.join(m['content'] for m in row['messages'] if m['role'] == 'user')


def question_key(row):    # = prepare_prompt_pools.question_key
    return text_key(row.get('question', user_text(row)))


def _name_heldout(name):
    s = name.lower()
    toks = re.split(r'[-_.]', s)
    return s in HELDOUT or toks[0] in HELDOUT or toks[-1] in HELDOUT


def card_heldout(readme_text):
    """Paths/globs that the dataset card's `configs` front matter lists under a held-out config or split name."""
    import yaml
    if not readme_text.startswith('---'):
        return []
    meta = yaml.safe_load(readme_text.split('---', 2)[1]) or {}
    out = []
    for cfg in meta.get('configs') or []:
        files = cfg.get('data_files') or []
        files = [files] if isinstance(files, str) else files
        for e in files:
            e = dict(split='train', path=e) if isinstance(e, str) else e
            paths = [e.get('path')] if isinstance(e.get('path'), str) else (e.get('path') or [])
            if _name_heldout(str(cfg.get('config_name', ''))) or _name_heldout(str(e.get('split', ''))):
                out += paths
    return out


def is_heldout(path, card_globs=()):
    import fnmatch
    parts = re.split(r'[/]', path.lower())
    stems = [re.sub(r'(\.jsonl|\.json|\.parquet|\.csv)(\.gz)?$', '', p) for p in parts]
    return any(_name_heldout(s) for s in stems) or any(fnmatch.fnmatch(path, g) for g in card_globs)


ROLE = {'human': 'user', 'user': 'user', 'gpt': 'assistant', 'assistant': 'assistant', 'system': 'system', 'model': 'assistant'}


def to_messages(row):
    conv = row.get('messages') if isinstance(row.get('messages'), list) else row.get('conversations')
    if isinstance(conv, list):
        out = []
        for m in conv:
            role = ROLE.get(str(m.get('role', m.get('from', ''))).lower())
            content = m.get('content', m.get('value'))
            if role is None or not isinstance(content, str):
                return None
            if role == 'assistant':
                break
            out.append(dict(role=role, content=content))
        return out if any(m['role'] == 'user' for m in out) else None
    if isinstance(row.get('prompt'), str):
        sys_ = [dict(role='system', content=row['system'])] if isinstance(row.get('system'), str) and row['system'] else []
        return sys_ + [dict(role='user', content=row['prompt'])]
    if isinstance(row.get('instruction'), str):
        inp = row.get('input')
        return [dict(role='user', content=row['instruction'] + (f'\n\n{inp}' if isinstance(inp, str) and inp.strip() else ''))]
    if isinstance(row.get('question'), str):
        return [dict(role='user', content=row['question'])]
    return None


def read_rows(path):
    p = str(path)
    if p.endswith('.parquet'):
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    opener = gzip.open if p.endswith('.gz') else open
    with opener(path, 'rt') as f:
        if p.endswith('.csv'):
            import csv
            return list(csv.DictReader(f))
        text = f.read()
    if '.jsonl' in p:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    return data['rows'] if isinstance(data, dict) and 'rows' in data else data


def local_files(name, rev, fetch=True, subset=None):
    """Download (if needed) every data file of dataset `name` at commit `rev` (only folder `subset`/ if the adapter card
    names the subset it was trained on); SHA-256 checked against the LFS oid."""
    sys.path.insert(0, str(PKG))
    import hubfetch
    folder = SRC / name.replace('/', '__') / rev
    entries = [e for e in hubfetch.tree(name, rev, 'dataset') if e['type'] == 'file']
    data = [e for e in entries if e['path'].lower().endswith(DATA_EXT) and (subset is None or e['path'].startswith(subset + '/'))]
    scripts = [e for e in entries if e['path'].endswith('.py')]
    readme = folder / 'README.md'
    if not readme.exists() and any(e['path'] == 'README.md' for e in entries) and fetch:
        import requests
        readme.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f'https://huggingface.co/datasets/{name}/resolve/{rev}/README.md', timeout=(15, 60)); r.raise_for_status()
        readme.write_bytes(r.content)
    card_globs = card_heldout(readme.read_text()) if readme.exists() else []
    out = []
    for e in data:
        dest = folder / e['path']
        want = (e.get('lfs') or {}).get('oid')
        if not dest.exists() and fetch:
            dest.parent.mkdir(parents=True, exist_ok=True)
            blob = hubfetch.get_bytes(f'https://huggingface.co/datasets/{name}/resolve/{rev}/{e["path"]}', timeout=600)
            dest.write_bytes(blob)
        if want:
            got = hashlib.sha256(dest.read_bytes()).hexdigest()
            assert got == want, f'{dest}: sha256 {got} != LFS oid {want}'
        out.append(dict(path=e['path'], local=str(dest), sha256=hashlib.sha256(dest.read_bytes()).hexdigest(), size=e.get('size'),
                        heldout=is_heldout(e['path'], card_globs)))
    return out, [e['path'] for e in scripts]


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)


def prompt_len(tok, messages):
    return len(tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False))


def extract(files, tok):
    """-> (pool rows, held-out rows) of eligible unique prompts, plus counts. Rows keep their source location."""
    pool, held, stats = {}, {}, dict(rows=0, no_prompt=0, too_long=0, duplicate=0)
    for f in sorted(files, key=lambda x: x['path']):
        try:
            rows = read_rows(f['local'])
        except Exception:  # noqa: BLE001  (unparseable data file -> contributes no prompts)
            rows = []
        if not isinstance(rows, list):
            rows = []                       # configuration/metadata JSON (a dict), not a table of rows
        for i, raw in enumerate(rows):
            if not isinstance(raw, dict):
                stats['rows'] += 1; stats['no_prompt'] += 1; continue
            stats['rows'] += 1
            msgs = to_messages(raw)
            if not msgs:
                stats['no_prompt'] += 1; continue
            row = dict(messages=msgs)
            k = question_key(row)
            target = held if f['heldout'] else pool
            if k in target:
                stats['duplicate'] += 1; continue
            n = prompt_len(tok, msgs)
            if n > MAX_PROMPT:
                stats['too_long'] += 1; continue
            target[k] = dict(key=k, messages=msgs, prompt_tokens=n, source=dict(file=f['path'], row=i),
                             reference=_reference(raw))
    held = {k: v for k, v in held.items() if k not in pool}
    return pool, held, stats


def _reference(raw):
    conv = raw.get('messages') if isinstance(raw.get('messages'), list) else raw.get('conversations')
    if isinstance(conv, list):
        for m in conv:
            if ROLE.get(str(m.get('role', m.get('from', ''))).lower()) == 'assistant':
                return m.get('content', m.get('value'))
    for k in ('gold', 'response', 'output', 'answer', 'completion'):
        if isinstance(raw.get(k), str):
            return raw[k]
    return None


def count(repo, datasets, subsets=None):
    """Filter A7 for one candidate: first declared dataset that yields enough eligible prompts.
    subsets: {dataset: folder} when the adapter card names the subset it was trained on (select_targets.CARD_SUBSET)."""
    subsets = subsets or {}
    sys.path.insert(0, str(PKG))
    import hubfetch
    tok = tokenizer()
    tried = []
    for name in datasets:
        info = hubfetch.get_json(f'https://huggingface.co/api/datasets/{name}')
        rev = info['sha']
        files, scripts = local_files(name, rev, subset=subsets.get(name))
        if not files:
            tried.append(dict(dataset=name, rev=rev, reason='no data files' + (' (loading script only)' if scripts else ''))); continue
        pool, held, stats = extract(files, tok)
        res = dict(dataset=name, rev=rev, subset=subsets.get(name), files=[{k: f[k] for k in ('path', 'sha256', 'heldout')} for f in files], stats=stats,
                   pool_unique=len(pool), heldout_unique=len(held))
        enough = len(pool) >= POOL_MIN and (len(held) >= EVAL_N or len(pool) >= POOL_MIN + EVAL_N)
        if enough:
            return dict(res, ok=True, reason=None, eval_from='heldout' if len(held) >= EVAL_N else 'pool')
        tried.append(dict(res, reason=f'only {len(pool)} unique eligible training prompts / {len(held)} held-out (need >= {POOL_MIN} and 128)'))
    return dict(ok=False, reason=' | '.join(f'{t["dataset"]}: {t["reason"]}' for t in tried), tried=tried)
