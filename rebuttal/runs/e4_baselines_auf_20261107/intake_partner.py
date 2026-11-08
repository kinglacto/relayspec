#!/usr/bin/env python3
"""G1 intake of the partner's Table 6 tree (CPU, local, read-only on the tree). Writes intake/partner_inventory.json and
intake/intake_report.json. Nothing about the tree's layout is assumed; everything is found by content.

  rsync -a --max-size=512M yashas.kotre@turing.iiit.ac.in:<share_path>/ <copy>/      # code, records, manifests, prompts
  python3 intake_partner.py --tree <copy>

Requirements (README section 4); each is reported FOUND / MISSING / CHECK (needs a human decision):
  R1 code      SD2 trainer with drafter fine-tuning and an objective switch; OmniDraft trainer; the AUF used by the Table 6
               RelaySpec+AUF and SD2+AUF runs; the evaluation harness; (A2) generation/capture code
  R2 fit records    the recorded configuration/command of every Table 6 SD2-FT KL and OmniDraft fit (9 + 9)
  R3 eval records   result files that reproduce every Table 6 cell (matched by value: TPS, tau, xunadapted per seed)
  R4 data      4,096 rollouts per task (+ features for A1) and the 128 held-out prompts per task
  R5 checkpoints    RelaySpec AUF (9) for the control; optional SD2-FT KL / OmniDraft (O1)
  R6 environment    library versions used by the partner runs
  R7 AUF       the AUF callable shared by the RelaySpec/SD2+AUF runs (auf_reference.py proves equality at G1)
  R8 AR        how the harness avoids re-running AR (the paper's KiCad evaluations re-ran it: ~2 h per job)
"""
import argparse
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_e4 import PKG, SEEDS, TASKS, read, write  # noqa: E402

TEXT_EXT = {'.py', '.sh', '.sbatch', '.txt', '.md', '.json', '.jsonl', '.yaml', '.yml', '.toml', '.cfg', '.log', '.out', '.err', '.csv'}
KEYWORDS = {
    'auf': r'\bauf\b|accept[_ -]?until[_ -]?fail', 'kl': r'kl_div|\bkl\b|forward_kl|reverse_kl|reverse[_ ]kl',
    'steering': r'steer|w_hml|hml|w_s\b', 'lora': r'\blora\b|peft|LoraConfig', 'omnidraft': r'omni',
    'drafter_ft': r'unfreeze|full[_-]?ft|drafter[_-]?(ft|fine)|train_drafter|finetune', 'clip': r'clip_grad_norm|grad_clip|max_grad_norm',
    'generate': r'vllm|generate_vllm|TRAIN_CAP', 'capture': r'capture|hidden_states|feature', 'eval': r'speedup|tok/s|tokens_per_s|tau\b',
    'ar': r'\bAR\b|autoregressive|ar_cache|native_ar',
}
VERSION_RX = {k: re.compile(rf'\b{k}[=: v]+(\d+\.\d+(?:\.\d+)?(?:[+.\w-]*)?)', re.I) for k in ('torch', 'transformers', 'peft', 'vllm', 'accelerate')}


def sha(path, limit):
    if path.stat().st_size > limit:
        return None
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def flatten(x, prefix='', depth=0, out=None):
    out = [] if out is None else out
    if depth > 8:
        return out
    if isinstance(x, dict):
        for k, v in x.items():
            flatten(v, f'{prefix}.{k}' if prefix else str(k), depth + 1, out)
    elif isinstance(x, list):
        if len(x) <= 2000:
            for i, v in enumerate(x):
                flatten(v, f'{prefix}[{i}]', depth + 1, out)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out.append((prefix, float(x)))
    elif isinstance(x, str) and len(x) < 200:
        out.append((prefix, x))
    return out


def load_json_any(path):
    text = path.read_text(errors='replace')
    try:
        return json.loads(text)
    except Exception:
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    return None
        return rows


def targets():
    """(arm, task, seed, field, value, tolerance) for every Table 6 number E4 must locate."""
    ref = read(PKG / 'data/paper_reference.json')
    T = []
    for arm, cells in ref['cells'].items():
        for d in TASKS:
            for s in SEEDS:
                c = cells[d][str(s)]
                T += [(arm, d, s, 'tps', c['tps'], 0.006), (arm, d, s, 'tau', c['tau'], 0.0006),
                      (arm, d, s, 'x_unadapted', c['x_unadapted'], 0.0006)]
    for d in TASKS:
        for s in SEEDS:
            u = ref['unadapted'][d][str(s)]['tps']
            for v in (u if isinstance(u, list) else [u]):
                T.append(('unadapted', d, s, 'tps', v, 0.006))
    return T


def py_facts(path):
    src = path.read_text(errors='replace')
    facts = dict(options=[], functions=[], keywords={})
    for k, rx in KEYWORDS.items():
        n = len(re.findall(rx, src, re.I))
        if n:
            facts['keywords'][k] = n
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        facts['syntax_error'] = str(e)
        return facts
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if re.search(r'auf|kl|loss|objective|steer|lora|eval|generate|capture|main', node.name, re.I):
                facts['functions'].append(node.name)
        if isinstance(node, ast.Call) and getattr(node.func, 'attr', None) == 'add_argument':
            names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg in ('default', 'choices', 'type', 'action')}
            if names:
                facts['options'].append(dict(names=names, **kw))
    facts['has_main_guard'] = "__name__ == '__main__'" in src or '__name__ == "__main__"' in src
    return facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', required=True)
    ap.add_argument('--max-hash-mb', type=int, default=2048)
    ap.add_argument('--max-json-mb', type=int, default=64)
    a = ap.parse_args()
    root = Path(a.tree).resolve()
    assert root.is_dir(), root
    limit = a.max_hash_mb << 20
    inv, py, scripts, matches, records, versions, data_counts, ckpts, featdirs = [], {}, {}, {}, [], {}, [], [], {}
    T = targets()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ('__pycache__', '.git'))
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            rel = str(p.relative_to(root))
            if p.is_symlink() and not p.exists():
                inv.append(dict(path=rel, size=None, sha256=None, broken_link=True)); continue
            size = p.stat().st_size
            inv.append(dict(path=rel, size=size, sha256=sha(p, limit)))
            ext = p.suffix.lower()
            if ext in ('.pt', '.pth', '.safetensors', '.bin', '.npy', '.npz'):
                featdirs.setdefault(str(Path(rel).parent), [0, 0])
                featdirs[str(Path(rel).parent)][0] += 1; featdirs[str(Path(rel).parent)][1] += size
                if re.search(r'drafter|steer|adapter|lora|maps|relay|final|model|ckpt|checkpoint', fn, re.I) and size > (1 << 20):
                    ckpts.append(dict(path=rel, size=size))
            if ext == '.py':
                py[rel] = py_facts(p)
            if ext in ('.sh', '.sbatch') or fn.startswith('job_'):
                cmds = [l.strip() for l in p.read_text(errors='replace').splitlines()
                        if re.search(r'python|torchrun|accelerate launch', l) and not l.strip().startswith('#')]
                if cmds:
                    scripts[rel] = cmds
            if ext in TEXT_EXT and size <= (16 << 20):
                text = p.read_text(errors='replace')
                for k, rx in VERSION_RX.items():
                    for m in rx.findall(text)[:3]:
                        versions.setdefault(k, {}).setdefault(m, []).append(rel)
            if ext in ('.json', '.jsonl') and size <= (a.max_json_mb << 20):
                obj = load_json_any(p)
                if obj is None:
                    continue
                n = len(obj) if isinstance(obj, list) else None
                if n in (128, 4096) or (isinstance(obj, list) and n and n >= 100):
                    data_counts.append(dict(path=rel, records=n))
                flat = flatten(obj)
                nums = [(k, v) for k, v in flat if isinstance(v, float)]
                strs = {k: v for k, v in flat if isinstance(v, str)}
                hit = []
                for arm, d, s, field, val, tol in T:
                    if any(abs(v - val) <= tol for _, v in nums):
                        hit.append((arm, d, s, field))
                if hit:
                    matches[rel] = hit
                keys = {k.split('.')[-1].lower(): v for k, v in flat}
                if any(k in keys for k in ('lr', 'learning_rate', 'peak_lr')):
                    records.append(dict(path=rel, lr=keys.get('lr', keys.get('learning_rate', keys.get('peak_lr'))),
                                        grad_clip=keys.get('grad_clip', keys.get('max_grad_norm', keys.get('clip'))),
                                        weight_decay=keys.get('weight_decay'), seed=keys.get('seed'),
                                        objective=keys.get('objective', keys.get('loss', keys.get('loss_type'))),
                                        rank=keys.get('rank', keys.get('r', keys.get('lora_rank'))),
                                        text_hints={k: v for k, v in strs.items() if re.search(r'gsm|kicad|nano|seed|objective|loss', k + v, re.I)}
                                        if len(strs) < 400 else {}))
    # cell coverage by value matching: a cell is located when one file matches its tps and tau (or tps and ratio)
    cover = {}
    for rel, hit in matches.items():
        hs = set(hit)
        for arm, d, s, field in hit:
            if field == 'tps' and ((arm, d, s, 'tau') in hs or (arm, d, s, 'x_unadapted') in hs or arm == 'unadapted'):
                cover.setdefault(f'{arm}/{d}/{s}', []).append(rel)
    arms = ['sd2ft_kl', 'omnidraft_rkl', 'relayspec_auf', 'sd2_auf_frozen', 'sd2_kl_frozen', 'unadapted']
    need = {a2: [f'{a2}/{d}/{s}' for d in TASKS for s in SEEDS] for a2 in arms}
    kw_files = lambda k: sorted(f for f, v in py.items() if k in v['keywords'])
    R = {}
    R['R1_code'] = dict(status='CHECK', sd2_candidates=sorted(set(kw_files('steering')) & set(kw_files('kl'))),
                        omnidraft_candidates=sorted(set(kw_files('lora')) & (set(kw_files('omnidraft')) | set(kw_files('kl')))),
                        auf_candidates=kw_files('auf'), eval_candidates=kw_files('eval'),
                        generate_capture_candidates=sorted(set(kw_files('generate')) | set(kw_files('capture'))),
                        drafter_ft_candidates=kw_files('drafter_ft'))
    R['R2_fit_records'] = dict(status='CHECK', job_scripts=scripts,
                               sd2ft_like=[r for r in records if r['lr'] in (2e-5, '2e-5') or r['grad_clip'] in (0.5, '0.5')],
                               omnidraft_like=[r for r in records if r['weight_decay'] in (0.01, '0.01') or r['rank'] in (32, '32')])
    R['R3_eval_records'] = dict(status='FOUND' if all(c in cover for v in need.values() for c in v) else 'MISSING',
                                located={k: sorted(set(v)) for k, v in sorted(cover.items())},
                                missing={a2: [c for c in v if c not in cover] for a2, v in need.items()})
    R['R4_data'] = dict(status='CHECK', files_with_4096_or_128_records=[x for x in data_counts if x['records'] in (128, 4096)],
                        other_record_files=[x for x in data_counts if x['records'] not in (128, 4096)][:50],
                        tensor_dirs={k: dict(files=v[0], gib=round(v[1] / 2 ** 30, 2)) for k, v in sorted(featdirs.items())})
    R['R5_checkpoints'] = dict(status='CHECK' if ckpts else 'MISSING', files=ckpts)
    R['R6_environment'] = dict(status='FOUND' if versions else 'MISSING', versions=versions)
    R['R7_auf'] = dict(status='CHECK' if kw_files('auf') else 'MISSING', files=kw_files('auf'),
                       functions={f: [n for n in py[f]['functions'] if re.search('auf|loss|objective', n, re.I)] for f in kw_files('auf')})
    R['R8_ar'] = dict(status='CHECK', files=kw_files('ar'),
                      options={f: [o for o in py[f]['options'] if any(re.search(r'\bar\b|autoreg|native|cache|skip', n, re.I) for n in o['names'])]
                               for f in py})
    R['R8_ar']['options'] = {k: v for k, v in R['R8_ar']['options'].items() if v}
    write(PKG / 'intake/partner_inventory.json', dict(tree=str(root), files=inv))
    write(PKG / 'intake/intake_report.json', dict(tree=str(root), n_files=len(inv), python=py, requirements=R))
    print(f'{len(inv)} files, {len(py)} Python sources, {len(scripts)} job scripts, {len(matches)} files matching Table 6 values')
    for k, v in R.items():
        extra = ''
        if k == 'R3_eval_records':
            extra = ' missing: ' + ', '.join(f'{a2} {len(m)}' for a2, m in v['missing'].items() if m)
        print(f'{k:18s} {v["status"]}{extra}')
    print('INTAKE_WRITTEN (review intake/intake_report.json, then fill binding/partner_binding.json)')


if __name__ == '__main__':
    main()
