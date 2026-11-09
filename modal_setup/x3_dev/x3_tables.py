#!/usr/bin/env python3
"""Pool X3 Modal results (unsharded part0 or the 8 even shards of --workers 16) per cell, check the row ids equal the
64-prompt dev split (rows[0::2] of the L1 dev file), and print | arm | domain | tau | rows | (+ Turing tau if a Turing
measurement copy is given in turing_ref/). Also compares a cell row-by-row with a Turing reference (output_ids, counts).
  python modal_setup/x3_dev/x3_tables.py [--pull]        (--pull: fetch results/ from the relayspec-x3dev volume first)
  python modal_setup/x3_dev/x3_tables.py --compare <modal json(s), comma-sep> <turing json>"""
import json, subprocess, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEV = REPO / 'rebuttal/runs/l1_lora_sweep_20261107/data/dev'
RES = HERE / 'results'
SHARDS = 16


def tau(rows):
    return sum(r['accepted_new_tokens_upstream'] for r in rows) / sum(r['verification_steps'] for r in rows)


def dev_ids(d):
    return [r['group_id'] for r in json.loads((DEV / f'{d}_dev.json').read_text())[0::2]]


def compare(modal_rows, ref_rows):
    ref = {r['group_id']: r for r in ref_rows}
    out = dict(rows=len(modal_rows), matched=0, ids_missing_in_ref=0, output_ids_identical=0, counts_identical=0, diffs=[])
    for r in modal_rows:
        t = ref.get(r['group_id'])
        if t is None:
            out['ids_missing_in_ref'] += 1; continue
        out['matched'] += 1
        same_out = r['output_ids'] == t['output_ids']
        same_cnt = (r['accepted_new_tokens_upstream'], r['verification_steps']) == (t['accepted_new_tokens_upstream'], t['verification_steps'])
        out['output_ids_identical'] += same_out; out['counts_identical'] += same_cnt
        if not (same_out and same_cnt):
            first = next((i for i, (a, b) in enumerate(zip(r['output_ids'], t['output_ids'])) if a != b),
                         min(len(r['output_ids']), len(t['output_ids'])))
            out['diffs'].append(dict(group_id=r['group_id'][:12], first_diff_token=first, len_modal=len(r['output_ids']),
                                     len_turing=len(t['output_ids']), modal=(r['accepted_new_tokens_upstream'], r['verification_steps']),
                                     turing=(t['accepted_new_tokens_upstream'], t['verification_steps'])))
    common = [r for r in modal_rows if r['group_id'] in ref]
    if common:
        out['tau_modal_common'] = tau(common); out['tau_turing_common'] = tau([ref[r['group_id']] for r in common])
    return out


def pull():
    RES.mkdir(exist_ok=True)
    subprocess.run(['modal', 'volume', 'get', '--force', 'relayspec-x3dev', 'results', str(HERE)], capture_output=True)


def cells():
    """{(run base, d): {shard: measurement}} from results/<run>/<d>_eagle_part<k>.json (volume layout)."""
    got = defaultdict(dict)
    for p in sorted(RES.glob('*/*_eagle_part*.json')):
        run = p.parent.name
        base, _, s = run.partition('__s') if '__s' in run else (run, '', '-1')
        aid, d = base.rsplit('__', 1)
        got[(aid, d)][int(s)] = json.loads(p.read_text())
    return got


def table():
    rows_out = []
    for (aid, d), parts in sorted(cells().items(), key=lambda x: (x[0][1], x[0][0])):
        want = dev_ids(d)
        if -1 in parts:
            rows = parts[-1]['rows']; complete = parts[-1]['complete']; nshard = 'unsharded'
            ids_ok = [r['group_id'] for r in rows] == want if complete else None
        else:
            rows = [r for k in sorted(parts) for r in parts[k]['rows']]
            complete = sorted(parts) == list(range(0, SHARDS, 2)) and all(parts[k]['complete'] for k in parts)
            nshard = f"{sum(parts[k]['complete'] for k in parts)}/8 shards done"
            ids_ok = sorted(r['group_id'] for r in rows) == sorted(want) if complete else None
            if complete:
                assert all(parts[k]['workers'] == SHARDS and parts[k]['worker'] == k for k in parts)
        ref = HERE / 'turing_ref' / f'{aid}_{d}_eagle_part0.json'
        t_tau = None
        if ref.is_file():
            tr = json.loads(ref.read_text())
            if tr.get('complete'):
                t_tau = tau(tr['rows'])
        rows_out.append(dict(arm=aid, domain=d, tau=tau(rows) if rows else None, rows=len(rows), complete=complete,
                             ids_equal_dev64=ids_ok, status=nshard, turing_tau=t_tau))
    return rows_out


KINDS = ('maps', 'direct')
LRS = ('3e-5', '1e-4', '3e-4', '1e-3', '3e-3')
TARGETS = ('math', 'nanocoder', 'kicad')
TNAME = {'math': 'GSM8K (math)', 'nanocoder': 'NanoCoder', 'kicad': 'KiCad'}
PKG = REPO / 'rebuttal/runs/x3_eagle_lr_20261109'
TREF = HERE / 'turing_ref/node09/eval'     # read-only rsync of node09 scratch eval/<aid>/measurements/<d>_eagle_part0.json


def _release_sha(aid, d):
    return json.loads((PKG / 'validation' / f'eval_{aid}_{d}_release.json').read_text())['export_sha256']


def full_cell(aid, d):
    """One X3 cell from Turing (complete --workers 2 --worker 0 part0) or Modal (8 complete even shards of 16, local
    results/<run>.measurement.json). Every measurement's export_sha256 must equal the eval release; ids must equal dev64."""
    want_sha, want_ids = _release_sha(aid, d), dev_ids(d)
    out = dict(aid=aid, d=d, tau=None, source=None, notes=[])
    t = TREF / aid / 'measurements' / f'{d}_eagle_part0.json'
    if t.is_file():
        m = json.loads(t.read_text())
        ok = (m.get('complete') and m['workers'] == 2 and m['worker'] == 0 and m['export_sha256'] == want_sha
              and [r['group_id'] for r in m['rows']] == want_ids)
        out['turing'] = dict(tau=tau(m['rows']) if m['rows'] else None, rows=len(m['rows']), complete=m.get('complete'),
                             sha_ok=m['export_sha256'] == want_sha, ok=bool(ok))
    parts = {}
    for k in range(0, SHARDS, 2):
        f = RES / f'{aid}__{d}__s{k}.measurement.json'
        if f.is_file():
            parts[k] = json.loads(f.read_text())
    if parts:
        rows = [r for k in sorted(parts) for r in parts[k]['rows']]
        allp = sorted(parts) == list(range(0, SHARDS, 2))
        ok = (allp and all(parts[k]['complete'] and parts[k]['workers'] == SHARDS and parts[k]['worker'] == k for k in parts)
              and all(parts[k]['export_sha256'] == want_sha for k in parts)
              and sorted(r['group_id'] for r in rows) == sorted(want_ids))
        out['modal'] = dict(tau=tau(rows) if rows else None, rows=len(rows), shards=len(parts),
                            sha_ok=all(parts[k]['export_sha256'] == want_sha for k in parts), ok=bool(ok), _rows=rows)
    if out.get('turing', {}).get('ok'):
        out.update(tau=out['turing']['tau'], source='Turing')
    elif out.get('modal', {}).get('ok'):
        out.update(tau=out['modal']['tau'], source='Modal')
    if out.get('turing', {}).get('ok') and out.get('modal', {}).get('ok'):
        out['notes'].append(f"both: Turing {out['turing']['tau']:.4f}, Modal {out['modal']['tau']:.4f}")
    return out


def full_table(path):
    import math
    C = {(k, lr, d): full_cell(f'{k}_lr{lr}', d) for k in KINDS for lr in LRS for d in TARGETS}
    geo = {}
    for k in KINDS:
        for lr in LRS:
            v = [C[(k, lr, d)]['tau'] for d in TARGETS]
            geo[(k, lr)] = math.exp(sum(math.log(x) for x in v) / 3) if all(v) else None
    f = lambda v: f'{v:.3f}' if v is not None else 'missing'  # noqa: E731
    src = lambda c: {'Turing': 'T', 'Modal': 'M'}.get(c['source'], '-')  # noqa: E731
    L = ['# X3 dev tau: EAGLE-3 learning-rate sweep (Qwen3-4B), 64 L1 dev prompts per target', '',
         'tau = pooled accepted tokens / verification steps over the 64 dev prompts (`--workers 2 --worker 0` rows; '
         'Modal cells pool the 8 even shards of `--workers 16`, whose union is the same 64 prompts). '
         '**Bold** = best LR per kind (row) for that target / for the geometric mean. '
         'Source tag after each value: T = Turing (node09, L40S), M = Modal (L40S). '
         'Every measurement export_sha256 equals its eval release; every cell has exactly the 64 dev group ids.', '']
    def block(title, val, tag):
        L.append(f'## {title}'); L.append('')
        L.append('| kind | ' + ' | '.join(f'lr {lr}' for lr in LRS) + ' | best LR |')
        L.append('|---|' + '---|' * (len(LRS) + 1))
        for k in KINDS:
            vs = [val(k, lr) for lr in LRS]
            best = max((v, lr) for v, lr in zip(vs, LRS) if v is not None)[1] if any(v is not None for v in vs) else None
            cells = []
            for v, lr in zip(vs, LRS):
                s = f(v) + (f' {tag(k, lr)}' if tag else '')
                cells.append(f'**{s}**' if lr == best else s)
            L.append(f'| {k} | ' + ' | '.join(cells) + f' | {best} |')
        L.append('')
    for d in TARGETS:
        block(f'{TNAME[d]}', lambda k, lr, d=d: C[(k, lr, d)]['tau'], lambda k, lr, d=d: src(C[(k, lr, d)]))
    block('Geometric mean over the 3 targets', lambda k, lr: geo[(k, lr)], None)
    L.append('## Provenance per cell'); L.append('')
    L.append('| arm | target | tau | source | Turing (rows, complete, sha ok) | Modal (shards, rows, sha ok) |')
    L.append('|---|---|---|---|---|---|')
    for k in KINDS:
        for lr in LRS:
            for d in TARGETS:
                c = C[(k, lr, d)]; t = c.get('turing'); m = c.get('modal')
                ts = f"{t['rows']}, {t['complete']}, {t['sha_ok']}" if t else '-'
                ms = f"{m['shards']}/8, {m['rows']}, {m['sha_ok']}" if m else '-'
                L.append(f"| {k}_lr{lr} | {d} | {f(c['tau'])} | {c['source'] or 'MISSING'} | {ts} | {ms} |")
    Path(path).write_text('\n'.join(L) + '\n')
    return C, geo


if __name__ == '__main__':
    a = sys.argv[1:]
    if '--full' in a:
        C, geo = full_table(a[a.index('--full') + 1])
        print(Path(a[a.index('--full') + 1]).read_text())
        sys.exit()
    if '--compare' in a:
        i = a.index('--compare')
        mrows = [r for f in a[i + 1].split(',') for r in json.loads(Path(f).read_text())['rows']]
        print(json.dumps(compare(mrows, json.loads(Path(a[i + 2]).read_text())['rows']), indent=1))
        sys.exit()
    if '--pull' in a:
        pull()
    print('| arm | domain | tau | rows | complete | ids = dev64 | status | Turing tau |')
    print('|---|---|---|---|---|---|---|---|')
    for r in table():
        f = lambda v: f'{v:.3f}' if isinstance(v, float) else str(v)  # noqa: E731
        print(f"| {r['arm']} | {r['domain']} | {f(r['tau'])} | {r['rows']} | {r['complete']} | {r['ids_equal_dev64']} | "
              f"{r['status']} | {f(r['turing_tau'])} |")
