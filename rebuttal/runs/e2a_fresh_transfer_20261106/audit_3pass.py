#!/usr/bin/env python3
"""E2a Amendment A2 audits (CPU only). <copy> = a fetched copy of the node package directory.

  python3 audit_3pass.py --stage release <copy>
      Checks every pass-0 run of the six A2 cells on the copy (complete, 128 rows, key = digest(contract), checkpoint
      sha = checkpoint_sha256.txt, pass-0 release present). Derives every A2 run's expected contract/key/output:
        canonical mapped pass r : pass-0 contract with timing_pass = r            -> NEW release validation/eval_<key>
        T1 matched mapped pass r: pass-0 contract + timing_pass = r + validated_parent_contract = pass-0 key
                                  (the harness looks up the pass-0 release; seed 20260922 via e2a3_eval_matched.py
                                  --parent-key)                                   -> no new release
        T4 matched mapped pass r: pass-0 contract (the T2/T4 harness keeps the pass out of the key), pass<r>.json
                                                                                  -> no new release
        native_rep / native_ref : the existing native contract (T1: pass 0; canonical: pass r; T4 matched: same key),
                                  re-run into rep/p<r>/ -> byte-identical copies of its release (and, for matched,
                                  of matched/data/frozen/<domain>_*.json) staged there
      Refuses (writes nothing but the audit file) if anything fails. Writes validation/e2a3_plan.json and
      audit_3pass_release.json.
  python3 audit_3pass.py --stage check <copy>
      After the runs: each A2 output exists, is complete (128 rows), has the expected key and contract, evaluated the
      same prompts (id, input_ids) as pass 0 of its tag, and reports output-token, acceptance-length and pooled-tau
      identity with pass 0 (greedy). tau parity = pooled tau exactly equal to pass 0. Writes audit_3pass_check.json.
"""
import argparse
import copy
import datetime
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e2a3_plan import CELLS, NEW_PASSES, SFX, PKG, cell_entries, digest, native_kind, read, sha, with_pass  # noqa: E402

CK = {l.split()[1]: l.split()[0] for l in (HERE / 'checkpoint_sha256.txt').read_text().splitlines() if l.strip()}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(v, indent=1) + '\n')


def index_runs(src):
    """{(tag, pass): (relative file, json)} for every complete full run in the copy (same matching rule as aggregate.py)."""
    out = {}
    files = [(f, False) for f in (src / 'evaluations').glob('*/part0.json')]
    files += [(f, True) for f in (src / 'matched/evaluations').glob('*/*.json')]
    entries = [p for pc in CELLS for p in cell_entries(*pc)]
    for f, matched in files:
        j = read(f)
        if j.get('preflight') or not j.get('complete') or len(j['rows']) != 128:
            continue
        c = j['contract']
        for p in entries:
            if (p['harness'] == 'canonical') != (not matched):
                continue
            if not matched:
                ok = c['case'].get('fresh_cohort') == p['cohort'] and c['case']['pair'] == p['pair'] and c['method'] == p['method']
                ok = ok and (p['method'] != 'mapped' or c['checkpoint_sha'] == CK[p['checkpoint']])
                r = c['timing_pass']
            else:
                pair = c.get('pair') or c['case'].get('pair')
                ok = pair == p['pair'] and c['domain'] == p['cohort'] and c['method'] == p['method']
                ok = ok and (p['method'] != 'mapped' or c['checkpoint_sha256'] == CK[p['checkpoint']])
                r = int(f.name[4]) if f.name.startswith('pass') else c.get('timing_pass', 0)
            if ok:
                assert (p['tag'], r) not in out, ('duplicate', p['tag'], r)
                out[(p['tag'], r)] = (str(f.relative_to(src)), j)
    return out


def release_ok(path, key):
    if not path.exists():
        return False
    v = read(path)
    return bool(v.get('passed') and v.get('manual_audit') and v.get('contract') == key)


def stage_release(src):
    runs = index_runs(src)
    report, plan, ok = [], dict(created=now(), node_copy=str(src), runs=[]), True
    new_releases, copies = {}, []
    for pair, cohort in CELLS:
        entries = cell_entries(pair, cohort)
        nkind = native_kind(pair, cohort)
        for p in entries:
            item = dict(tag=p['tag'], harness=p['harness'], method=p['method'], problems=[]); report.append(item)
            if (p['tag'], 0) not in runs:
                item['problems'].append('pass 0 missing from the copy'); ok = False; continue
            f0, j0 = runs[(p['tag'], 0)]; c0 = j0['contract']; k0 = j0['key']
            if k0 != digest(c0) or Path(f0).parent.name != k0:
                item['problems'].append('pass-0 key mismatch')
            if p['method'] == 'mapped':
                if p['harness'] == 'canonical' and c0['checkpoint_sha'] != CK[p['checkpoint']]:
                    item['problems'].append('checkpoint sha')
                if p['harness'] == 'matched' and c0['checkpoint_sha256'] != CK[p['checkpoint']]:
                    item['problems'].append('checkpoint sha')
            vdir = src / ('validation' if p['harness'] == 'canonical' else 'matched/validation')
            item.update(pass0_key=k0, pass0_file=f0, pass0_job=j0.get('job_id'))
            for r in NEW_PASSES:
                run = dict(cell=f'{pair}_{cohort}', tag=p['tag'], method=p['method'], harness=p['harness'], new_pass=r,
                           pass0_key=k0, pass0_file=f0)
                if p['method'] == 'mapped':
                    args = with_pass(p['commands']['0'], r)
                    run['kind'] = 'mapped'
                    if p['harness'] == 'canonical':
                        c = copy.deepcopy(c0); c['timing_pass'] = r; k = digest(c)
                        run.update(expected_key=k, expected_contract_diff=['timing_pass'], release_key=k,
                                   output=f'evaluations/{k}/part0.json', args=args)
                        new_releases[k] = (p['tag'], r, k0)
                    elif pair == 'T1':
                        c = copy.deepcopy(c0); c['timing_pass'] = r; c['validated_parent_contract'] = k0; k = digest(c)
                        run.update(expected_key=k, expected_contract_diff=['timing_pass', 'validated_parent_contract'],
                                   release_key=k0, output=f'matched/evaluations/{k}/part0.json')
                        if p['label'] == '20260922':
                            args = [f'{PKG}/e2a3_eval_matched.py', '--parent-key', k0] + args[1:]
                        run['args'] = args
                    else:
                        run.update(expected_key=k0, expected_contract_diff=[], release_key=k0,
                                   output=f'matched/evaluations/{k0}/pass{r}.json', args=args)
                else:
                    run['kind'] = nkind
                    root = f'rep/p{r}'
                    if nkind == 'native_rep':  # T1 matched native: pass-0 contract re-run
                        kn, cn, fn = k0, c0, f0
                        args = [f'{PKG}/e2a3_eval_matched.py', '--root', root] + p['commands']['0'][1:]
                        out = f'{root}/matched/evaluations/{kn}/part0.json'
                    elif p['harness'] == 'canonical':  # native pass r contract re-run
                        if (p['tag'], r) not in runs:
                            item['problems'].append(f'native pass {r} missing'); ok = False; continue
                        fn, jn = runs[(p['tag'], r)]; kn, cn = jn['key'], jn['contract']
                        args = [f'{PKG}/e2a3_eval_ref.py', '--root', root] + p['commands'][str(r)][1:]
                        out = f'{root}/evaluations/{kn}/part0.json'
                    else:  # T4 matched native: same key for every pass, pass<r>.json
                        if (p['tag'], r) not in runs:
                            item['problems'].append(f'native pass {r} missing'); ok = False; continue
                        fn, jn = runs[(p['tag'], r)]; kn, cn = jn['key'], jn['contract']
                        args = [f'{PKG}/e2a3_eval_matched.py', '--root', root] + p['commands'][str(r)][1:]
                        out = f'{root}/matched/evaluations/{kn}/pass{r}.json'
                    rel_src = vdir / f'eval_{kn}_release.json'
                    rel_dst = (f'{root}/validation' if p['harness'] == 'canonical' else f'{root}/matched/validation') + f'/eval_{kn}_release.json'
                    copies.append((rel_src, rel_dst))
                    if p['harness'] == 'matched':
                        for split in ('confirmation', 'warmup'):
                            copies.append((src / f'matched/data/frozen/{cohort}_{split}.json', f'{root}/matched/data/frozen/{cohort}_{split}.json'))
                    run.update(expected_key=kn, expected_contract_diff=[], release_key=kn, output=out, args=args,
                               reference_file=fn, reference_pass=(0 if nkind == 'native_rep' else r))
                if (src / run['output']).exists():
                    item['problems'].append(f"pass {r}: output already exists: {run['output']}"); ok = False
                plan['runs'].append(run)
            # the pass-0 release (for matched mapped / repeats) must exist and be valid
            if not release_ok(vdir / f'eval_{k0}_release.json', k0):
                item['problems'].append('pass-0 release missing or invalid')
            ok &= not item['problems']
    for k in new_releases:
        if (HERE / 'validation' / f'eval_{k}_release.json').exists():
            ok = False; report.append(dict(tag='release', problems=[f'release for {k} already exists']))
    for s, d in copies:
        if not Path(s).exists():
            ok = False; report.append(dict(tag='copy', problems=[f'source missing {s}']))
    write(HERE / f'audit_3pass_release{SFX}.json', dict(stage='release', passed=ok, cases=report, timestamp=now(),
                                                  runs=len(plan['runs']), new_releases=len(new_releases)))
    for i in report:
        print(f"{i['tag']:<34} {'PASS' if not i['problems'] else 'FAIL'} p0={str(i.get('pass0_key'))[:12]} job={i.get('pass0_job')} {i['problems']}")
    if not ok:
        print('NOT RELEASED'); return
    for k, (tag, r, k0) in new_releases.items():
        write(HERE / 'validation' / f'eval_{k}_release.json', dict(
            passed=True, manual_audit=True, contract=k, parent_contract=k0, timestamp=now(),
            review=f'E2a A2 {tag} timing pass {r} (canonical): the completed and released pass-0 contract {k0[:12]} of this '
                   f'checkpoint with timing_pass={r}; nothing else differs (audit_3pass.py --stage release).'))
    for s, d in copies:
        d = HERE / d
        if d.exists():
            assert sha(d) == sha(s), d
            continue
        d.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(s, d)
        assert sha(d) == sha(s)
    write(HERE / f'validation/e2a3_plan{SFX}.json', plan)
    print('RELEASED', len(new_releases), 'new canonical keys;', len(set(d for _, d in copies)), 'files staged under rep/;',
          len(plan['runs']), 'A2 runs -> validation/e2a3_plan.json')


def pooled(rows):
    acc = [x for r in rows for x in r['acceptance_lengths']]
    return sum(acc) / len(acc)


def stage_check(src):
    plan = read(HERE / f'validation/e2a3_plan{SFX}.json')
    report, ok = [], True
    for run in plan['runs']:
        item = dict(tag=run['tag'], kind=run['kind'], new_pass=run['new_pass'], key=run['expected_key'], problems=[])
        report.append(item)
        f = src / run['output']
        if not f.exists():
            item['problems'].append('missing'); ok = False; continue
        j = read(f); c = j['contract']
        ref = read(src / (run.get('reference_file') or run['pass0_file']))
        j0 = read(src / run['pass0_file'])
        if not (j['key'] == run['expected_key'] == digest(c)):
            item['problems'].append('key differs from the A2 plan')
        a = {k: v for k, v in c.items()}; b = ref['contract']
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        if diff != sorted(run['expected_contract_diff']):
            item['problems'].append(f'contract diff vs reference {diff}')
        if not (j['complete'] and not j.get('preflight') and len(j['rows']) == 128):
            item['problems'].append(f"incomplete ({len(j['rows'])}/128)")
        if [(r['id'], r['input_ids']) for r in j['rows']] != [(r['id'], r['input_ids']) for r in j0['rows']]:
            item['problems'].append('prompts differ from pass 0')
        if not all(r['seconds'] > 0 for r in j['rows']):
            item['problems'].append('non-positive timing')
        o0 = {r['id']: r for r in j0['rows']}
        tau, tau0 = pooled(j['rows']), pooled(j0['rows'])
        item.update(job_id=j.get('job_id'), gpu_name=j.get('gpu_name'), tau=tau, tau_pass0=tau0, tau_parity=(tau == tau0),
                    output_ids_equal_pass0=sum(r['output_ids'] == o0[r['id']]['output_ids'] for r in j['rows']),
                    acceptance_equal_pass0=sum(r['acceptance_lengths'] == o0[r['id']]['acceptance_lengths'] for r in j['rows']))
        if not item['tau_parity']:
            item['problems'].append(f'TAU PARITY FAILED {tau} vs pass 0 {tau0}')
        ok &= not item['problems']
    write(HERE / f'audit_3pass_check{SFX}.json', dict(stage='check', passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(f"{i['tag']:<34} {i['kind']:<10} p{i['new_pass']} {'PASS' if not i['problems'] else 'FAIL'} job={i.get('job_id')} "
              f"tau={i.get('tau', float('nan')):.4f} p0={i.get('tau_pass0', float('nan')):.4f} out==p0 {i.get('output_ids_equal_pass0')}/128 {i['problems']}")
    print(f"A2 CHECK {'PASSED' if ok else 'FAILED'} ({sum(not i['problems'] for i in report)}/{len(report)})")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['release', 'check'], required=True); ap.add_argument('copy')
    a = ap.parse_args()
    (stage_release if a.stage == 'release' else stage_check)(Path(a.copy).resolve())
