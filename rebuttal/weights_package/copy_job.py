#!/usr/bin/env python3
"""Execute plan.json inside a CPU-only node08 Slurm job (run under `nice -n 19 ionice -c3`).

For every run with status 'copy': copy each weight file and each record verbatim into DEST/<dest_dir>/ (never hard links),
hashing the source stream while copying and then re-reading the copy from disk; compare with the recorded sha256 where a
record names one. Existing destination files are never overwritten: if one exists it is re-hashed and must equal the
source (append/re-run mode). Writes TRAINING.md + SHA256SUMS per run and README.md, INDEX.csv, index.json,
SHA256SUMS, verification.json at the root. Sources are only read.
"""
import hashlib, json, os, shutil, sys, tarfile, time

CHUNK = 16 << 20
WP = os.path.expanduser('~/spec_decode/rebuttal/logs/weights_package')
PLAN_DIR = os.path.join(WP, 'plan')
FLAG = os.path.join(WP, 'second_pass.flag')     # created after upload_local.sh + plan rebuild
plan = json.load(open(os.path.join(PLAN_DIR, 'plan.json')))
DEST = plan['dest']
assert DEST.startswith('/tmp/yashas.kotre/shared/relayspec_trained_weights_'), DEST
LEDGER = os.path.join(DEST, '.verify_ledger.json')
os.umask(0o027)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(CHUNK), b''):
            h.update(c)
    return h.hexdigest()


def inside_dest(p):
    rp = os.path.realpath(p)
    return rp.startswith(os.path.realpath(DEST) + '/')


ledger = json.load(open(LEDGER)) if os.path.exists(LEDGER) else {}
# snapshot every text produced by build_plan.py now, so a concurrent plan rebuild cannot race this job
def load_texts(pl):
    t = {}
    for _r in pl['runs']:
        if _r['status'] == 'copy':
            t[_r['id']] = open(os.path.join(PLAN_DIR, 'TRAINING', _r['id'].replace('/', '__') + '.md')).read()
    return t, {name: open(os.path.join(PLAN_DIR, name), 'rb').read() for name in ('README.md', 'INDEX.csv', 'index.json')}


TEXTS, ROOT_TEXTS = load_texts(plan)


def copy_verify(src, dst, expected=None, tar_member=None):
    """returns dict(src_sha, dst_sha, ok, action)."""
    assert inside_dest(dst), dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    key = dst[len(DEST) + 1:]
    if tar_member:
        st_src = os.stat(src)
        sig = [src + '::' + tar_member, st_src.st_size, int(st_src.st_mtime)]
    else:
        st_src = os.stat(src)
        sig = [src, st_src.st_size, int(st_src.st_mtime)]
    if os.path.exists(dst):
        prev = ledger.get(key)
        st = os.stat(dst)
        if prev and prev.get('sig') == sig and prev.get('dst_size') == st.st_size and prev.get('dst_mtime') == int(st.st_mtime) and prev.get('ok'):
            return dict(prev, action='verified earlier (ledger; unchanged size/mtime)')
        dsha = sha_file(dst)
        if tar_member:
            with tarfile.open(src) as t:
                f = t.extractfile(tar_member)
                h = hashlib.sha256()
                for c in iter(lambda: f.read(CHUNK), b''):
                    h.update(c)
                ssha = h.hexdigest()
        else:
            ssha = sha_file(src)
        ok = ssha == dsha and (expected is None or expected == ssha)
        res = dict(src_sha=ssha, dst_sha=dsha, expected=expected, ok=ok, action='existed; re-hashed (kept, not overwritten)',
                   sig=sig, dst_size=st.st_size, dst_mtime=int(st.st_mtime))
        ledger[key] = res
        return res
    tmp = dst + '.part'
    h = hashlib.sha256()
    if tar_member:
        with tarfile.open(src) as t:
            fin = t.extractfile(tar_member)
            with open(tmp, 'wb') as fout:
                for c in iter(lambda: fin.read(CHUNK), b''):
                    h.update(c)
                    fout.write(c)
    else:
        with open(src, 'rb') as fin, open(tmp, 'wb') as fout:
            for c in iter(lambda: fin.read(CHUNK), b''):
                h.update(c)
                fout.write(c)
    os.replace(tmp, dst)
    ssha = h.hexdigest()
    dsha = sha_file(dst)          # independent re-read of the copy
    st = os.stat(dst)
    ok = ssha == dsha and (expected is None or expected == ssha)
    res = dict(src_sha=ssha, dst_sha=dsha, expected=expected, ok=ok, action='copied', sig=sig, dst_size=st.st_size,
               dst_mtime=int(st.st_mtime))
    ledger[key] = res
    return res


def write_text(path, text):
    assert inside_dest(path), path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        f.write(text)
    os.replace(path + '.tmp', path)


STATE = dict(copied_bytes=0, t0=time.time())


def job_end_epoch():
    """Slurm end time of this job (epoch seconds) or None; used to stop starting new runs before the time limit."""
    import subprocess, datetime
    jid = os.environ.get('SLURM_JOB_ID')
    if not jid:
        return None
    try:
        e = subprocess.run(['squeue', '-j', jid, '-h', '-o', '%e'], capture_output=True, text=True, timeout=30).stdout.strip()
        return datetime.datetime.strptime(e, '%Y-%m-%dT%H:%M:%S').timestamp()
    except Exception:
        return None


def time_left():
    end = job_end_epoch()
    return None if end is None else end - time.time()


def process_runs(plan, verification, only, done):
    for run in plan['runs']:
        if run['status'] != 'copy' or run['id'] in done:
            continue
        if only and run['id'] not in only and run['group'] not in only:
            continue
        tl = time_left()
        if tl is not None and tl < 15 * 60:
            log('stopping before the time limit (%.0f s left); remaining runs are copied by the next chunk' % tl)
            verification['stopped_early'] = True
            return
        done.add(run['id'])
        rd = os.path.join(DEST, run['dest_dir'])
        sums, vr = [], dict(files={}, records={})
        for f in run['files']:
            dst = os.path.join(rd, f['dest'])
            try:
                res = copy_verify(f['src'], dst, f.get('expected_sha256'), f.get('tar_member'))
            except Exception as e:
                res = dict(ok=False, error=repr(e))
            vr['files'][f['dest']] = {k: res.get(k) for k in ('src_sha', 'dst_sha', 'expected', 'ok', 'action', 'error')}
            if res.get('ok'):
                sums.append('%s  %s' % (res['dst_sha'], f['dest']))
                if res.get('action') == 'copied':
                    STATE['copied_bytes'] += res.get('dst_size') or 0
            else:
                verification['problems'].append(dict(run=run['id'], file=f['dest'], **{k: res.get(k) for k in ('src_sha', 'dst_sha', 'expected', 'error')}))
                log('PROBLEM', run['id'], f['dest'], res)
        for rec in run['records']:
            dst = os.path.join(rd, rec['dest'])
            try:
                res = copy_verify(rec['src'], dst)
            except Exception as e:
                res = dict(ok=False, error=repr(e))
            vr['records'][rec['dest']] = res.get('ok')
            if res.get('ok'):
                sums.append('%s  %s' % (res['dst_sha'], rec['dest']))
            else:
                verification['problems'].append(dict(run=run['id'], record=rec['dest'], error=res.get('error'), src_sha=res.get('src_sha'), dst_sha=res.get('dst_sha')))
        write_text(os.path.join(rd, 'TRAINING.md'), TEXTS[run['id']])
        write_text(os.path.join(rd, 'SHA256SUMS'), '\n'.join(sums) + '\n')
        verification['runs'][run['id']] = vr
        log('done', run['id'], 'files ok' if all(v['ok'] for v in vr['files'].values()) else 'FILE PROBLEM',
            '%.1f GB copied so far, %.0f s' % (STATE['copied_bytes'] / 1e9, time.time() - STATE['t0']))
        with open(LEDGER + '.tmp', 'w') as fo:
            json.dump(ledger, fo)
        os.replace(LEDGER + '.tmp', LEDGER)


def finalize(plan, root_texts, verification):
    copied_bytes, t0 = STATE['copied_bytes'], STATE['t0']
    # root files (regenerated every run from the plan; they describe the whole package)
    for name, data in root_texts.items():
        with open(os.path.join(DEST, name + '.tmp'), 'wb') as fo:
            fo.write(data)
        os.replace(os.path.join(DEST, name + '.tmp'), os.path.join(DEST, name))
    # whole-package checksum list over every included run (from the ledger) + root docs
    lines = []
    for run in plan['runs']:
        if run['status'] != 'copy':
            continue
        p = os.path.join(DEST, run['dest_dir'], 'SHA256SUMS')
        if os.path.exists(p):
            for line in open(p):
                if line.strip():
                    sha, rel = line.rstrip('\n').split('  ', 1)
                    lines.append('%s  %s/%s' % (sha, run['dest_dir'], rel))
    write_text(os.path.join(DEST, 'SHA256SUMS'), '\n'.join(lines) + '\n')
    n_files = sum(len(v['files']) for v in verification['runs'].values())
    n_ok = sum(1 for v in verification['runs'].values() for x in v['files'].values() if x['ok'])
    n_exp = sum(1 for v in verification['runs'].values() for x in v['files'].values() if x.get('expected'))
    n_exp_ok = sum(1 for v in verification['runs'].values() for x in v['files'].values() if x.get('expected') and x['ok'])
    verification.update(finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'), runs_processed=len(verification['runs']),
                        weight_files=n_files, weight_files_ok=n_ok, recorded_sha_checked=n_exp, recorded_sha_matched=n_exp_ok,
                        copied_bytes_this_run=copied_bytes, seconds=round(time.time() - t0))
    old = os.path.join(DEST, 'verification.json')
    hist = []
    if os.path.exists(old):
        try:
            prev = json.load(open(old))
            hist = prev.pop('history', [])
            hist.append({k: prev.get(k) for k in ('started', 'finished', 'runs_processed', 'weight_files', 'weight_files_ok', 'recorded_sha_checked', 'recorded_sha_matched', 'copied_bytes_this_run')})
        except Exception:
            pass
    verification['history'] = hist
    write_text(old, json.dumps(verification, indent=1))
    log('SUMMARY runs=%d weight_files=%d ok=%d recorded_sha checked=%d matched=%d problems=%d copied=%.2f GB' % (
        len(verification['runs']), n_files, n_ok, n_exp, n_exp_ok, len(verification['problems']), copied_bytes / 1e9))
    print('VERIFY_' + ('OK' if not verification['problems'] else 'PROBLEMS'), flush=True)


def main():
    global TEXTS
    os.makedirs(DEST, exist_ok=True)
    only = set(sys.argv[1:])          # optional: restrict to run ids / groups
    verification = dict(started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), runs={}, problems=[])
    done = set()
    process_runs(plan, verification, only, done)
    cur_plan, root_texts = plan, ROOT_TEXTS
    if not only and not verification.get('stopped_early'):
        # second pass: pick up runs that became 'copy' after a plan rebuild (local uploads, newly released fits)
        tl = time_left()
        deadline = time.time() + min(45 * 60, max(0, (tl if tl is not None else 45 * 60) - 25 * 60))
        while not os.path.exists(FLAG) and time.time() < deadline:
            time.sleep(60)
        if os.path.exists(FLAG):
            log('second pass: reloading plan (flag present)')
            try:
                new_plan = json.load(open(os.path.join(PLAN_DIR, 'plan.json')))
                assert new_plan['dest'] == DEST
                TEXTS, root_texts = load_texts(new_plan)
                cur_plan = new_plan
                process_runs(cur_plan, verification, only, done)
            except Exception as e:
                log('second pass skipped:', repr(e))
                verification['problems'].append(dict(second_pass_error=repr(e)))
                cur_plan, root_texts = plan, ROOT_TEXTS
        else:
            log('no second-pass flag within 45 min; finishing with the initial plan')
    finalize(cur_plan, root_texts, verification)


if __name__ == '__main__':
    main()
