#!/usr/bin/env python3
"""E2b CPU self-tests (local, no GPU, no Turing). Writes nothing outside this package; temporary trees live in a
TemporaryDirectory inside this package and are removed. Never writes bytecode into the reused source trees.

  1 policy        every execution_policy.json flag is false
  2 prepare       prepare_package.py --check (fresh copies, references incl. contract/manifest reproduction, supplement tar)
  3 rebinding     each wrapper rebinds exactly HERE/BASE/guards; contract-relevant functions still see the paper's values
  4 guards        every wrapper refuses to run (exit != 0) with the policy false, with and without SLURM_JOB_ID, and creates
                  no output directory
  5 bundle        simulated build_code_bundle.py members with the README TREES additions + our package + supplement tar:
                  the builder's own IMPORT_CHECK passes, required_files.sha256 verifies, every wrapper imports from the
                  bundle tree only; without the TREES additions the sampling modules would be missing
  6 jobs          rendered sbatch resources/limits, lanes, submit-script syntax (bash -n), plan
  7 synthetic     e2b_audit_eval (dry run) + e2b_aggregate + e2b_verify_contracts (collection, fit) on synthetic copies
  8 slow (--slow) runtime-tokenizer gate of run_pair_collection.prepare() on all 16,384 frozen prompts with the local
                  tokenizer + the paper's 6-record preflight selection
Usage: test_cpu.py [--slow]
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
sys.path.insert(0, str(PKG))
import e2b_common as C  # noqa: E402

ENV = {k: v for k, v in os.environ.items() if not k.startswith('SLURM')}
ENV['PYTHONDONTWRITEBYTECODE'] = '1'
OUTPUT_DIRS = ['preflight_pair_collection', 'pair_collection', 'runtime_cache', 'provenance', 'manifests', 'preflight', 'fits',
               'evaluations', 'preflight_evaluations', 'preflight_eval', 'validation']
TREES_ADDITIONS = [('experiments/dflash_mse25_20260914', 1, {'.py'}), ('experiments/dflash_mse50_20260914', 1, {'.py'})]
RESULTS = []


def check(name, cond, detail=''):
    RESULTS.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f'  [{detail}]' if detail else ''))


def run(args, cwd=PKG, env=None, timeout=900):
    return subprocess.run([sys.executable] + args, cwd=cwd, env=env or ENV, capture_output=True, text=True, timeout=timeout)


def snippet(code, cwd=PKG):
    r = run(['-c', code], cwd=cwd)
    return r.returncode, (r.stdout + r.stderr).strip()


def t1_policy():
    p = C.read(PKG / 'execution_policy.json')
    check('policy: all six flags present and false', {k for k in p if k != 'note'} == {
        'collection_preflight_authorized', 'collection_authorized', 'fit_preflight_authorized', 'fit_authorized',
        'evaluation_preflight_authorized', 'evaluation_authorized'} and not any(v for k, v in p.items() if k != 'note'))


def t2_prepare():
    r = run([str(PKG / 'prepare_package.py'), '--check'])
    check('prepare_package --check (copies, references, contract 61575f88 + E3 a8bbdc32 reproduction, supplement)',
          r.returncode == 0 and 'PREPARE_OK' in r.stdout, r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:])


def t3_rebinding():
    code = r'''
import sys, json; sys.dont_write_bytecode=True; sys.path.insert(0, '.')
from pathlib import Path
import e2b_common as C
import e2b_collect as W
m = W.collection
ref = json.loads(Path('reference/paper_collection_contract.json').read_text())['contract']
case = {'target': 'model_staging/dflash_qwen3_4b/target', 'tokenizer': 'model_staging/dflash_qwen3_4b/target',
        'draft': 'model_staging/dflash_qwen3_8b/draft', 'source_model': 'model_staging/dflash_qwen3_8b/target'}
paths = m.build_contract.__globals__['artifact_paths'](case, 'T2')
code_rel = sorted(str(p.relative_to(C.ROOT)) for p in paths if 'model_staging' not in str(p))
ref_code = sorted(k.split('/spec_decode/', 1)[1] for k in ref['artifacts'] if 'model_staging' not in k)
rows = m.released_rows('codealpaca')
print(json.dumps(dict(here=str(m.HERE) == str(C.PKG), orig_in_paths=(C.T24 / 'run_pair_collection.py') in paths,
      restored=str(m.HERE) == str(C.PKG), code_artifacts_equal=code_rel == ref_code,
      selected=C.digest([r['id'] for r in rows]) == ref['selected_ids_sha256'], file=m.__file__ == str(C.T24 / 'run_pair_collection.py'))))
'''
    rc, out = snippet(code)
    v = json.loads(out.splitlines()[-1]) if rc == 0 else {}
    check('collect: HERE->package, artifact_paths sees original HERE (paper code pins), 16,384 released ids == paper',
          rc == 0 and all(v.values()), out[-300:] if rc else str(v))
    rc, out = snippet('import sys;sys.path.insert(0,".");import e2b_build_manifest as W, e2b_common as C;'
                      'print(W.builder.HERE==C.PKG, W.builder.BASE==C.BASE)')
    check('build_manifest: HERE->package, BASE stays the original frozen cohort', rc == 0 and out.endswith('True True'), out[-200:])
    rc, out = snippet('import sys,json;sys.path.insert(0,".");import e2b_fit as W, e2b_common as C;f=W.fit_cross;'
                      'ref=json.load(open("reference/paper_fit_reference.json"))["sources"];'
                      'print(f.HERE==C.PKG, f.execution_guard is W.execution_guard, f.source_hashes()==ref, f.main.__globals__["HERE"]==C.PKG)')
    check('fit: fit_cross.HERE->package, guard->package policy, source_hashes == paper sources', rc == 0 and out.endswith('True True True True'), out[-300:])
    code = r'''
import sys, json; sys.path.insert(0, '.')
import e2b_eval_matched as W, e2b_common as C
assert W.harness is None
h = W.load()
ok = [h.HERE == C.PKG, h.checkpoint('T2', 'codealpaca') == C.PKG / 'fits' / C.RUN_ID / 'export/overrides.safetensors',
      h.__file__ == str(C.ORIGINAL_HARNESS), C.sha(h.__file__) == C.ORIGINAL_HARNESS_SHA]
W.select('codealpaca_fresh'); fr = h.rows('codealpaca', 'confirmation'); fw = h.rows('codealpaca', 'warmup')
W.select('codealpaca_original'); orr = h.rows('codealpaca', 'confirmation'); ow = h.rows('codealpaca', 'warmup')
fresh = json.load(open('fresh_matched/data/frozen/codealpaca_confirmation.json'))['rows']
orig = json.load(open(C.BASE / 'data/frozen/codealpaca_confirmation.json'))['rows']
ok += [fr == fresh, orr == orig, fw == ow, len(fw) == 4, h.BASE == C.BASE]
print(ok)
'''
    rc, out = snippet(code)
    check('eval_matched: original harness file, HERE->package, own checkpoint() = refit export, BASE fresh/original, same warmup',
          rc == 0 and out.endswith('[True, True, True, True, True, True, True, True, True]'), out[-300:])
    code = r'''
import sys; sys.path.insert(0, '.')
from types import SimpleNamespace as N
import e2b_eval as W, e2b_common as C, common
a = N(pair='T2', task='code', method='mapped', size='4b', domain=None)
W.COHORT = 'code_fresh'; f = W.resolve_case(a)
W.COHORT = 'code_original'; o = W.resolve_case(a)
base = W._canonical_case(a)
try:
    W.resolve_case(N(pair='T1', task='code', method='mapped', size='4b', domain=None)); refused = False
except RuntimeError:
    refused = True
print([W.canonical.HERE == C.PKG, W.canonical.execution_guard is W.execution_guard, f['eval'] == C.COHORTS['code_fresh']['file'],
       f.get('fresh_cohort') == 'code', o == base, {k: v for k, v in f.items() if k not in ('eval', 'fresh_cohort')} == {k: v for k, v in base.items() if k != 'eval'},
       W.canonical.source_hashes is common.source_hashes, refused])
'''
    rc, out = snippet(code)
    check('eval (canonical): HERE/guard rebound, fresh swaps only eval, original case untouched, T2/code only',
          rc == 0 and out.endswith('[True, True, True, True, True, True, True, True]'), out[-300:])


def t4_guards():
    before = {d: (PKG / d).exists() for d in OUTPUT_DIRS}
    cases = [['e2b_collect.py', '--stage', 'generate', '--preflight'], ['e2b_collect.py', '--stage', 'capture'],
             ['e2b_build_manifest.py', '--for', 'preflight'], ['e2b_fit.py', '--manifest', C.MANIFEST_REL, '--preflight'],
             ['e2b_eval_matched.py', '--cohort', 'codealpaca_fresh', '--method', 'native', '--timing-pass', '0', '--preflight'],
             ['e2b_eval.py', '--cohort', 'code_fresh', '--pair', 'T2', '--task', 'code', '--method', 'native', '--temperature', '0',
              '--timing-pass', '0', '--preflight']]
    ok = True
    for args in cases:
        for slurm in (None, '424242'):
            env = dict(ENV, **({'SLURM_JOB_ID': slurm} if slurm else {}))
            r = run([str(PKG / args[0])] + args[1:], env=env)
            refused = r.returncode != 0 and 'is false in e2b_t2_refit_20261107/execution_policy.json' in r.stderr
            ok &= refused
            if not refused:
                print('   not refused:', args, slurm, r.stderr[-300:])
    after = {d: (PKG / d).exists() for d in OUTPUT_DIRS}
    check('guards: 6 entry points x (with/without Slurm id) refused by the false policy; no output dirs created', ok and before == after)


def load_builder():
    spec = importlib.util.spec_from_file_location('e2b_sim_builder', ROOT / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def t5_bundle():
    b = load_builder()
    base_members = set(b.members([]))
    b.TREES = list(b.TREES) + TREES_ADDITIONS
    members = b.members([C.PKG_REL])
    need = ['experiments/dflash_mse25_20260914/sampling.py', 'experiments/dflash_mse50_20260914/sampling.py']
    check('bundle: sampling modules absent without the TREES additions, present with them',
          not any(n in base_members for n in need) and all(n in members for n in need))
    own = [m for m in members if m.startswith(C.PKG_REL + '/')]
    bad = [m for m in own if re.search(r'/(dist|preflight_pair_collection|pair_collection|fits|preflight|evaluations|preflight_eval|'
                                       r'preflight_evaluations|manifests|runtime_cache|provenance|\.selftest[^/]*)/', m)]
    check('bundle: package members contain no outputs, no dist/ (supplement shipped separately)', not bad and own, f'{len(own)} package files {bad[:3]}')
    big = 'experiments/dflash_matched_domain_20260922/data/frozen/codealpaca_train.json'
    check('bundle: frozen train manifest is NOT carried by the bundle (43 MB > MAX_BYTES) -> supplement tar needed', big not in members)
    with tempfile.TemporaryDirectory(dir=PKG, prefix='.selftest_') as tmp:
        tmp = Path(tmp)
        for m in members:
            (tmp / m).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / m, tmp / m)
        with tarfile.open(PKG / 'dist/e2b_supplement.tar') as t:
            t.extractall(tmp)
        r = subprocess.run([sys.executable, '-c', b.IMPORT_CHECK, C.PKG_REL], cwd=tmp, env=ENV, capture_output=True, text=True, timeout=900)
        check("bundle: builder's own IMPORT_CHECK (incl. e2b_eval.py, e2b_eval_matched.py, e2b_audit_eval.py)", 'IMPORT_CHECK_OK' in r.stdout, r.stderr[-400:])
        lines = (tmp / C.PKG_REL / 'required_files.sha256').read_text().split('\n')
        bad = [l for l in lines if l and C.sha(tmp / l.split('  ', 1)[1]) != l.split('  ', 1)[0]] if all(
            (tmp / l.split('  ', 1)[1]).exists() for l in lines if l) else ['missing files']
        check('bundle+supplement: required_files.sha256 verifies (what every job checks with sha256sum -c)', not bad, str(bad[:3]))
        code = ('import sys,importlib.util;sys.dont_write_bytecode=True\nfrom pathlib import Path\n'
                f'pkg=Path("{C.PKG_REL}").resolve();sys.path.insert(0,str(pkg))\n'
                'for n in ["e2b_collect","e2b_build_manifest","e2b_fit","e2b_eval_matched","e2b_eval","e2b_audit_collection","e2b_audit_fit",'
                '"e2b_fit_receipt","e2b_fetch","e2b_release","e2b_audit_eval","e2b_verify_contracts","e2b_aggregate"]:\n'
                '    s=importlib.util.spec_from_file_location(n,pkg/(n+".py"));m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m)\n'
                'import e2b_common as C\n'
                'assert str(C.ROOT)==str(Path(".").resolve()), C.ROOT\n'
                'for f in ["audit_preflight.py","audit_fit_eval_preflight.py","release_fit_eval_preflight.py"]: C.load_original(C.T24/f,"x_"+f[:-3])\n'
                'C.load_original(C.ROOT/"experiments/dflash_mse25_20260914/sampling.py","x_sampling")\n'
                'assert sys.modules["e2b_collect"].collection.released_rows("codealpaca")\n'
                'h=sys.modules["e2b_eval_matched"].load(); assert C.sha(h.__file__)==C.ORIGINAL_HARNESS_SHA and h.HERE==C.PKG\n'
                'print("E2B_IMPORTS_OK")\n')
        r = subprocess.run([sys.executable, '-c', code], cwd=tmp, env=ENV, capture_output=True, text=True, timeout=900)
        check('bundle: all 13 E2b scripts + reused audit/release/sampling modules import from the bundle tree alone',
              'E2B_IMPORTS_OK' in r.stdout, (r.stdout + r.stderr)[-400:])


def t6_jobs():
    plan = C.read(PKG / 'plan.json'); sched = C.read(PKG / 'schedule.json')
    files = sorted((PKG / 'jobs').glob('*.sbatch'))
    problems = []
    for f in files:
        t = f.read_text()
        gres = re.search(r'--gres=gpu:(\d)', t); cpus = int(re.search(r'--cpus-per-task=(\d+)', t).group(1))
        g = int(gres.group(1)) if gres else 0
        if g == 0 and cpus > 2: problems.append(f'{f.name}: CPU-only job with {cpus} CPUs')
        if g == 2 and not f.stem.startswith('fit'): problems.append(f'{f.name}: 2 GPUs')
        if f.stem in ('fit', 'fit_pf') and g != 2: problems.append(f'{f.name}: fit must use 2 GPUs (WORLD_SIZE == 2)')
        if g and cpus not in (8, 16): problems.append(f'{f.name}: cpus {cpus}')
        for script in re.findall(r'(rebuttal/runs/e2b_t2_refit_20261107/\S+\.py)', t):
            if not (ROOT / script).exists(): problems.append(f'{f.name}: missing {script}')
        if 'sbatch' in t: problems.append(f'{f.name}: nested sbatch')
        if 'sha256sum --quiet -c rebuttal/runs/e2b_t2_refit_20261107/required_files.sha256' not in t: problems.append(f'{f.name}: no required-files check')
    check('jobs: 47 scripts; CPU-only <= 2 CPUs; GPU jobs 1 GPU except the 2-GPU fit; scripts exist; integrity check in every job',
          len(files) == 47 and not problems, str(problems[:4]))
    lanes = sched['eval_full']['lanes']
    matched_in_lane3 = [t for t in lanes[3] if t.startswith('codealpaca')]
    check('jobs: eval lanes <= 4 GPUs; lane 3 canonical only (<= 3 concurrent 16-CPU jobs); 24 full + 8 preflight runs',
          len(lanes) <= 4 and not matched_in_lane3 and sum(map(len, lanes)) == 24 and sum(map(len, sched['eval_preflight']['lanes'])) == 8)
    ok = all(subprocess.run(['bash', '-n', str(p)], capture_output=True).returncode == 0 for p in PKG.glob('submit_*.sh'))
    check('jobs: 6 submit scripts pass bash -n and never run without an explicit invocation', ok and len(list(PKG.glob('submit_*.sh'))) == 6)
    check('plan: 8 cells (4 cohorts x native/mapped), passes 0/1/2 each', len(plan) == 8 and all(p['passes'] == [0, 1, 2] for p in plan))


def synthetic_copy(tmp, full):
    """A fake fetched copy with contracts/rows shaped like the harness outputs (numbers are synthetic)."""
    refit = 'f' * 64
    C.write(tmp / 'validation/T2_codealpaca_fit_receipt.json', dict(passed=True, checkpoint_sha256=refit, informational=dict(
        checkpoint_bit_identical_to_paper=False, first_logged_loss=5.0, final_logged_loss=0.3, paper_first_logged_loss=5.288,
        paper_final_logged_loss=0.27)))
    import e2b_audit_eval as A
    for p in C.read(PKG / 'plan.json'):
        cohort, method = p['cohort'], p['method']
        f = ROOT / C.COHORTS[cohort]['file']
        if p['harness'] == 'matched':
            c = dict(pair='T2', domain='codealpaca', method=method, eval_sha256=C.sha(f), warmup_sha256=C.ORIGINAL_WARMUP_SHA,
                     checkpoint_sha256=refit if method == 'mapped' else None, code_sha256=C.ORIGINAL_HARNESS_SHA)
        else:
            case = dict(pair='T2', eval=C.COHORTS[cohort]['file'], **({'fresh_cohort': 'code'} if cohort == 'code_fresh' else {}))
            c = dict(case=case, method=method, eval_sha=C.sha(f), warmup_sha=C.CANONICAL_WARMUP_SHA, timing_pass=0, temperature=0.0, cap=2048,
                     checkpoint_sha=refit if method == 'mapped' else None)
        ids, prompts = A.expected_prompts(cohort)
        allp = list(prompts)
        for r in ([None] if not full else [0, 1, 2]):
            cc = dict(c, timing_pass=r) if (p['harness'] == 'canonical' and r is not None) else c
            sel = ids if not full else allp
            caps = C.PREFLIGHT_CAPS if not full else [2048] * 128
            secs = 0.05 if method == 'native' else 0.0625
            rows = [dict(id=i, input_ids=prompts[i], output_ids=[7] * min(cap, 10), seconds=secs, cap=cap, finish_reason='stop',
                         acceptance_lengths=[] if cap == 1 else [5, 5]) for i, cap in zip(sel, caps)]
            key = C.digest(cc)
            j = dict(key=key, contract=cc, rows=rows, complete=True, preflight=not full, job_id='0', gpu_name='synthetic')
            if p['harness'] == 'matched':
                out = tmp / ('evaluations' if full else 'preflight_evaluations') / key / f"pass{r if full else 0}.json"
            else:
                out = tmp / ('evaluations' if full else 'preflight_eval') / key / 'part0.json'
            C.write(out, j)


def t7_synthetic():
    with tempfile.TemporaryDirectory(dir=PKG, prefix='.selftest_') as tmp:
        tmp = Path(tmp); pf, full = tmp / 'pf', tmp / 'full'
        synthetic_copy(pf, False); synthetic_copy(full, True)
        r = run([str(PKG / 'e2b_audit_eval.py'), str(pf), '--dry-run', '--out', str(tmp / 'audit.json')])
        check('audit_eval (synthetic preflights shaped like the harness outputs): 8/8 cells pass, no release written in dry run',
              r.returncode == 0 and 'DRY RUN: all cells passed; 16 releases' in r.stdout, (r.stdout + r.stderr)[-400:])
        r = run([str(PKG / 'e2b_audit_eval.py'), str(pf), '--reviewer', 'x', '--note', 'y', '--out', str(tmp / 'audit2.json')])
        check('audit_eval refuses to release without --confirm-zero-unresolved-disagreements', r.returncode != 0 and 'Releases need' in r.stderr)
        r = run([str(PKG / 'e2b_aggregate.py'), str(full), '--out', str(tmp / 'summary.json')])
        s = C.read(tmp / 'summary.json') if (tmp / 'summary.json').exists() else {}
        ok = r.returncode == 0 and len(s.get('cells', {})) == 4 and not s.get('missing') and \
            all(abs(c['x_native'] - 0.8) < 1e-9 and c['mapped_outputs_equal_native'] == '128/128' for c in s['cells'].values()) and \
            s.get('reproduction_verdict') == 'not reproduced'
        check('aggregate (synthetic 24 runs): x_native 0.8 exact, 128/128 equality, R1/R2 bands applied, no missing runs', ok, (r.stdout + r.stderr)[-300:])
        # collection / fit contract diff on synthetic copies built from the paper references
        col = tmp / 'col' / 'preflight_pair_collection/T2/codealpaca' / C.PAPER_COLLECTION_CONTRACT
        C.write(col / 'contract.json', C.read(PKG / 'reference/paper_collection_contract.json')['contract'])
        r = run([str(PKG / 'e2b_verify_contracts.py'), '--stage', 'collection', str(tmp / 'col')])
        check('verify_contracts collection: the reconstructed paper contract verifies as IDENTICAL', r.returncode == 0 and 'IDENTICAL' in r.stdout, r.stdout[-300:])
        changed = C.read(col / 'contract.json'); changed['versions']['vllm'] = '0.29.0'; C.write(col / 'contract.json', changed)
        r = run([str(PKG / 'e2b_verify_contracts.py'), '--stage', 'collection', str(tmp / 'col')])
        check('verify_contracts collection: a changed field (vLLM version) is reported and fails', r.returncode != 0 and 'versions.vllm' in r.stdout)
        m = C.manifest_for(f'{C.NODE_ROOT}/{C.PKG_REL}/pair_collection/T2/codealpaca/{C.PAPER_COLLECTION_CONTRACT}')
        C.write(tmp / 'fit/manifests/T2_matched_codealpaca.json', m)
        C.write(tmp / f'fit/preflight/{C.RUN_ID}/summary.json', dict(contract=C.fit_contract(m)))
        r = run([str(PKG / 'e2b_verify_contracts.py'), '--stage', 'fit', str(tmp / 'fit')])
        check('verify_contracts fit: E2b manifest == paper manifest except the output root; contract formula reproduced',
              r.returncode == 0 and 'IDENTICAL' in r.stdout and C.fit_contract(m) != C.PAPER_FIT_CONTRACT, r.stdout[-300:])
        # eval: paper contracts with ONLY the declared identity changes must verify; any other change must fail
        p1 = C.P1 / 'full_raw/p1_code_pairing_20260925/evaluations'
        nat_m = C.read(next(p1.glob('671dfb4d*/pass0.json')))['contract']; map_m = C.read(next(p1.glob('dab05821*/pass0.json')))['contract']
        map_c = C.read(next((C.P1 / 'full_raw/paper_expansion_20260919/evaluations').glob('e45543828b*/part0.json')))['contract']
        nat_c = C.read(ROOT / 'experiments/paper_expansion_20260919/evaluations/0ea0dcfe5eeef9af1886adde246a72498b91496bba8d6842f32234a4950aebf3/part0.json')['contract']
        vc = tmp / 'vc'
        for cohort in C.COHORTS:
            fresh = cohort.endswith('fresh'); f = ROOT / C.COHORTS[cohort]['file']
            for method in ('native', 'mapped'):
                if C.COHORTS[cohort]['harness'] == 'matched':
                    c = json.loads(json.dumps(nat_m if method == 'native' else map_m)); c.pop('checkpoint')
                    c['code_sha256'] = C.ORIGINAL_HARNESS_SHA
                    if method == 'mapped': c['checkpoint_sha256'] = 'f' * 64
                    if fresh: c['eval_sha256'] = C.sha(f)
                    C.write(vc / f'preflight_evaluations/{cohort}_{method}/pass0.json', dict(contract=c))
                else:
                    c = json.loads(json.dumps(nat_c if method == 'native' else map_c)); c['timing_pass'] = 0
                    if method == 'mapped': c['checkpoint_sha'] = 'f' * 64
                    if fresh: c['case'].update(eval=C.COHORTS[cohort]['file'], fresh_cohort='code'); c['eval_sha'] = C.sha(f)
                    C.write(vc / f'preflight_eval/{cohort}_{method}/part0.json', dict(contract=c))
        r = run([str(PKG / 'e2b_verify_contracts.py'), '--stage', 'eval', str(vc)])
        check('verify_contracts eval: 8 paper-derived contracts with only the declared identity changes verify', r.returncode == 0, r.stdout[-500:])
        x = C.read(vc / 'preflight_evaluations/codealpaca_fresh_native/pass0.json'); x['contract']['cap'] = 1024
        C.write(vc / 'preflight_evaluations/codealpaca_fresh_native/pass0.json', x)
        x = C.read(vc / 'preflight_eval/code_original_mapped/part0.json'); x['contract']['eval_sha'] = '0' * 64
        C.write(vc / 'preflight_eval/code_original_mapped/part0.json', x)
        r = run([str(PKG / 'e2b_verify_contracts.py'), '--stage', 'eval', str(vc)])
        check('verify_contracts eval: a changed cap / changed ORIGINAL-prompt hash are flagged', r.returncode != 0 and
              "UNEXPECTED=['cap']" in r.stdout and "UNEXPECTED=['eval_sha']" in r.stdout, r.stdout[-500:])


def t8_slow():
    code = r'''
import sys, json; sys.dont_write_bytecode=True; sys.path.insert(0, '.')
import e2b_collect as W, e2b_common as C
from transformers import AutoTokenizer
m = W.collection
tok = AutoTokenizer.from_pretrained(str(C.ROOT / 'model_staging/dflash_qwen3_4b/target'), local_files_only=True)
rows = m.released_rows('codealpaca'); bad = 0; prepared = []
for r in rows:
    stored = r['prompt_token_ids_by_family']['qwen']
    bad += m.chat_ids(tok, r['messages'], 'T2') != stored
    prepared.append(dict(id=r['id'], prompt_token_ids=stored))
ranked = sorted(prepared, key=lambda row: len(row['prompt_token_ids']))
idx = [round(i * (len(ranked) - 1) / (len(m.PREFLIGHT_CAPS) - 1)) for i in range(len(m.PREFLIGHT_CAPS))]
sel = {ranked[i]['id']: cap for i, cap in zip(idx, m.PREFLIGHT_CAPS)}
paper = {s['id']: s['cap'] for s in json.load(open('reference/paper_preflight_samples.json'))['samples']}
print(json.dumps(dict(mismatch=bad, n=len(rows), selection_equals_paper=sel == paper)))
'''
    rc, out = snippet(code)
    v = json.loads(out.splitlines()[-1]) if rc == 0 else {}
    check('slow: local Qwen tokenizer reproduces all 16,384 frozen prompt IDs; preflight selection == paper 6 ids/caps',
          rc == 0 and v.get('mismatch') == 0 and v.get('n') == 16384 and v.get('selection_equals_paper'), out[-300:])


def main():
    t1_policy(); t2_prepare(); t3_rebinding(); t4_guards(); t5_bundle(); t6_jobs(); t7_synthetic()
    if '--slow' in sys.argv:
        t8_slow()
    failed = [n for n, ok in RESULTS if not ok]
    print(f'{len(RESULTS) - len(failed)}/{len(RESULTS)} passed' + (f'; FAILED: {failed}' if failed else ''))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
