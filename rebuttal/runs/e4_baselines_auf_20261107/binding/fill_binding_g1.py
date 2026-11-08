#!/usr/bin/env python3
"""G1 (2026-11-07; Amendment 2): write binding/partner_binding.json from the partner's own records. CPU, local; reads the local
copy of the partner tree, intake/partner_inventory.json, data/partner_model_sha256_20261107.txt (read-only Turing hashes),
data/partner_pip_freeze_20261107.txt and rebuttal/runs/node_stage_20261106/expected_model_hashes.json; writes only
binding/partner_binding.json.

  python3 binding/fill_binding_g1.py --tree sources/partner_tree

Every paper argv is parsed from the partner file named in the cell ('paper_argv_source'); where the partner ran an
interactive `srun bash -c` and no script survives, the argv is reconstructed from the run log plus SD2_BASELINE_HANDOFF.md
section 4 and the cell says so ('paper_argv_basis'). E4 changes per cell only: the loss switch (SD2-FT --objective kl->auf;
OmniDraft substitution of `build`), --skip-ar (README D3, ar_disabled_by) and, through path_rebind (Amendment 2), the
locations: outputs into the run folder, checkpoints from the E4 fit folder, features from the E4 capture folder, the 4B
target/drafter from the node's byte-identical model staging, everything else from the untouched staged partner copy.
"""
import argparse
import hashlib
import json
import re
import shlex
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
ROOT = PKG.parents[2]
P = '/home/mukund.hebbar/sd2_baseline'
NODE_MODELS = '/tmp/yashas.kotre/spec_decode/model_staging'
TASKS, SEEDS = ['gsm8k', 'kicad', 'nanocoder'], [42, 43, 44]
N_ROWS = {'train': 4096, 'eval': 128}
REMOTE_RECORD = 'data/partner_model_sha256_20261107.txt'
FREEZE_RECORD = 'data/partner_pip_freeze_20261107.txt'
EXEC_FILES = ['train_auf.py', 'train_omnidraft.py', 'train_relayspec.py', 'build.py', 'steering.py', 'relayspec.py', 'eda.py',
              'omnidraft.py', 'objectives_auf.py', 'objectives_kl.py', 'eval_speedup.py', 'eval_omnidraft.py', 'eval_relayspec.py',
              'extract_features.py']


def R(scope, value, new, role, count=1):
    return dict(scope=scope, value=value, new=new, role=role, count=count)


ROOT_RULE = R('assign:ROOT', 'sd2_baseline', '{PARTNER}', 'root')
R8B = R('assign:ROOT_8B', '/tmp/mukund.hebbar/sd2_8b', '{RUN}/partner_tmp/sd2_8b', 'unused')
PATH_REBIND = dict(
    _comment=('Amendment 2. Rule = one string constant (exact value, scope assign:<NAME> or def:<function>, exact count) -> new '
              'value; placeholders resolved per run by e4_run.mapping_for. Absolute values make pathlib drop the left operand '
              '(ROOT / "{RUN}/results" == "{RUN}/results"). Constants without a rule keep pointing into the untouched staged '
              'copy: data/responses (prompts, rollouts), model_staging/adapters, the AR/unadapted cache read by '
              'load_cached_ar_unadapted (results/<d>_seed<s>_eval.json) and the SD2+AUF frozen steering.pt read by the '
              'unadapted cells (modules/<d>/seed<s>). Roles: write -> {RUN}; unused -> {RUN}/partner_tmp (8B paths, '
              'locations a cell never touches); checkpoint -> {FIT}; input -> {FEATURES}; model -> {MODELS}; root -> {PARTNER}.'),
    common={
        'build.py': [ROOT_RULE, R8B,
                     R('assign:TARGET_HIDDEN_FEATURES', '/tmp/mukund.hebbar/sd2_target_hidden', '{FEATURES}/sd2_target_hidden', 'input'),
                     R('assign:DOMAIN_CFG', '/tmp/mukund.hebbar/sd2_features', '{FEATURES}/sd2_features', 'input', 3),
                     R('assign:DOMAIN_CFG', 'model_staging/dflash_qwen3_4b/draft', '{MODELS}/dflash_qwen3_4b/draft', 'model', 3),
                     R('assign:DOMAIN_CFG', 'model_staging/dflash_qwen3_4b/target', '{MODELS}/dflash_qwen3_4b/target', 'model', 3)],
        'train_auf.py': [R('assign:OUT', 'modules', '{RUN}/modules', 'write'),
                         R('assign:OUT_FULL', '/tmp/mukund.hebbar/sd2_full_ckpts', '{RUN}/sd2_full_ckpts', 'write')],
        'train_relayspec.py': [R('assign:OUT', 'modules_relayspec', '{RUN}/modules_relayspec', 'write')],
        'train_omnidraft.py': [R('assign:OUT', '/tmp/mukund.hebbar/omnidraft_ckpts', '{RUN}/omnidraft_ckpts', 'write'),
                               R('assign:OUT_SUMMARY', 'modules_omnidraft', '{RUN}/modules_omnidraft', 'write')],
        'eval_speedup.py': [ROOT_RULE, R8B,
                            R('assign:OUT_FULL', '/tmp/mukund.hebbar/sd2_full_ckpts', '{RUN}/partner_tmp/sd2_full_ckpts', 'unused'),
                            R('def:main', 'results', '{RUN}/results', 'write')],
        'eval_relayspec.py': [ROOT_RULE, R8B,
                              R('def:main', 'modules_relayspec', '{RUN}/partner_tmp/modules_relayspec', 'unused'),
                              R('def:main', 'results', '{RUN}/results', 'write')],
        'eval_omnidraft.py': [ROOT_RULE,
                              R('assign:CKPTS', '/tmp/mukund.hebbar/omnidraft_ckpts', '{RUN}/partner_tmp/omnidraft_ckpts', 'unused'),
                              R('def:main', 'results', '{RUN}/results', 'write')],
        'extract_features.py': [ROOT_RULE,
                                R('assign:OUT_5TAP', '/tmp/mukund.hebbar/sd2_features', '{RUN}/sd2_features', 'write'),
                                R('assign:OUT_TARGET_HIDDEN', '/tmp/mukund.hebbar/sd2_target_hidden', '{RUN}/sd2_target_hidden', 'write'),
                                R('assign:TARGET_PATH', 'model_staging', '{MODELS}', 'model')]},
    by_cell={
        'eval/sd2ft_auf': {'eval_speedup.py': [R('assign:OUT_FULL', '/tmp/mukund.hebbar/sd2_full_ckpts', '{FIT}/sd2_full_ckpts', 'checkpoint')]},
        'eval/omnidraft_auf': {'eval_omnidraft.py': [R('assign:CKPTS', '/tmp/mukund.hebbar/omnidraft_ckpts', '{FIT}/omnidraft_ckpts', 'checkpoint')]},
        'eval/relayspec_auf': {'eval_relayspec.py': [R('def:main', 'modules_relayspec', '{FIT}/modules_relayspec', 'checkpoint')]}})

RESOLVED = [
    dict(id='G1-1', resolution='path_rebind + e4_partner_exec.py (AST proof per module; refusal if a partner location remains); '
                               'bind_check B8 proves every (stage, arm) rule set on the pinned sources.'),
    dict(id='G1-2', resolution='checkpoints through role-"checkpoint" rules to {FIT} (bind_check B4); result_schema.per_arm with '
                               '{RUN}/{TASK}/{SEED} placeholders and per-arm result keys; per-request TPS = tokens/seconds per row.'),
    dict(id='G1-3', resolution='every write is rebound into {RUN}; e4_run.py snapshots the staged tree and re-hashes the pins after '
                               'every run (a change fails the run); the paper caches stay read-only.'),
    dict(id='G1-4', resolution='capture cells = lists of commands (partner worker layout; KiCad one worker) + bounded '
                               'preflight_commands (<= 4 rows per split); audit_runs A5 checks rows, widths and group_id order.'),
    dict(id='G1-5', resolution='lead: keep eval_speedup.py --objective auf --skip-ar for the unadapted cells; +~1.2 GPU-h recorded.'),
    dict(id='G1-6', resolution='lead: substitution of `build` accepted; the "RKL" summary label is cosmetic (the run contract and the '
                               'E4_PARTNER_EXEC stderr line record the loss). The absolute --tag is no longer needed: with the '
                               'rebinding the OmniDraft argv equals the paper argv.'),
    dict(id='G1-7', resolution='common_e4.PAPER_RECIPE sd2ft_kl trainable_params = 581,996,800 (logs); Table 6 text left to the user.'),
    dict(id='G1-8', resolution='b5_waivers (lead decision 2026-11-07).'),
    dict(id='G1-9', resolution='stage_excludes .venv/ and model_staging/dflash_qwen3_4b/ (node copies are byte-identical, model_pins); '
                               'adapters and SD2+AUF frozen checkpoints pinned by the read-only Turing hashes (remote_pins).'),
]


def cmd_after(text, script):
    """(launcher tokens, argv with the script as an absolute path) of the first non-comment line that runs `script`."""
    for line in text.splitlines():
        if script in line and not line.strip().startswith('#'):
            m = re.search(r'((?:torchrun|python3)\s[^"\n]*?' + re.escape(script) + r'[^"\n]*)', line)
            toks = [t for t in shlex.split(m.group(1)) if t != '\\']
            i = next(k for k, t in enumerate(toks) if t.endswith(script))
            return toks[:i], [f'{P}/{script}'] + toks[i + 1:]
    raise ValueError(f'{script} not found')


def sub(argv, **kw):
    return [re.sub(r'\$\{(\w+)\}', lambda m: str(kw[m.group(1)]), a) for a in argv]


def to_e4(argv):
    return [a.replace(P, '{PARTNER}') for a in argv]


def records(path):
    out = {}
    for line in (PKG / path).read_text().splitlines():
        if line and not line.startswith('#'):
            h, f = line.split(None, 1)
            out[f.strip()] = h
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tree', required=True); a = ap.parse_args()
    T = Path(a.tree)
    inv = {f['path']: f['sha256'] for f in json.loads((PKG / 'intake/partner_inventory.json').read_text())['files'] if f.get('sha256')}
    remote = records(REMOTE_RECORD)
    pins, rpins, cells = {}, {}, {'fit': {}, 'eval': {}, 'capture': {}}

    def pin(*paths):
        for p in paths:
            if p in inv:
                pins[p] = inv[p]
            elif p in remote:
                rpins[p] = remote[p]
            else:
                raise KeyError(f'{p} hashed neither by intake nor on Turing')

    def put(stage, arm, d, key, **c):
        for k in ('paper_record', 'paper_argv_source'):
            for p in ([c[k]] if isinstance(c.get(k), str) else c.get(k, []) or []):
                pin(p)
        node = cells[stage] if stage == 'capture' else cells[stage].setdefault(arm, {})   # template: capture cells keyed by task
        node.setdefault(d, {})[str(key)] = c

    pin(*EXEC_FILES)
    pin(*sorted(p for p in inv if p.startswith('SpecForge/specforge/') and p.endswith('.py')), 'SpecForge/pyproject.toml')
    pin(*[f'data/{k}/{d}_{s}.json' for k in ('responses', 'splits') for d in TASKS for s in ('train', 'eval')],
        'data/splits/manifest.json', 'data/splits/prepare_splits.log')
    pin(*[f'results/{d}_seed{s}_eval.json' for d in TASKS for s in SEEDS])   # AR/unadapted cache read by eval_omnidraft/eval_relayspec
    pin(*sorted(p for p in remote if p.startswith('model_staging/adapters/')))   # staged with the tree, read by the target builders
    pin(*[f'modules/{d}/seed{s}/steering.pt' for d in TASKS for s in SEEDS])   # SD2+AUF frozen, re-timed inside the unadapted cells

    # node model staging: the 4B target/drafter files the partner code reads; must be byte-identical to the partner's copies
    exp = json.loads((ROOT / 'rebuttal/runs/node_stage_20261106/expected_model_hashes.json').read_text())
    model_pins, identity = {}, {}
    for rel, h in sorted(exp.items()):
        if rel.startswith('dflash_qwen3_4b/'):
            partner = remote.get(f'model_staging/{rel}')
            assert partner == h, (rel, partner, h)
            model_pins[f'{NODE_MODELS}/{rel}'] = h
            identity[rel] = 'identical'
    used = {'dflash_qwen3_4b/draft/config.json', 'dflash_qwen3_4b/draft/model.safetensors'}
    assert used <= set(identity)

    two = ['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2']
    one = ['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=1']
    pre, fit_tpl = cmd_after((T / 'launch_full_grid.sh').read_text(), 'train_auf.py')
    ev_tpl = cmd_after((T / 'launch_eval_grid.sh').read_text(), 'eval_speedup.py')[1]
    i = 0
    for d in TASKS:
        for s in SEEDS:
            pa = sub(fit_tpl, domain=d, seed=s)
            e4 = to_e4(pa); e4[e4.index('--objective') + 1] = 'auf'
            put('fit', 'sd2ft_auf', d, s, paper_record=f'logs_full/{d}_kl_full_seed{s}.log', paper_argv_source='launch_full_grid.sh',
                paper_argv_basis='copied from launch_full_grid.sh (srun ... torchrun, cwd ~/sd2_baseline); log = sacct job of this cell',
                paper_launcher=sub(pre, port=29800 + i), paper_argv=pa, launcher=two, argv=e4)
            i += 1
            rerun = (d, s) == ('gsm8k', 44)
            pa = sub(ev_tpl, domain=d, seed=s) + (['--no-cache'] if rerun else [])
            e4 = to_e4(pa); e4[e4.index('--objective') + 1] = 'auf'; e4 += ['--skip-ar']
            put('eval', 'sd2ft_auf', d, s, paper_record=f'results/{d}_seed{s}_kl_full_eval.json',
                paper_argv_source=['launch_eval_grid.sh', f'logs_full/eval_{d}_kl_full_seed{s}{"_rerun" if rerun else ""}.log'],
                paper_argv_basis=('Table 6 uses the cache-free re-run (handoff 6): log shows AR + unadapted re-run in-process -> '
                                  '--no-cache inferred; otherwise launch_eval_grid.sh') if rerun else 'copied from launch_eval_grid.sh',
                paper_argv=pa, argv=e4,
                note='checkpoint: {FIT}/sd2_full_ckpts/<d>/seed<s>_full (rebinding of OUT_FULL). --objective auf selects seed<s>_full '
                     'AND disables the AR/unadapted cache (eval_speedup.main), so the unadapted drafter is re-timed in-process '
                     'before the arm (recorded as secondary "unadapted").')
    for d in TASKS:
        for s in SEEDS:
            job = f'logs_omnidraft/job_fit_{d}_s{s}_1gpu.sh'
            pre, pa = cmd_after((T / job).read_text(), 'train_omnidraft.py')
            put('fit', 'omnidraft_auf', d, s, paper_record=f'modules_omnidraft/{d}/seed{s}/summary.json',
                paper_argv_source=[job, f'logs_omnidraft/fit_{d}_s{s}.log', 'logs_omnidraft/grid_jobs.txt'],
                paper_argv_basis='copied from the 1-GPU job script (jobs 38206-38215; world_size 1, gradient_accumulation 4 in summary.json)',
                paper_launcher=pre, paper_argv=pa, launcher=one, argv=to_e4(pa))
            job = f'logs_omnidraft/eval8/job_{d}_s{s}.sh'
            pa = cmd_after((T / job).read_text(), 'eval_omnidraft.py')[1]
            put('eval', 'omnidraft_auf', d, s, paper_record=f'results/omnidraft_{d}_seed{s}_eval.json',
                paper_argv_source=[job, f'logs_omnidraft/eval8/eval_{d}_s{s}.log', 'logs_omnidraft/eval8/jobs.txt'],
                paper_argv_basis='copied from the eval8 job script (jobs 38311-38321, 8 CPUs)', paper_argv=pa, argv=to_e4(pa),
                note='checkpoint: {FIT}/omnidraft_ckpts/<d>/seed<s>/lora.pt (rebinding of CKPTS); AR/unadapted reused from the '
                     'staged paper cache, as in the paper cell.')
    for d in TASKS:
        for s in SEEDS:
            log = f'logs_relayspec_kicad_s{s}.log' if d == 'kicad' else f'logs_train_rs_{d}_s{s}.log'
            pa = [f'{P}/train_relayspec.py', '--domain', d, '--seed', str(s), '--lr', '1e-4']
            put('fit', 'relayspec_auf', d, s, paper_record=f'modules_relayspec/{d}/seed{s}/summary.json', paper_argv_source=[log],
                paper_argv_basis='interactive srun, no script survives: reconstructed from the log line "domain=... seed=... lr=0.0001" '
                                 'and SD2_BASELINE_HANDOFF.md 4 (torchrun --nproc_per_node=2 train_relayspec.py --domain d --seed s --lr 1e-4)',
                paper_launcher=['torchrun', '--nproc_per_node=2'], paper_argv=pa, launcher=two, argv=to_e4(pa))
            log = f'logs_evalrs_kicad_s{s}.log' if d == 'kicad' else f'logs_eval_rs_{d}_s{s}.log'
            pa = [f'{P}/eval_relayspec.py', '--domain', d, '--seed', str(s)]
            put('eval', 'relayspec_auf', d, s, paper_record=f'results/relayspec_{d}_seed{s}_eval.json', paper_argv_source=[log],
                paper_argv_basis='interactive srun: reconstructed from the log (AR re-run where the cache lacked it -> no --skip-ar) '
                                 'and handoff 4', paper_argv=pa, argv=to_e4(pa) + ['--skip-ar'],
                note='checkpoint: {FIT}/modules_relayspec/<d>/seed<s>/maps.pt (A2 refit, rebinding in eval_relayspec.main).')
            k = SEEDS.index(s)
            log = [f'logs_eval_auf_{d}_s{s}.log'] if d != 'kicad' else []
            ar = s == 42 and d != 'kicad'
            pa = [f'{P}/eval_speedup.py', '--domain', d, '--objective', 'auf', '--seed', str(s)] + ([] if ar else ['--skip-ar'])
            put('eval', 'unadapted', d, k, paper_record=f'results/{d}_seed{s}_eval.json', paper_argv_source=log,
                paper_argv_basis=('Table 6 per-seed unadapted reference = the "unadapted" block of the SD2+AUF (frozen) evaluation of '
                                  f'seed {s}; argv from the log + handoff 4 ({"AR ran" if ar else "no AR in the record -> --skip-ar"})'
                                  + ('; KiCad: no log survives, record only' if d == 'kicad' else '')),
                paper_argv=pa, argv=to_e4(pa) + ([] if not ar else ['--skip-ar']),
                note='the partner harness that produced the reference (lead decision, Amendment 2): also re-times the SD2+AUF frozen '
                     'checkpoint modules/<d>/seed<s>/steering.pt from the staged copy (remote-pinned), recorded as secondary.')
    for d in TASKS:
        w = 1 if d == 'kicad' else 4
        full = [[f'{P}/extract_features.py', '--domain', d, '--split', sp, '--worker', str(k), '--workers', str(w)]
                for sp in ('train', 'eval') for k in range(w)]
        pf = [[f'{P}/extract_features.py', '--domain', d, '--split', sp, '--worker', '0', '--workers', str(N_ROWS[sp] // 4)]
              for sp in ('train', 'eval')]
        logs = [f'logs_feat_{d}_{sp}_w{k}.log' for sp in ('train', 'eval') for k in range(4)]
        put('capture', 'capture', d, 'all', paper_record=logs[0], paper_argv_source=logs,
            paper_argv_basis=('logs: 4 workers per split, 5-tap + target-hidden twin, train shards 64 rows' if d != 'kicad' else
                              'logs_feat_kicad_* are --target-hidden-only (4 workers); the KiCad 5-tap cache the fits read came from an '
                              'earlier single-process extraction (build.py build_target_hidden_index docstring), no log/argv survives: '
                              'the paper commands are reconstructed as one worker per split, which reproduces its item order '
                              '(load_feature_shards sorts shard files; target-hidden is indexed by group_id).'),
            paper_commands=full, commands=[to_e4(x) for x in full], preflight_commands=[to_e4(x) for x in pf],
            note='all commands run in one job, in order; the eval split feeds --val-every of the SD2-FT fits. Preflight: worker 0 of '
                 f'{N_ROWS["train"] // 4} / {N_ROWS["eval"] // 4} workers = 4 rows per split.')
    freeze = (PKG / FREEZE_RECORD).read_bytes()
    b = dict(
        _comment='G1 binding (2026-11-07, Amendment 2), written by binding/fill_binding_g1.py from the partner records (paths relative '
                 'to the share). Approval: bind_check.py --approve by the lead only.',
        case='A2',
        case_reason=('Rollouts and held-out prompts exist: data/responses/{gsm8k,kicad,nanocoder}_train.json = 4,096 rows each and '
                     '_eval.json = 128 rows each (pinned; GSM8K/NanoCoder split hashes in data/splits/manifest.json). The 5-tap and '
                     'target-hidden feature caches are lost (were /tmp/mukund.hebbar/sd2_features and sd2_target_hidden on node07; '
                     '/scratch/node07/mukund.hebbar holds no SD2 material, checked 2026-11-07; data/features/ is empty). Also lost: the '
                     'SD2-FT KL checkpoints (/tmp/mukund.hebbar/sd2_full_ckpts) and the OmniDraft lora.pt files (/tmp/mukund.hebbar/'
                     'omnidraft_ckpts; modules_omnidraft/ on Turing holds only summary.json). Surviving: RelaySpec maps.pt x9 '
                     '(modules_relayspec/), SD2+AUF frozen steering.pt x9 (modules/). Trainers, evaluators and capture code are present. '
                     'Rule 3.2 -> A2: recapture with extract_features.py, refit RelaySpec (9) on the recaptured data. O1 is impossible '
                     '(own-loss SD2-FT and OmniDraft checkpoints lost).'),
        share_path=P,
        share_note='group-readable (ug2k24_cse), read-only for yashas.kotre; e4_stage.py only reads it (rsync from the share).',
        stage_excludes=['.venv/', 'model_staging/dflash_qwen3_4b/'],
        stage_excludes_note=('.venv: the partner env is used in place (python below). model_staging/dflash_qwen3_4b: the 12 target/'
                             'drafter files the partner code reads are byte-identical to the node09 model staging (sha256 vs '
                             'node_stage_20261106/expected_model_hashes.json, read-only Turing hashes in ' + REMOTE_RECORD + '); '
                             'the runs read the node copies through path_rebind (role model).'),
        path_map={P: '{PARTNER}'},
        python=f'{P}/.venv/bin/python',
        python_reason=('Partner env, read-only (lead decision): CPython 3.12.13 (uv), torch 2.13.0+cu129, transformers 5.16.1, '
                       'peft 0.20.0, safetensors 0.8.0, accelerate 1.15.0, numpy 2.5.3, specforge 0.2.0 editable '
                       '(-> /home/mukund.hebbar/sd2_baseline/SpecForge; build.py puts ROOT/SpecForge, i.e. the staged copy, first on '
                       'sys.path). PYTHONDONTWRITEBYTECODE=1. e4_stage.py re-runs pip freeze on the node and requires the same hash.'),
        python_freeze_record=FREEZE_RECORD,
        python_freeze_sha256=hashlib.sha256(freeze).hexdigest(),
        env={'PYTHONPATH': '{PARTNER}/SpecForge:{PARTNER}', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
             'HF_HOME': '{NODE_RUNS}/hf_home'},
        env_note='partner runs: PYTHONPATH=SpecForge:. (cwd ~/sd2_baseline), HF_HOME=/tmp/mukund.hebbar/hf_home (partner location; '
                 'replaced by an E4 folder).',
        pins=dict(sorted(pins.items())),
        remote_pins=dict(sorted(rpins.items())),
        remote_pins_record=REMOTE_RECORD,
        model_pins=model_pins,
        model_identity=identity,
        exec_files=EXEC_FILES,
        path_rebind=PATH_REBIND,
        auf_function=dict(file='objectives_auf.py', name='_dflash_objective_chunk_terms', sha256_of_file=inv['objectives_auf.py'],
                          configured_by='build.build(objective="auf") -> objectives_auf.configure(wrapper, "auf"); used by '
                                        'train_relayspec.py (Table 6 RelaySpec) and train_auf.py --objective auf (SD2+AUF frozen)'),
        auf_adapter='binding/auf_adapter.py',
        loss_switch={
            'sd2ft_auf': dict(mode='option', option='--objective', paper_value='kl', e4_value='auf',
                              note='train_auf.py --objective {auf,kl}; auf = the value of the Table 6 SD2+AUF (frozen) runs'),
            'omnidraft_auf': dict(mode='substitution', trainer_file='train_omnidraft.py', target='build',
                                  replacement_module='binding.auf_trainer_adapter', replacement_name='build_auf',
                                  note='train_omnidraft.py --objective accepts only {rkl, kl}; the loss is chosen by build(objective=...). '
                                       'The one load of `build` in main() is rebound to binding/auf_trainer_adapter.build_auf, which '
                                       'calls the partner build() with objective="auf" (accepted by the lead, Amendment 2). The '
                                       'summary.json label "RKL" (a.objective.upper()) is cosmetic; the executed loss is recorded in '
                                       'run_contract.json (loss_switch) and the E4_PARTNER_EXEC line of stderr.log.')},
        allowed_changes={'sd2ft_auf': ['--objective', '--skip-ar'], 'omnidraft_auf': [], 'relayspec_auf': ['--skip-ar'],
                         'unadapted': ['--skip-ar'], 'sd2ft_kl': [], 'omnidraft_rkl': []},
        output_options=[],
        checkpoint_options=[],
        output_note='The partner CLIs have no location options except OmniDraft --tag (not used): every location is set by '
                    'path_rebind, so the OmniDraft and RelaySpec argv equal the paper argv.',
        ar_disabled_by=('--skip-ar: skips run_ar() only (eval_speedup.py, eval_relayspec.py, eval_omnidraft.py); unadapted and arm '
                        'timing loops unchanged. Paper: OmniDraft evals already used it; SD2+AUF frozen seeds 43/44 used it; '
                        'SD2-FT KL and RelaySpec seeds 43/44 and all KiCad cells re-ran AR (~6,460 s per KiCad job).'),
        preflight_overrides={'fit': {'--max-steps': '2'}, 'eval': {'--limit': '8'}, 'capture': {}},
        preflight_note='capture: cells.capture.<task>.all.preflight_commands (bind_check B6 checks they are bounded copies).',
        b5_waivers=[dict(stage='eval', arm='sd2ft_auf', task='gsm8k', seeds=[44], options=['--no-cache'],
                         note='Lead decision 2026-11-07: the Table 6 SD2-FT KL GSM8K seed-44 cell is the cache-free re-run (only the '
                              'paper reference). The E4 AUF evaluation is fresh; with --objective auf the cache is off for every seed.')],
        cells=cells,
        result_schema=dict(
            fit_keys=dict(steps='optimizer_steps', final_loss='history[0].mean_batch_loss', trainable_params='trainable_parameters',
                          lr='lr', grad_clip='grad_clip', weight_decay='weight_decay', seed='seed', objective='objective'),
            eval_keys=dict(per_request_tps='<arm>.rows[i].tokens / <arm>.rows[i].seconds', tps_mean='<arm>.tokens_per_second',
                           tau='<arm>.tau', n_prompts='len(<arm>.rows)', prompt_sha256=None, cap=None, output_tokens='<arm>.total_tokens'),
            per_arm={
                'sd2ft_auf': dict(fit_summary='{RUN}/sd2_full_ckpts/{TASK}/seed{SEED}_full/summary.json',
                                  checkpoint_files=['steering.pt', 'drafter.pt'], unrecorded_keys=['weight_decay'],
                                  eval_result='{RUN}/results/{TASK}_seed{SEED}_full_eval.json', arm_key='sd2_steered_full',
                                  secondary_keys=['unadapted']),
                'omnidraft_auf': dict(fit_summary='{RUN}/omnidraft_ckpts/{TASK}/seed{SEED}/summary.json', checkpoint_files=['lora.pt'],
                                      unrecorded_keys=[], eval_result='{RUN}/results/omnidraft_{TASK}_seed{SEED}_eval.json',
                                      arm_key='omnidraft'),
                'relayspec_auf': dict(fit_summary='{RUN}/modules_relayspec/{TASK}/seed{SEED}/summary.json', checkpoint_files=['maps.pt'],
                                      unrecorded_keys=['grad_clip', 'weight_decay'],
                                      eval_result='{RUN}/results/relayspec_{TASK}_seed{SEED}_eval.json', arm_key='relayspec'),
                'unadapted': dict(eval_result='{RUN}/results/{TASK}_seed{SEED}_eval.json', arm_key='unadapted',
                                  secondary_keys=['sd2_steered'])},
            notes='train_auf.py hard-codes weight_decay=0 and train_relayspec.py clip 1 / wd 0 without writing them (pinned source); '
                  'eval_speedup.py writes no cap (EVAL_CAP constant 2048, pinned) and no prompt hash (prompts pinned).'),
        g1_issue_resolution=RESOLVED,
    )
    out = PKG / 'binding/partner_binding.json'
    out.write_text(json.dumps(b, indent=1) + '\n')
    n = sum(len(x) for st, v in cells.items() for arm in v.values() for x in (arm.values() if st != 'capture' else [arm]))
    print(f'wrote {out.relative_to(PKG)}: {len(pins)} pins, {len(rpins)} remote pins, {len(model_pins)} model pins, {n} cells')


if __name__ == '__main__':
    main()
