"""E4 package constants and small helpers (stdlib only; no torch at module level).

E4 = Table 6 baselines retrained with AUF (reviewer aBh8 Q1). Two new arms, each identical to its paper configuration except
for the loss. Everything that defines the pre-registered design lives here (README section 3); changing it after any E4
output exists violates the pre-registration.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
PKG_REL = 'rebuttal/runs/e4_baselines_auf_20261107'
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'                 # node-local scratch of the target node (Amendment 2: node09 =
                                                             # /scratch/node09/yashas.kotre/spec_decode from the login node)
NODE = 'node09'                                              # Amendment 1/2: node08 is busy; models are staged on node09
NODE_MODELS = f'{NODE_ROOT}/model_staging'                   # hash-verified model staging on the node (node_stage_20261106)
NODE_PKG = f'{NODE_ROOT}/{PKG_REL}'
NODE_PARTNER = f'{NODE_PKG}/partner'                         # staged copy of the partner's Table 6 tree (e4_stage.py)
NODE_RUNS = f'{NODE_PKG}/runs'                               # every E4 output directory
DEPLOY = '/home/yashas.kotre/spec_decode/rebuttal/e4'        # jobs/ and submit_*.sh on the Turing login node
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/e4_code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs_e4'
VENV_PY = '/home/yashas.kotre/.venv/bin/python'              # torch 2.13.0+cu129, transformers 5.16.1, peft 0.20.0
LOCK = f'{NODE_ROOT}/.rebuttal-extract.lock'

TASKS = ['gsm8k', 'kicad', 'nanocoder']
TASK_LABEL = {'gsm8k': 'GSM8K', 'kicad': 'KiCad', 'nanocoder': 'NanoCoder'}
SEEDS = [42, 43, 44]
PASS_OF_SEED = {42: 0, 43: 1, 44: 2}   # unadapted timing pass k is the per-seed reference of seed SEEDS[k] (Table 6 structure)

# The two new arms. 'base' is the Table 6 row whose paper configuration is copied unchanged except for the loss.
NEW_ARMS = {
    'sd2ft_auf': dict(base='sd2ft_kl', label='SD$^2$ (steering + drafter fine-tuning), AUF', gpus=2),
    'omnidraft_auf': dict(base='omnidraft_rkl', label='OmniDraft (drafter LoRA r32), AUF', gpus=1),
}
# Controls measured in the same campaign (README 3.4).
CONTROLS = {
    'unadapted': dict(passes=[0, 1, 2]),                     # re-measured: Table 6 references are 7 weeks old, node07, partner env
    'relayspec_auf': dict(base='relayspec_auf'),             # Table 6 RelaySpec checkpoints re-timed (Case A1) or refitted (A2)
}
OPTIONAL_O1 = ['sd2ft_kl', 'omnidraft_rkl']                  # own-loss Table 6 checkpoints re-timed (not run by default)

# Paper configuration of each base arm (sd2_comparison2.md 1.1/1.5/1.6, omnidraft_results.md, Appendix A.1). The E4 arm
# must reproduce every field; only 'loss' changes. audit_runs.py checks the run records against these and against the
# partner's own fit records of the same (task, seed) cell.
PAPER_RECIPE = {
    'sd2ft_kl': dict(
        trainable='SD2 steering (W_hml 19.66M + W_s 24.90M + LayerNorm = 44.57M) + all drafter body parameters (537.43M) = 581.99M',
        # Amendment 2: the 9 SD2-FT KL fit logs (logs_full/<task>_kl_full_seed<seed>.log, 'trainable_params=581996800') give
        # 581,996,800 = steering 44,569,600 + drafter body 537,427,200; the 626.57M of Table 6 counts the steering twice.
        trainable_params=581_996_800, trainable_params_tolerance=0,
        loss='forward KL(p_target || q_drafter), dense over every valid response position, no first-failure truncation',
        optimizer='AdamW, one shared group', betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, lr=2e-5,
        schedule='5% linear warmup + cosine decay', grad_clip=0.5, updates=512, epochs=1, global_batch=8,
        gpus=2, ddp=True, precision='FP32 trainables + BF16 autocast forward', seeds=SEEDS,
        data='4,096 cached target rollouts + 5-tap features per task (fresh, disjoint from earlier splits)'),
    'omnidraft_rkl': dict(
        trainable='LoRA r=32, alpha=32 on q/k/v/o/gate/up/down of all 5 drafter layers',
        trainable_params=9_175_040, trainable_params_tolerance=0,
        loss='reverse KL(q_drafter || p_target) at each of the 15 proposal positions of a block, no loss on the anchor; '
             'p_target from teacher-forcing the target on the saved response',
        optimizer='AdamW', betas=(0.9, 0.999), weight_decay=0.01, lr=1e-4, schedule='constant, no warmup', grad_clip=1.0,
        updates=512, epochs=1, global_batch=8, anchors_per_rollout='<= 32', gpus=1, grad_accumulation=4,
        note='evaluated paper checkpoints were fitted on 1 GPU with 4 accumulation steps (omnidraft_results.md)',
        seeds=SEEDS, data='same 4,096 rollouts per task as the SD2 rows', merge='LoRA merged into the drafter for evaluation'),
    'relayspec_auf': dict(
        trainable='5 per-tap linear maps into the frozen fusion projection', trainable_params=32_768_000,
        trainable_params_tolerance=0, loss='AUF (accept-until-fail, stop-gradient support mask)', weight_decay=0.0,
        lr=1e-4, schedule='5% linear warmup + cosine decay', grad_clip=1.0, updates=512, global_batch=8, gpus=2, seeds=SEEDS),
}
AUF_LOSS = ('AUF exactly as used by the Table 6 RelaySpec+AUF and SD2+AUF (frozen) rows: CE on the target response token, '
            'weighted by the detached strict-prefix support (positions up to and including the first argmax failure), '
            'summed and divided by the support count; numerically equal to experiments/dflash_auf32_20260912/objectives.py '
            '(auf_reference.py proves the equality at G1)')
PAPER_EVAL = dict(prompts_per_task=128, cap=2048, decoding='greedy (T=0)', backend='Transformers BF16, SDPA',
                  concurrency='one serial request per GPU (batch 1)', gpu='one L40S, 8 CPUs', passes_per_checkpoint=1,
                  metric='mean per-request tokens/s; xunadapted = arm TPS / unadapted TPS of the same seed slot; '
                         'HM = harmonic mean over the three tasks of the per-task 3-seed means')

# Resources copied from the partner's historical jobs (data/partner_sacct_20260919_20260927.psv).
RES = {
    'fit2': dict(gpus=2, cpus=16, mem='64G'),    # SD2 fine-tune fits 37482-37490 (2 GPUs, 16 CPUs, 64G)
    'fit1': dict(gpus=1, cpus=8, mem='48G'),     # OmniDraft 1-GPU fits 38206-38215 (1 GPU, 8 CPUs, 48G)
    'eval': dict(gpus=1, cpus=8, mem='32G'),     # OmniDraft/SD2 evaluation jobs (1 GPU, 8 CPUs, 32G)
    'gpu16': dict(gpus=1, cpus=16, mem='128G'),  # Case A2 feature recapture (L1 S1 capture resources)
    'cpu2': dict(gpus=0, cpus=2, mem='16G'),     # staging / audits: <= 2 CPUs and <= 16G so they are not billed a GPU
}

POLICY_KEYS = ['stage_authorized', 'capture_preflight_authorized', 'capture_authorized', 'fit_preflight_authorized',
               'eval_preflight_authorized', 'fit_authorized', 'relayspec_refit_authorized', 'eval_authorized',
               'retime_own_loss_authorized']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, sort_keys=False) + '\n')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def guard(key):
    """Package execution policy + Slurm allocation check; every node entry point calls this first."""
    assert key in POLICY_KEYS, key
    policy = read(PKG / 'execution_policy.json')
    if policy.get(key) is not True:
        raise RuntimeError(f'{key} is not true in {PKG.name}/execution_policy.json; stage not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('E4 node work requires a recorded Slurm allocation')


def require_release(name, need_manual=True):
    """Package-local audited release written by bind_check.py / audit_runs.py (manual_audit set by --approve)."""
    path = PKG / 'validation' / name
    rel = read(path) if path.exists() else {}
    if not rel.get('passed') or (need_manual and not rel.get('manual_audit')):
        raise RuntimeError(f'missing or unapproved release {path}')
    return rel


def verify_pins(base, pins, retries=5):
    """SHA-256 of pinned partner files under `base`. On the node this runs under the extraction lock with retries
    (concurrent re-extraction of the code bundle briefly removes package files; the partner tree is not re-extracted,
    but the same discipline is applied)."""
    bad = {}
    for attempt in range(retries):
        bad = {}
        for rel, want in sorted(pins.items()):
            p = Path(base) / rel
            got = sha(p) if p.is_file() else None
            if got != want:
                bad[rel] = got
        if not bad:
            return {}
        time.sleep(2 + 3 * attempt)
    return bad


def run_dir(stage, arm, task, seed=None, pass_=None, preflight=False):
    """Node output directory of one E4 run (all outputs live under NODE_RUNS)."""
    tag = f'{arm}/{task}' + (f'/s{seed}' if seed is not None else '') + (f'/p{pass_}' if pass_ is not None else '')
    return f"{NODE_RUNS}/{stage}{'_pf' if preflight else ''}/{tag}"
