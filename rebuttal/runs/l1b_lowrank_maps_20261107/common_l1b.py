"""L1b package constants and helpers (no torch import at module level).

Single source of truth for the pre-registered design (README.md section 2). Changing this file after any L1b output
exists violates the pre-registration. L1b reuses, read-only and from their own folders:
  L1  rebuttal/runs/l1_lora_sweep_20261107   fit wrapper (LR parameterization of the paper's fit_lora.py), S1 data and
                                             manifests, dev split, evaluation wrapper/templates, selection rule,
                                             export-audit rule (Amendment A2), test results (stage-2 endpoints)
  L45 rebuttal/runs/l45_maps_vs_lora_20261107  small-data rule (N/8 updates, nested prefix manifests of L1 subset 43)
                                             and its L4 results (stage-2 maps_full/body_r128 curves)
Their SHA-256 are pinned below and checked before every use (locally and on node08 under the extraction lock).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # never leave .pyc files in L1/L45's folders or in the historical experiment folders

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
PKG_REL = 'rebuttal/runs/l1b_lowrank_maps_20261107'
L1_REL = 'rebuttal/runs/l1_lora_sweep_20261107'
L45_REL = 'rebuttal/runs/l45_maps_vs_lora_20261107'
L1 = ROOT / L1_REL
L45 = ROOT / L45_REL
X = ROOT / 'experiments/paper_expansion_20260919'
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'
LOCK = f'{NODE_ROOT}/.rebuttal-extract.lock'
PCA_ROOT = PKG / 's1/pca_root'           # widened PCA bases (stage 1, maps_r384/768); written by l1b_pca.py on node08

DOMAINS = ['math', 'kicad', 'nanocoder']
NAMES = {'math': 'GSM8K', 'kicad': 'KiCad', 'nanocoder': 'NanoCoder'}
LRS = {'3e-5': 3e-5, '1e-4': 1e-4, '3e-4': 3e-4, '1e-3': 1e-3}   # = L1 common_l1.LRS (checked in l1b_tests.py)
PAPER_LR = '1e-4'
PREFLIGHT_LR = '1e-3'            # L1/L45 fit preflights run at the top of the grid
SWEEP_SUBSET, FINAL_SUBSET = 43, 44
TIE_BAND = 0.02                  # = L1 TIE_BAND (selection rule is L1's select_lr.choose, imported unchanged)

# ---------------------------------------------------------------- stage 1 arms (README 2.1)
PER_RANK = 25_600                # 5 streams x (A: r x 2560 + B: 2560 x r)
DELTA_RANKS = [180, 384, 768]    # correction maps W_i = I + 2 B_i A_i
PCA_RANKS = [384, 768]           # factorized maps W_i = B_i A_i (paper's rank-r map kind, PCA init)
PCA_TOPK = max(PCA_RANKS)        # columns kept by the widened PCA (paper pca.py keeps 128)
DELTA_KINDS = [f'mapsdelta_r{r}' for r in DELTA_RANKS]
PCA_KINDS = [f'maps_r{r}' for r in PCA_RANKS]
S1_KINDS = PCA_KINDS   # Amendment A1 (2026-11-07, user): correction maps (DELTA_KINDS) moved to Phase 2; was DELTA_KINDS + PCA_KINDS
IDENTITY_KIND = 'maps_full'      # preflight only: the L1b wrapper must reproduce L1's maps_full preflight exactly
BODY_PER_RANK = 286_720          # = L1 common_l1.BODY_PER_RANK
KIND_PARAMS = {**{k: PER_RANK * int(k.rsplit('_r', 1)[1]) for k in S1_KINDS},
               'maps_full': 32_768_000, 'body_r16': 16 * BODY_PER_RANK, 'body_r64': 64 * BODY_PER_RANK}
LORA_REF = {'mapsdelta_r180': 'body_r16 (4,587,520)', 'mapsdelta_r384': '1/2 body_r64 (9,175,040)',
            'mapsdelta_r768': '1/2 body_r128 (18,350,080)', 'maps_r384': '1/2 body_r64', 'maps_r768': '1/2 body_r128'}
TEST_PASSES = [0]                # L1 convention for every arm other than maps_full (placement table)
NATIVE_TEST_PASSES = [0, 1, 2]   # fresh same-campaign native (L1 README 2.5/D6)

# ---------------------------------------------------------------- stage 2 (efficiency frontier, README 2.6)
S2_KINDS = ['mapsdelta_r180', 'mapsdelta_r384', 'body_r16', 'body_r64']
S2_SIZES = {'mapsdelta_r180': [16, 128, 512, 2048], 'mapsdelta_r384': [128, 512, 2048],
            'body_r16': [128, 512, 2048], 'body_r64': [128, 512, 2048]}
S2_CELLS = [(d, k, n) for k in S2_KINDS for d in DOMAINS for n in S2_SIZES[k]]
S2_PREFLIGHTS = [(d, k, 2048) for k in S2_KINDS for d in DOMAINS] + [('math', 'mapsdelta_r180', 16)]
FULL = 4096
# default-LR readout (README 2.7): L1's subset-43 sweep fits at the paper's LR 1e-4, evaluated on the test prompts
REF_CELLS = [(d, 'body_r128') for d in DOMAINS] + [(d, 'body_r64') for d in DOMAINS] + [('kicad', 'maps_full')]
# pre-registered stage-2 targets: L1 test x native (mean over subsets 43/44; results.md of L1)
TARGETS = {'body_r128': {'math': 1.358, 'kicad': 2.441, 'nanocoder': 1.108, 'hm': 1.464},
           'body_r64': {'math': 1.392, 'kicad': 2.286, 'nanocoder': 1.079, 'hm': 1.441}}
REACH = 0.98

# ---------------------------------------------------------------- reused files (unchanged), pinned
L1_NODE = {   # read on node08 by the L1b jobs (present there from L1's own bundle; never shipped in ours)
    'l1_fit.py': '717e9544039fe5f2f8a86f3b3da86df70a57fc822cf112a4847c6177f86558d6',
    'common_l1.py': '993ecaee619d0c7f212f287f431797d90fd76bb88f776e31cfdce52ce358405e',
    'pinned.py': 'bd71442bea7db5e4c12932c8d26c5e7875fb19a0a23a7a58edbd073580529c5d',
    'export_index.py': '534b3998cc78d5b76e764418ca3e5167f84121c9fe4cc68ac7a21dddcacf59cf',   # Amendment A2 rule
    'l1_eval.py': '6cce7165ca459fbc050b75ec4706c528fbdce6fb33b6e9ce94637e7a96f3c006',
    'data/dev/math_dev.json': '8ce8babc4c06749b71820826716fb8fb6658e9976fdbf375d7c200a924cc75b2',
    'data/dev/kicad_dev.json': '4b7f80bc6308747818822814223b84d6d531ad24e5eed39879ed4cab5c5e29c7',
    'data/dev/nanocoder_dev.json': '682ffb265f1d098b8aaf0d1bae7d6c6a00f6711da09c7b8d759f71c58fbbf9cd',
    'validation/pca_sha256.json': '9e0a5700d925755c2b9615574675a2857e9b62432b51014e8beceec0d6dad7ab',
}
L1_LOCAL = {  # read by the local audits only
    'audit_fits.py': '74b08418dead13c820b2dc2aed1602c4d1e01b1995d48b06652d42dd14889fa8',
    'audit_evals.py': 'f8eacbd56fa82a293d221b258e530451dc36988c7f646197bd14ec81ff5b9af8',
    'select_lr.py': '3645d0aa6885935be885654ef5466ca35e220bc7b2d2e11fe6920f4e14ab4e34',
    'verify_contracts.py': '3ceac3a29d4da75c349817e0b7f1b08c7a24b0056ba7736b11c9e4650f8284dc',
    'validation/eval_templates.json': '9b958de5d36d4678c96884503a4eefe66e90b189a63e8a99a4a0d5ef29bcc788',
    'validation/s1_receipt.json': 'c20b913d5e33525ee85a23c7a4dd5065ca032fb74d7d586442ae79656563261b',
    'validation/dev_plan.json': 'f92925a0a707808f18a2ccdbcf18085867ca431c1820462821628585b6cb64f5',
    'validation/test_plan.json': 'eaf901bf5a3d547caf58a5109bdae91bfded677e3a885245b4aeb456d31b955d',
    'data/dev/dev_provenance.json': '7b1f2c3fa263ba9a7cbdaae441bb58d80dbd51dc9a79340cf2a186c6a0dead2e',
    'data/reference/paper_fit_contracts.json': '673e19837eeea260e0a1b5fa8214cf6dbaa7a98992ea1497038aa2e4c330b49d',
    'audit/fit_preflight_audit.json': '53cd04d0788626da03521fbbfa6646046efd3daa9718f8b973455aae77ecf32b',
    'selection.json': 'de216138bdfb94b2b7129e180375de0931063a080536bb36ed84913ee031abde',
    'results.json': 'e9cc260516bd516f67efb328450628eb45cfd6de5aa1694695000f8a2d2e9550',
}
L45_NODE = {  # read on node08 by the stage-2 fits
    'l4_fit.py': '9ac341cc68bb429dc61c71ad4605391b8bb7cc07ace2ccae75588b0b55fd82bd',
    'common_l45.py': 'd09b11842f47f6ad5673e2499639f5d7e768edb9e316600a0119eff46f0b1437',
    'data/manifest_index.json': '9d36e7e9dae6b26d64b64209f0e2e4a4077763f9a3cf6950a132924b2ef2088e',
    **{f'manifests/4b_{d}_subset43_n{n}.json': h for (d, n), h in {
        ('kicad', 128): 'ccab87201edab36e6247a34cc25202633bfddaccfc8dda9edf4d542126530a18',
        ('kicad', 16): '009f455f61c381af93d71c7a4a203fad75c3daf77c8f8455b40b9d2244fa81c6',
        ('kicad', 2048): '4a0868e335913e70a36dfea30c883885b9920838c3f4ae7ac3f5067e0676fe39',
        ('kicad', 512): 'bea0ccc509005685505aa9cb9e4b04a30aa5f3c109096991108c7ce707a70d23',
        ('math', 128): '5e72834c131de8d7faf452c02d3b57a817afcd642a318ecff16c6ddb795ba4ba',
        ('math', 16): '6386eff061143e50a9f2ad56e00ae75a0be64c6c91f31050e577d487430448de',
        ('math', 2048): '47192c27d5dc9ede3011a144374db940e2488cfe87973eea78a829a8d804c46b',
        ('math', 512): '5f2189e218a203228ce2e97b136b7bb35ea20e06510f96ffc9340dba4eed61ec',
        ('nanocoder', 128): 'd0003cb2ff2c7e1d08e6c20ea8576a0f34b1967e031bbb4edd0d0c5cba8b51b1',
        ('nanocoder', 16): '2621eb1c077a8457ae5b211c37a4b342b44e36d1067618c26361ecf737fa5aca',
        ('nanocoder', 2048): '8675fcada5d56024adc39526f09228176d7f3da58e2ca1784cf7d9a689e07a75',
        ('nanocoder', 512): '0abe955f3a5b4962729657ffe0e2cda1ff87ea85c0b5afccd84f12e477fbd2f7'}.items()},
}
L45_LOCAL = {
    'audit_fits.py': '79feb0aa516c589613f54c3d0a443b4c1e19f0800156042a57f5737d1bce3910',
    'audit/fit_preflight_audit.json': 'b7b905f52594ae8a9258d0f45a957d60040c6087b3adf85c9eb95ad5eaa35bf1',
}
# L1 S1 manifests (L1 validation/s1_receipt.json, audited at L1 gate G3)
L1_MANIFEST = {
    ('math', 43): '212d446f581bfa9df241b3a1332114aee8c89818efd3ca22e3329edbd4d7b9fb',
    ('math', 44): 'ddd447f2dc0f721a78e59306dcd939dc237f160aedd9cacc265517e17b13795d',
    ('kicad', 43): 'f670d1432b9031717acc32801b3bc1cab62a2e83d34b3d15b53283794e086aa3',
    ('kicad', 44): '4f252086a4c469ddefd934cbdeccd506a2238768412370e3390b6a281dc08acf',
    ('nanocoder', 43): '30401cd2f17377e7224ababa00872a8f53a258719bba202c7334596b66e7c915',
    ('nanocoder', 44): '35f6c1f90a4e80a6ee6f115298c685d540c55cd989e4ccbddf92042b034fff5c',
}
L1_PCA = {'l1/pca/math_pca.pt': '09795d5fa35669516c458d19bb2df6d675d6d168b0f59b982376edc6a6ff37c2',
          'l1/pca/kicad_pca.pt': '480d77cde99da10f70fcba1e5bca05a548dee75ebc0d5c95fbefbd0bb83731a9',
          'l1/pca/nanocoder_pca.pt': 'e3ebd0fa5d5012bd10e3d52851f94c1abcc491808465304e7ce379216cd5220b'}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1) + '\n')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run_id(d, subset, kind, lr):
    """Stage-1 fit directory = L1's naming (canonical size + identity + '_lr<tag>')."""
    return f'4b_{d}_subset{subset}_{kind}_lr{lr}'


def s2_run(d, kind, lr, n):
    """Stage-2 fit directory = L45's naming (L1's + '_n<N>')."""
    return f'4b_{d}_subset{SWEEP_SUBSET}_{kind}_lr{lr}_n{n}'


def parse_run(run):
    """(domain, subset, kind, lr, n or None) from a run name of either stage."""
    body = run[3:]
    d, rest = body.split('_subset', 1)
    subset, rest = rest.split('_', 1)
    n = None
    if '_n' in rest.rsplit('_lr', 1)[1]:
        rest, ntag = rest.rsplit('_n', 1); n = int(ntag)
    kind, lr = rest.rsplit('_lr', 1)
    return d, int(subset), kind, lr, n


def l1_manifest_rel(d, subset):
    return f'{L1_REL}/manifests/4b_{d}_subset{subset}.json'


def l45_manifest_rel(d, n):
    return f'{L45_REL}/manifests/4b_{d}_subset43_n{n}.json'


def verify_pins(which=('l1_node', 'l1_local', 'l45_node', 'l45_local')):
    """Refuse unless every reused L1/L45 file of the requested groups has its pinned SHA-256."""
    groups = {'l1_node': (L1, L1_NODE), 'l1_local': (L1, L1_LOCAL), 'l45_node': (L45, L45_NODE), 'l45_local': (L45, L45_LOCAL)}
    bad = {}
    for g in which:
        base, files = groups[g]
        for k, h in files.items():
            p = base / k
            got = sha(p) if p.is_file() else 'missing'
            if got != h:
                bad[f'{g}:{k}'] = got
    if bad:
        raise RuntimeError(f'reused L1/L45 files differ from the pinned versions (update pins only in a dated amendment): {bad}')
    return True


def _load(folder, name, alias):
    """Import a module of another package from its own file under a non-colliding name; afterwards this package's
    folder is put back at the front of sys.path so that its own modules always win."""
    import importlib.util
    if alias in sys.modules:
        return sys.modules[alias]
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
    spec = importlib.util.spec_from_file_location(alias, folder / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    while str(PKG) in sys.path:
        sys.path.remove(str(PKG))
    sys.path.insert(0, str(PKG))
    return mod


def load_l1(name, alias=None):
    return _load(L1, name, alias or name)


def load_l45(name, alias=None):
    return _load(L45, name, alias or f'l45_{name}')


def policy(key):
    return bool(read(PKG / 'execution_policy.json').get(key, False))


def guard(key):
    if not policy(key):
        raise RuntimeError(f'{key} is false in {PKG.name}/execution_policy.json; not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU/CPU stage work requires a recorded Slurm allocation')


def require(path, what):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f'{path.relative_to(PKG) if PKG in path.parents else path} missing: {what}')
    return read(path)


def l1b_pca_hashes():
    """SHA-256 of the widened PCA files, verified against the audited record (validation/pca_sha256.json, written by
    l1b_audit_pca.py at gate G1). Part of every L1b fit contract (as L1's PCA hashes are part of L1's)."""
    recorded = require(PKG / 'validation/pca_sha256.json', 'run the PCA stage and l1b_audit_pca.py first (gate G1)')
    out = {}
    for d in DOMAINS:
        p = PCA_ROOT / 'setup' / f'{d}_pca.pt'
        if not p.is_file():
            raise RuntimeError(f'widened PCA basis missing: {p}')
        out[f'l1b/pca/{d}_pca.pt'] = sha(p)
    assert out == recorded, f'widened PCA files differ from the audited ones: {out} vs {recorded}'
    return out


def code_hashes():
    """The L1b entries of every fit's implementation map (added to L1's or L45's map)."""
    return {'l1b/l1b_fit.py': sha(PKG / 'l1b_fit.py'), 'l1b/common_l1b.py': sha(PKG / 'common_l1b.py'),
            'l1b/l1b_mapsdelta.py': sha(PKG / 'l1b_mapsdelta.py')}
