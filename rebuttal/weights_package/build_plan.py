#!/usr/bin/env python3
"""RelaySpec trained-weights package: build the copy plan (read-only on every source).

Runs on the Turing LOGIN node (python3 >= 3.8). Reads:
  * rebuttal package run dirs through the read-only login views /scratch/node08|node09/yashas.kotre/...
  * the verified backup copy /scratch/node08/yashas.kotre/shared/rebuttal_backup_20261006
  * home stages ~/spec_decode/{transformers_20260912_assets, eagle_seed42_stage, ready_stage_20260913}
  * small local-repo records staged under <WP>/local_records (see stage_local.sh) and paper_spec.json
Writes only <WP>/plan/{plan.json, README.md, TRAINING/<id>.md, INDEX.csv, index.json}.
The node08 copy job (copy_job.py) executes plan.json.  Re-run any time: new fits that have a release receipt (or a passed
full audit) are added; everything already copied is re-verified and kept.

Facts only: every field is taken from a record file and carries its source; missing fields are "not recorded".
"""
import csv, glob, hashlib, io, json, os, re, sys, time

HOME = os.path.expanduser('~')
WP = os.path.join(HOME, 'spec_decode/rebuttal/logs/weights_package')
LOCAL = os.path.join(WP, 'local_records')            # mirror of local-repo paths (rebuttal/..., experiments/...)
OUT_FINAL = os.path.join(WP, 'plan')
OUT = os.path.join(WP, 'plan.new')      # written completely, then swapped in (copy jobs never see a half-written plan)
L08, L09, J08 = '/scratch/node08/yashas.kotre', '/scratch/node09/yashas.kotre', '/tmp/yashas.kotre'
RUNS08, RUNS09 = L08 + '/spec_decode/rebuttal/runs', L09 + '/spec_decode/rebuttal/runs'
DEST = J08 + '/shared/relayspec_trained_weights_20261108'
NR = 'not recorded'
BUILD_DATE = time.strftime('%Y-%m-%d')

FIELDS = ['drafter_model', 'drafter_family', 'target', 'method', 'init', 'objective', 'data_cohort', 'n_examples',
          'subset_seed', 'data_manifest_sha', 'lr', 'updates', 'epochs', 'global_batch', 'schedule', 'seed',
          'trainable_params', 'wall_seconds', 'gpu_hours', 'gpus', 'code', 'package_manifest_sha256', 'bundle_sha256',
          'repo_commit', 'used_in', 'reviewer_item', 'eval_result', 'eval_source', 'release']

# ----------------------------------------------------------------------------------------------------------- helpers

def rj(p):
    with open(p) as f:
        return json.load(f)


def maybe(p):
    try:
        return rj(p)
    except Exception:
        return None


def sha_small(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def job(p):
    """login-view path -> path as seen inside a node08 job (node09 paths are not visible there)."""
    return J08 + p[len(L08):] if p.startswith(L08 + '/') else p


def local(rel):
    return os.path.join(LOCAL, rel)


def V(value, source):
    return {'value': NR if value is None or value == '' else value, 'source': source if value not in (None, '') else ''}


def fmt_lr(x):
    return x if isinstance(x, str) else ('%g' % x)


def compact(obj, n=600):
    s = json.dumps(obj, sort_keys=True)
    return s if len(s) <= n else s[:n] + ' ...'


REPO = maybe(local('repo_info.json')) or {}


def repo_commit(path_rel):
    info = REPO.get('paths', {}).get(path_rel)
    if not info:
        return V(None, '')
    if info.get('tracked_files', 0) == 0:
        return V('not committed (package untracked in git; repo HEAD %s predates it)' % REPO.get('head', '?')[:12],
                 'git ls-files (local repo, %s)' % REPO.get('date', ''))
    return V('%s (last commit touching %s; training-time commit not recorded)' % (info['last_commit'], path_rel),
             'git log -1 -- %s' % path_rel)


def pkg_manifest(run_root, pkg):
    for name in ('package_sha256.txt', 'required_files.sha256'):
        p = os.path.join(run_root, pkg, name)
        if os.path.exists(p):
            return V(sha_small(p), '%s/%s (sha256 of the per-file code manifest deployed with the package)' % (pkg, name)), p
    return V(None, ''), None


def pkg_file_shas(manifest_path, names):
    out = {}
    if not manifest_path:
        return out
    for line in open(manifest_path):
        parts = line.split()
        if len(parts) == 2 and os.path.basename(parts[1]) in names:
            out[parts[1].lstrip('./')] = parts[0]
    return out


class Run:
    def __init__(self, category, group, run_id, status='copy'):
        self.category, self.group, self.run_id, self.status = category, group, run_id, status
        self.id = '%s/%s/%s' % (category, group, run_id)
        self.dest_dir = self.id
        self.files, self.records, self.notes = [], [], []
        self.f = {k: V(None, '') for k in FIELDS}

    def weight(self, src, dest, role, fmt, expected=None, expected_src=None, companion=False, tar_member=None):
        size = None
        if tar_member is None and os.path.exists(src):
            size = os.path.getsize(src)
        self.files.append(dict(src=job(src), login_src=src, dest=dest, role=role, format=fmt, bytes=size,
                               expected_sha256=expected, expected_source=expected_src, companion=companion,
                               tar_member=tar_member))

    def record(self, src, dest=None):
        if src and os.path.exists(src):
            self.records.append(dict(src=job(src), dest='training_record/' + (dest or os.path.basename(src)),
                                     bytes=os.path.getsize(src)))
            return True
        return False

    def set(self, **kw):
        for k, v in kw.items():
            assert k in FIELDS, k
            self.f[k] = v

    def to_json(self):
        return dict(id=self.id, category=self.category, group=self.group, run_id=self.run_id, status=self.status,
                    dest_dir=self.dest_dir, files=self.files, records=self.records, fields=self.f, notes=self.notes)


RUNS, EXCLUDED = [], []          # EXCLUDED: dict(group, what, count, reason)


def exclude(group, what, count, reason):
    if count:
        EXCLUDED.append(dict(group=group, what=what, count=count, reason=reason))

# ------------------------------------------------------------------------------------------- shared model facts
DFLASH4B = 'z-lab/Qwen3-4B-DFlash-b16 (staged as model_staging/dflash_qwen3_4b/draft)'
DFLASH8B = 'z-lab/Qwen3-8B-DFlash-b16 (staged as model_staging/dflash_qwen3_8b/draft)'
EAGLE4B = 'AngelSlim/Qwen3-4B_eagle3 (staged as model_staging/eagle3_qwen3_4b)'
LORA_TARGET = {
    'math': 'Qwen/Qwen3-4B + target LoRA witcheer/qwen3-4b-gsm8k-grpo (GSM8K)',
    'gsm8k': 'Qwen/Qwen3-4B + target LoRA witcheer/qwen3-4b-gsm8k-grpo (GSM8K)',
    'kicad': 'Qwen/Qwen3-4B + target LoRA AbijahKaj/qwen3-4b-kicad-netlist (KiCad)',
    'nanocoder': 'Qwen/Qwen3-4B + target LoRA usernamebetter/nanocoder-v1 (NanoCoder)',
}
MODEL_SRC = 'model_staging/*/manifest.json, download_manifest.json and drafter README (local repo)'
PAIRS = {
    'T1': ('Qwen/Qwen3-8B target <- Qwen3-4B DFlash drafter', DFLASH4B),
    'T2': ('Qwen/Qwen3-4B target <- Qwen3-8B DFlash drafter', DFLASH8B),
    'T4': ('Llama-3.1-8B target <- Qwen3-4B DFlash drafter', DFLASH4B),
}
PAIR_SRC = 'rebuttal/runs/l6_crossmodel_lora_20261107/README.md s1; t1_objectives_20261107/README.md s3.5; e2b fit audit shapes'

# kind -> (method, init) for the DFlash LoRA-target fits (paper fit_lora.py kinds)
KIND_FACTS = {
    'maps_full': ('five per-stream maps W_i (2560x2560) in front of the frozen fusion fc', 'identity', 'L1 README s2.1'),
    'maps_r128': ('rank-128 whole maps W_i = B_i A_i', 'PCA (B_i = Q_i[:, :r], A_i = Q_i^T)', 'L1 README s2.1; L1b README s2.1'),
    'maps_r384': ('rank-384 whole maps W_i = B_i A_i', 'PCA (B_i = Q_i[:, :r], A_i = Q_i^T)', 'L1b README s2.1'),
    'maps_r768': ('rank-768 whole maps W_i = B_i A_i', 'PCA (B_i = Q_i[:, :r], A_i = Q_i^T)', 'L1b README s2.1'),
    'fusion_delta': ('direct update of the drafter fusion projection fc (delta)', None, 'L1 README s2.1'),
    'mapsfull_body_r128': ('maps_full + drafter-body LoRA r128 trained jointly (one LR)', 'maps identity; LoRA as body_r128', 'L1 README s2.1'),
}
for r in (11, 16, 64, 128, 256):
    KIND_FACTS['body_r%d' % r] = ('drafter-body LoRA r%d on q/k/v/o/gate/up/down in all 5 draft layers, alpha = 2r' % r,
                                  'PEFT default (A kaiming-uniform, B zero; paper body-LoRA convention)',
                                  'L1 README s2.1; L1b README s2.1 (paper body-LoRA convention)')
for r in (180, 384, 768):
    KIND_FACTS['mapsdelta_r%d' % r] = ('per-stream correction maps W_i = I + 2 B_i A_i (rank %d)' % r,
                                       'B_i = 0, A_i = PEFT default (identity at step 0)', 'L1b README s2.1')

SCHED_DFLASH = ('AdamW, weight decay 0; linear warmup over 5% of steps then cosine to 0; gradient clip 1; final checkpoint',
                'L1 README s2.2 (the paper E2 placement recipe)')
GPUS_DFLASH = ('2 GPUs (DDP), microbatch 2, accumulation 2', 'L1 README s2.2')


def results_lookup_l1(pkg, results, selection, kind, domain, subset, lr):
    out, src = [], []
    if selection:
        try:
            cell = selection['dev_table'][kind][domain][lr]
            out.append('dev split (64 prompts, pass 0): %s' % compact(cell, 300))
            src.append('%s/selection.json dev_table.%s.%s.%s' % (pkg, kind, domain, lr))
        except (KeyError, TypeError):
            pass
    arms = None
    if results:
        arms = results.get('arms') or (results.get('stage1') or {}).get('arms')
    if arms and kind in arms:
        t = arms[kind].get('targets', {}).get(domain)
        if t and fmt_lr(t.get('lr')) == lr and str(subset) in t.get('subsets', {}):
            out.append('Table-2 prompts (128) at selected LR: %s' % compact(t['subsets'][str(subset)], 300))
            src.append('%s/results.json arms.%s.targets.%s.subsets.%s' % (pkg, kind, domain, subset))
    return out, src


def find_runs_in(obj, run_id, path=''):
    hits = []
    if isinstance(obj, dict):
        if obj.get('run') == run_id or (isinstance(obj.get('run'), str) and obj['run'].endswith('/' + run_id)):
            hits.append((path, obj))
        for k, v in obj.items():
            hits += find_runs_in(v, run_id, path + '.' + str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits += find_runs_in(v, run_id, path + '[%d]' % i)
    return hits

# ---------------------------------------------------------------------------------- DFlash LoRA-target packages

def dflash_lora_target_pkg(pkg, root, study, reviewer, node_ok=True):
    base = os.path.join(root, pkg)
    if not os.path.isdir(os.path.join(base, 'fits')):
        return
    man, man_path = pkg_manifest(root, pkg)
    results = maybe(local('rebuttal/runs/%s/results.json' % pkg)) or maybe(os.path.join(base, 'results.json'))
    selection = maybe(os.path.join(base, 'selection.json'))
    fit_script = {'l1_lora_sweep_20261107': 'l1_fit.py', 'l1b_lowrank_maps_20261107': 'l1b_fit.py',
                  'l45_maps_vs_lora_20261107': 'l4_fit.py', 'e9_new_targets_20261107': 'e9_fit.py'}[pkg]
    common = [n for n in os.listdir(base) if n.startswith('common_') and n.endswith('.py')]
    n_pre = len(glob.glob(os.path.join(base, 'preflight*', '*', 'export', 'model.safetensors')))
    exclude(pkg, 'preflight exports (preflight*/ dirs)', n_pre, 'preflight (1-3 update) exports')
    exclude(pkg, 'resume.pt (fits/*/resume.pt)', len(glob.glob(os.path.join(base, 'fits', '*', 'resume.pt'))),
            'intermediate resume checkpoints (optimizer state)')
    for run_id in sorted(os.listdir(os.path.join(base, 'fits'))):
        d = os.path.join(base, 'fits', run_id)
        s = maybe(os.path.join(d, 'summary.json'))
        ix = maybe(os.path.join(base, 'fits_index', run_id + '.json'))
        rel = maybe(os.path.join(base, 'validation', run_id + '_release.json'))
        exp = os.path.join(d, 'export', 'model.safetensors')
        if not (s and s.get('complete') and not s.get('preflight') and os.path.exists(exp)):
            exclude(pkg, 'incomplete fit %s' % run_id, 1, 'summary not complete / missing export')
            continue
        released = bool(rel and rel.get('passed')) and bool(ix and ix.get('passed'))
        if not released:
            exclude(pkg, 'unreleased fit %s' % run_id, 1, 'no passed release receipt + export audit')
            continue
        m = re.match(r'4b_([a-z0-9]+)_subset(\d+)_(.+?)(?:_lr([0-9e.-]+))?(?:_n(\d+))?$', run_id)
        domain, subset, kind, lr, n_small = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        if lr is None:
            lr = fmt_lr((s.get('recipe') or {}).get('lr', ''))
        r = Run('rebuttal', pkg, run_id, status='copy' if node_ok else 'node09_not_copied')
        r.weight(exp, 'export/model.safetensors', 'evaluated export (full drafter, trained tensors merged)',
                 'full drafter export (safetensors, BF16)', ix.get('export_sha256'),
                 '%s/fits_index/%s.json export_sha256' % (pkg, run_id))
        r.weight(os.path.join(d, 'export', 'config.json'), 'export/config.json', 'drafter config', 'json', companion=True)
        for name in ('summary.json', 'progress.json'):
            r.record(os.path.join(d, name))
        r.record(os.path.join(base, 'fits_index', run_id + '.json'), 'fits_index_%s.json' % run_id)
        r.record(os.path.join(base, 'validation', run_id + '_release.json'))
        mf = os.path.join(base, 'manifests', '4b_%s_subset%s%s.json' % (domain, subset, '_n' + n_small if n_small else ''))
        if os.path.exists(mf) and os.path.getsize(mf) < 8 << 20:
            r.record(mf, 'data_manifest_' + os.path.basename(mf))
        for name in ('README.md', 'package_sha256.txt', 'selection.json', 'execution_policy.json'):
            r.record(os.path.join(base, name), 'package_' + name)
        r.record(local('rebuttal/runs/%s/results.json' % pkg), 'package_results.json')
        r.record(local('rebuttal/runs/%s/results.md' % pkg), 'package_results.md')
        rec = s.get('recipe', {})
        kf = KIND_FACTS.get(kind, (kind, None, ''))
        src_s = '%s/fits/%s/summary.json' % (pkg, run_id)
        tgt = LORA_TARGET.get(domain)
        r.set(drafter_model=V(DFLASH4B, MODEL_SRC), drafter_family=V('DFlash', 'export/config.json architectures'),
              target=V(tgt or ('Qwen/Qwen3-4B + target LoRA (%s); see package README' % domain), MODEL_SRC if tgt else '%s/README.md' % pkg),
              method=V('%s [%s]' % (kind, kf[0]), kf[2]), init=V(kf[1], kf[2] if kf[1] else ''),
              objective=V({'auf': 'AUF (accept-until-fail CE), %s anchors' % rec.get('anchors')}.get(rec.get('objective'), rec.get('objective')), src_s + ' recipe'),
              data_cohort=V('S1 regenerated target-LoRA rollouts/features, %s training subset %s, E2 manifest item order%s' % (domain, subset, (', first %s items' % n_small) if n_small else ''), '%s/README.md s2 (data); run id' % pkg),
              n_examples=V(rec.get('examples'), src_s + ' recipe.examples'),
              subset_seed=V('subset %s; seed %s' % (subset, rec.get('seed')), 'run id; ' + src_s),
              data_manifest_sha=V(s.get('manifest_contract'), src_s + ' manifest_contract (digest of the data manifest)'),
              lr=V(rec.get('lr'), src_s + ' recipe.lr'), updates=V(s.get('updates'), src_s),
              epochs=V(rec.get('epochs'), src_s + ' recipe.epochs'),
              global_batch=V('%s (microbatch %s x accumulation %s)' % (rec.get('global_batch'), rec.get('microbatch'), rec.get('accumulation')) if rec.get('global_batch') else None, src_s + ' recipe'),
              schedule=V(SCHED_DFLASH[0], SCHED_DFLASH[1]), seed=V(rec.get('seed'), src_s + ' recipe.seed'),
              trainable_params=V(s.get('trainable_parameters'), src_s), wall_seconds=V(round(s['training_seconds'], 1) if s.get('training_seconds') else None, src_s + ' training_seconds'),
              gpu_hours=V(round(s['training_gpu_hours'], 4) if s.get('training_gpu_hours') else None, src_s + ' training_gpu_hours'),
              gpus=V(GPUS_DFLASH[0], GPUS_DFLASH[1]),
              package_manifest_sha256=man, repo_commit=repo_commit('rebuttal/runs/' + pkg),
              bundle_sha256=V(None, ''),
              used_in=V(study(kind, n_small), '%s/README.md' % pkg), reviewer_item=V(reviewer, '%s/README.md (reviewer table)' % pkg),
              release=V('release receipt passed (%s, manual_audit=%s) + export audit passed (%s)' % (rel.get('timestamp', rel.get('time_utc', '')), rel.get('manual_audit'), ix.get('audit_rule', '')),
                        '%s/validation/%s_release.json; fits_index/%s.json' % (pkg, run_id, run_id)))
        code = dict(s.get('source_hashes', {}))
        code.update(pkg_file_shas(man_path, set([fit_script] + common)))
        r.set(code=V('; '.join('%s=%s' % (k.replace('/tmp/yashas.kotre/spec_decode/', ''), v) for k, v in sorted(code.items())),
                     src_s + ' source_hashes; %s/package_sha256.txt' % pkg))
        ev, evs = results_lookup_l1(pkg, results, selection, kind, domain, subset, lr) if pkg != 'l45_maps_vs_lora_20261107' else ([], [])
        if pkg == 'l45_maps_vs_lora_20261107' and results:
            try:
                pt = results['l4']['targets'][domain]['arms'][kind]['points'][n_small]
                ev.append('L4 Table-2 prompts, N=%s: %s' % (n_small, compact(pt, 300)))
                evs.append('%s/results.json l4.targets.%s.arms.%s.points.%s' % (pkg, domain, kind, n_small))
            except (KeyError, TypeError):
                pass
        for path, hit in find_runs_in(results, run_id) if results else []:
            ev.append('%s: %s' % (path.lstrip('.'), compact(hit, 300)))
            evs.append('%s/results.json %s' % (pkg, path.lstrip('.')))
        r.set(eval_result=V(' | '.join(ev) if ev else None, ''), eval_source=V('; '.join(evs) if evs else None, ''))
        if not ev:
            r.f['eval_result'] = V('not recorded for this checkpoint in the package results (fits not at the selected LR were only dev-evaluated if listed in selection.json)', '%s/results.json; selection.json' % pkg)
        RUNS.append(r)


def l1_study(kind, n):
    if kind == 'body_r11' or kind == 'maps_r128':
        return 'L1 LR sweep / L2 equal-parameter comparison (rebuttal)'
    if kind == 'mapsfull_body_r128':
        return 'L3 joint maps + body LoRA (rebuttal)'
    return 'L1 per-method LR sweep vs Table 21 placement (rebuttal)'


def l1b_study(kind, n):
    return 'L1b low-rank / identity-preserving maps and maps-vs-LoRA efficiency frontier (rebuttal)'


def l45_study(kind, n):
    return 'L4 data-efficiency frontier, N=%s training trajectories (rebuttal; N=4096 point = L1 subset-43 fit)' % n


def e9_study(kind, n):
    return 'E9 new LoRA targets (rebuttal)'

# -------------------------------------------------------------- phase-2 style cross-model fits (folded fc.weight)

def fivew_files(r, d, pkg_rel, expected=None, expected_src=None, with_params=True):
    r.weight(os.path.join(d, 'export', 'overrides.safetensors'), 'export/overrides.safetensors',
             'evaluated export: folded fc.weight', 'folded fc.weight (safetensors BF16, key fc.weight)', expected, expected_src)
    r.weight(os.path.join(d, 'export', 'export.json'), 'export/export.json', 'export metadata', 'json', companion=True)
    if with_params and os.path.exists(os.path.join(d, 'parameters.pt')):
        r.weight(os.path.join(d, 'parameters.pt'), 'parameters.pt', 'trained parameters (state dict of requires_grad tensors, FP32)', 'map tensors / trainable state dict (torch)')
    if os.path.exists(os.path.join(d, 'interface.pt')):
        r.weight(os.path.join(d, 'interface.pt'), 'interface.pt', 'interface bundle {initial, fusion (frozen fc), maps}', 'map tensors (torch dict)')


def phase2_cell_fields(r, s, src_s):
    cell = s.get('cell') or {}
    rec = cell.get('recipe', {}) if isinstance(cell, dict) else {}
    lr = rec.get('lr')
    r.set(lr=V(lr, src_s + ' cell.recipe.lr'), updates=V(s.get('updates'), src_s), epochs=V(rec.get('epochs'), src_s + ' cell.recipe.epochs'),
          n_examples=V(s.get('examples', rec.get('examples')), src_s),
          global_batch=V('%s (%s GPUs x %s per GPU x accumulation %s)' % (rec.get('global_batch'), rec.get('world_size'), rec.get('batch_per_gpu'), rec.get('accumulation')) if rec.get('global_batch') else None, src_s + ' cell.recipe'),
          schedule=V('AdamW weight decay %s; warmup fraction %s then cosine; clip %s; checkpoint %s' % (rec.get('weight_decay'), rec.get('warmup_fraction'), rec.get('clip_norm'), rec.get('checkpoint')) if rec else None, src_s + ' cell.recipe (cosine per README)'),
          seed=V(rec.get('seed'), src_s + ' cell.recipe.seed'), trainable_params=V(s.get('trainable_parameters'), src_s),
          wall_seconds=V(round(s['training_seconds'], 1) if s.get('training_seconds') else None, src_s + ' training_seconds'),
          gpu_hours=V(round(s['training_gpu_hours'], 4) if s.get('training_gpu_hours') else None, src_s + ' training_gpu_hours'),
          gpus=V('%s GPUs' % rec.get('world_size') if rec.get('world_size') else None, src_s + ' cell.recipe.world_size'),
          data_manifest_sha=V(s.get('contract_sha256'), src_s + ' contract_sha256 (data/collection contract of the pair config)'))
    code = s.get('code_sha256')
    if isinstance(code, dict):
        r.set(code=V('; '.join('%s=%s' % (k, v) for k, v in sorted(code.items())), src_s + ' code_sha256'))
    return cell, rec


def provenance_record(r, base, prefix):
    hits = sorted(glob.glob(os.path.join(base, 'provenance', prefix + '_[0-9]*.json')))
    for h in hits:
        r.record(h, 'provenance_' + os.path.basename(h))
    if hits:
        p = maybe(hits[-1]) or {}
        b = {k: v for k, v in p.items() if 'bundle' in k.lower()}
        if len(b) == 1:
            b = list(b.values())[0]
        return p, b
    return {}, {}


def t1o_pkg():
    pkg = 't1_objectives_20261107'
    base = os.path.join(RUNS08, pkg)
    man, man_path = pkg_manifest(RUNS08, pkg)
    arm_of = {}
    for a in glob.glob(os.path.join(base, 'audit', 'fit_full_*.json')) + glob.glob(os.path.join(base, 'validation', 'fit_*_receipt.json')):
        j = maybe(a) or {}
        run = j.get('run') or j.get('export', '')
        arm = j.get('arm')
        if arm:
            arm_of.setdefault(arm, {})
            arm_of[arm]['audit' if '/audit/' in a else 'receipt'] = (a, j)
    exclude(pkg, 'validation_fits/* (preflight fits)', len(glob.glob(os.path.join(base, 'validation_fits', '*'))), 'preflight (3-update) fits')
    exclude(pkg, 'preflight/* (T4 E6 preflight fits)', len(glob.glob(os.path.join(base, 'preflight', '*'))), 'preflight fits')
    exclude(pkg, 'runs/*/resume.pt', len(glob.glob(os.path.join(base, 'runs', '*', 'resume.pt'))), 'intermediate resume checkpoints')
    exclude(pkg, 's2/ dense+half feature caches', 1, 'feature caches (training inputs, ~1.6 TB)')
    for arm, rec in sorted(arm_of.items()):
        receipt = rec.get('receipt', (None, None))[1]
        audit = rec.get('audit', (None, None))[1]
        ok_receipt = bool(receipt and receipt.get('passed') and receipt.get('stage') == 'fit_full')
        ok_audit = bool(audit and audit.get('passed') and audit.get('stage') == 'full' and not audit.get('preflight'))
        if not (ok_receipt or ok_audit):
            continue
        rundir = (audit or {}).get('run') or ''
        if not rundir and receipt:
            rundir = os.path.dirname(os.path.dirname(receipt['export']))
        cell_id = os.path.basename(rundir.rstrip('/'))
        d = os.path.join(base, 'runs', cell_id)
        s = maybe(os.path.join(d, 'summary.json'))
        if not (s and s.get('complete') and not s.get('preflight_only')):
            continue
        r = Run('rebuttal', pkg, cell_id)
        exp_sha = (receipt or {}).get('export_sha256') or (audit or {}).get('export_sha256')
        exp_src = ('%s/validation/fit_%s_receipt.json export_sha256' % (pkg, arm)) if receipt else ('%s/audit/fit_full_%s.json export_sha256' % (pkg, arm))
        fivew_files(r, d, pkg, exp_sha, exp_src)
        for name in ['summary.json', 'progress.json'] + [os.path.basename(x) for x in glob.glob(os.path.join(d, 'instrumentation_*.json'))]:
            r.record(os.path.join(d, name))
        if receipt:
            r.record(rec['receipt'][0])
        r.record(os.path.join(base, 'validation', 'fit_%s_release.json' % arm), 'fit_gate_%s_release.json' % arm)
        if audit:
            r.record(rec['audit'][0])
        prov, bund = provenance_record(r, base, 'fit_' + arm)
        for name in ('README.md', 'plan.json', 'package_sha256.txt', 'required_files.sha256', 'execution_policy.json'):
            r.record(os.path.join(base, name), 'package_' + name)
        src_s = '%s/runs/%s/summary.json' % (pkg, cell_id)
        cell, recp = phase2_cell_fields(r, s, src_s)
        loss = cell.get('loss') if isinstance(cell, dict) else None
        obj = {'auf': 'AUF (accept-until-fail CE, Eq. 3), 32 anchor blocks', 'decay7': 'decaying CE (DFlash, weight exp(-(j-1)/7)), 32 anchors',
               'mse': 'Eq. 5 reconstruction (per-stream + fused-context normalized MSE)'}
        if 'eq5perstream' in cell_id:
            objective = 'Eq. 5 per-stream term only (E6 ablation)'
        elif 'eq5fused' in cell_id:
            objective = 'Eq. 5 fused-context term only (E6 ablation)'
        elif 'hybrid' in cell_id:
            lam = re.search(r'_l([0-9.]+)_', cell_id).group(1)
            objective = 'E5 hybrid: Eq. 5 reconstruction (25%% positions) + %s x AUF (32 anchors)' % lam
        elif cell_id.startswith('T1_mse25'):
            objective = 'Eq. 5 reconstruction at the canonical 25% prompt+response positions'
        elif 'sweep_mse' in cell_id:
            objective = 'Eq. 5 reconstruction at 32 response positions (MSE32)'
        else:
            objective = obj.get(loss, loss)
        pr, dr = PAIRS['T1']
        r.set(drafter_model=V(dr, PAIR_SRC), drafter_family=V('DFlash', 'export.json'), target=V(pr, PAIR_SRC),
              method=V('five per-stream maps W_i (2560x4096) folded into fc.weight; arm %s' % arm, '%s/README.md s3; audit arm' % pkg),
              init=V('five Xavier-uniform maps from the seeded generator (seed 42); shared initial map sha %s' % (audit or {}).get('initial_sha', NR)[:12],
                     '%s/README.md s3.2; audit/fit_full_%s.json initial_sha' % (pkg, arm)),
              objective=V(objective, '%s/README.md s3.2-3.4; cell id' % pkg),
              data_cohort=V('T1 NuminaMath canonical cohort (S2 re-capture of the saved Qwen3-8B trajectories), first %s trajectories in cohort order' % s.get('examples'), '%s/README.md s3.1-3.2' % pkg),
              subset_seed=V('canonical cohort order; seed %s' % recp.get('seed'), src_s),
              package_manifest_sha256=man, repo_commit=repo_commit('rebuttal/runs/' + pkg),
              bundle_sha256=V((bund if isinstance(bund, str) else compact(bund, 300)) if bund else None, 'provenance/fit_%s_<job>.json' % arm),
              used_in=V({'e10': 'E10b loss-only grid (rebuttal)', 'e6': 'E6 Eq. 5 ablation (rebuttal)', 'e5': 'E5 hybrid reconstruction + AUF (rebuttal)'}[arm[:3].rstrip('_')], '%s/README.md s3' % pkg),
              reviewer_item=V({'e10': '24zd Q2', 'e6': '1TGT W2', 'e5': '1TGT W1'}[arm[:3].rstrip('_')], '%s/README.md s1/s3' % pkg),
              eval_result=V('not recorded (no aggregated T1o evaluation results in the package as of %s)' % BUILD_DATE, '%s/ (no results.json)' % pkg),
              release=V(('fit_full receipt passed (%s)' % receipt.get('released_at')) if ok_receipt else ('full fit audit passed (job %s); no fit_full receipt yet' % audit.get('job')),
                        exp_src))
        if prov.get('wrapper'):
            c = r.f['code']['value'] if r.f['code']['value'] != NR else ''
            r.set(code=V(c + '; wrapper %s=%s; original %s=%s' % (prov['wrapper'].replace('/tmp/yashas.kotre/spec_decode/', ''), prov.get('wrapper_sha256'),
                                                                 str(prov.get('original', '')).replace('/tmp/yashas.kotre/spec_decode/', ''), prov.get('original_sha256')),
                         r.f['code']['source'] + '; provenance/fit_%s_<job>.json' % arm))
        RUNS.append(r)


def l6_pkg():
    pkg = 'l6_crossmodel_lora_20261107'
    base = os.path.join(RUNS08, pkg)
    man, man_path = pkg_manifest(RUNS08, pkg)
    exclude(pkg, 'validation_fits/* (preflight LoRA fits)', len(glob.glob(os.path.join(base, 'validation_fits', '*'))), 'preflight fits')
    exclude(pkg, 'solve/preflight/*', len(glob.glob(os.path.join(base, 'solve', 'preflight', '*'))), 'preflight solve')
    exclude(pkg, 'runs/*/resume.pt', len(glob.glob(os.path.join(base, 'runs', '*', 'resume.pt'))), 'intermediate resume checkpoints')
    pr, dr = PAIRS['T1']
    for cell_id in sorted(os.listdir(os.path.join(base, 'runs'))):
        d = os.path.join(base, 'runs', cell_id)
        s = maybe(os.path.join(d, 'summary.json'))
        m = re.match(r'T1_l6_(lsq|xavier)_body_r(\d+)_n(\d+)_a32_e3_lr([0-9.e-]+)', cell_id)
        if not (s and s.get('complete') and m):
            continue
        interface, rank, n, lr = m.groups()
        lrtag = {'0.001': '1e-3', '0.0001': '1e-4'}.get(lr, lr)
        arm = '%s_r%s_lr%s' % (interface, rank, lrtag)
        rel = maybe(os.path.join(base, 'validation', 'fit_%s_release.json' % arm))
        aud = maybe(os.path.join(base, 'audit', 'export_%s.json' % arm))
        if not (rel and rel.get('passed')):
            exclude(pkg, 'unreleased fit %s' % cell_id, 1, 'no passed release')
            continue
        r = Run('rebuttal', pkg, cell_id)
        exp_sha = None
        for k in ('model_sha256', 'export_sha256', 'sha256'):
            if aud and isinstance(aud.get(k), str):
                exp_sha = aud[k]
                break
        r.weight(os.path.join(d, 'export', 'model.safetensors'), 'export/model.safetensors', 'evaluated export: full drafter with merged LoRA and folded fc',
                 'full drafter export (safetensors, BF16)', exp_sha, '%s/audit/export_%s.json' % (pkg, arm) if exp_sha else None)
        fivew_files(r, d, pkg)
        for name in ('summary.json', 'progress.json'):
            r.record(os.path.join(d, name))
        r.record(os.path.join(base, 'validation', 'fit_%s_release.json' % arm))
        r.record(os.path.join(base, 'audit', 'export_%s.json' % arm))
        prov, bund = provenance_record(r, base, 'fit_' + arm)
        for name in ('README.md', 'package_sha256.txt', 'execution_policy.json'):
            r.record(os.path.join(base, name), 'package_' + name)
        src_s = '%s/runs/%s/summary.json' % (pkg, cell_id)
        phase2_cell_fields(r, s, src_s)
        r.set(drafter_model=V(dr, PAIR_SRC), drafter_family=V('DFlash', 'export config'), target=V(pr, PAIR_SRC),
              method=V('drafter-body LoRA r%s (AUF) behind frozen %s maps (maps not trained)' % (rank, 'closed-form least-squares' if interface == 'lsq' else 'Xavier-uniform (untrained)'), '%s/README.md s3.2; l6_fit.py docstring' % pkg),
              init=V('LoRA: PEFT default; maps: %s' % ('closed-form LS solve (solve/fits/T1_matched_numina8192_weighted_feature_ls)' if interface == 'lsq' else 'paper Xavier-uniform maps, seed 42'), 'l6_fit.py (interface_init); README s3.2'),
              objective=V('AUF (accept-until-fail CE), 32 anchors', '%s/README.md s3.1; cell id' % pkg),
              data_cohort=V('first %s T1 NuminaMath trajectories (Table 22 / E10b data, t1o S2 features)' % n, '%s/README.md s3.2' % pkg),
              subset_seed=V('canonical cohort order; seed 42', src_s + ' cell.recipe.seed'),
              package_manifest_sha256=man, repo_commit=repo_commit('rebuttal/runs/' + pkg),
              bundle_sha256=V((bund if isinstance(bund, str) else compact(bund, 300)) if bund else None, 'provenance/fit_%s_<job>.json' % arm),
              used_in=V('L6 cross-model drafter LoRA vs maps (rebuttal)', '%s/README.md' % pkg), reviewer_item=V('aBh8 W1', '%s/README.md reviewer table' % pkg),
              eval_result=V('not recorded (no aggregated L6 results.json in the package as of %s)' % BUILD_DATE, '%s/' % pkg),
              release=V('fit release passed (%s)' % rel.get('time_utc', rel.get('released_at', rel.get('timestamp', ''))), '%s/validation/fit_%s_release.json' % (pkg, arm)))
        RUNS.append(r)
    # closed-form solve (lsq maps)
    d = os.path.join(base, 'solve', 'fits', 'T1_matched_numina8192_weighted_feature_ls')
    s = maybe(os.path.join(d, 'summary.json'))
    rel = maybe(os.path.join(base, 'validation', 'solve_release.json'))
    if s and s.get('complete') and rel and rel.get('passed'):
        r = Run('rebuttal', pkg, 'solve_T1_matched_numina8192_weighted_feature_ls')
        fivew_files(r, d, pkg, with_params=False)
        for st in sorted(glob.glob(os.path.join(d, 'stream_*.pt'))):
            r.weight(st, os.path.basename(st), 'per-stream solved map {W, diagnostics}', 'map tensors (torch, FP64)')
        for name in ('summary.json', 'contract.json', 'l6_solve.json', 'l6_hashes.json'):
            r.record(os.path.join(d, name))
        r.record(os.path.join(base, 'validation', 'solve_release.json'))
        r.record(os.path.join(base, 'audit', 'solve.json'), 'audit_solve.json')
        provenance_record(r, base, 'solve')
        r.record(os.path.join(base, 'README.md'), 'package_README.md')
        src_s = '%s/solve/fits/T1_matched_numina8192_weighted_feature_ls/summary.json' % pkg
        r.set(drafter_model=V(dr, PAIR_SRC), drafter_family=V('DFlash', ''), target=V(pr, PAIR_SRC),
              method=V('closed-form record-balanced weighted least-squares maps (5 x 2560 x 4096), folded into fc.weight (the lsq_only checkpoint)', 'l6_solve.py docstring; ' + src_s),
              init=V('n/a (closed-form solve)', src_s), objective=V(s.get('objective'), src_s + ' objective'),
              data_cohort=V('T1 NuminaMath, %s records, %s selected positions' % (s.get('records'), s.get('selected_positions')), src_s),
              n_examples=V(s.get('records'), src_s), lr=V('n/a (closed form)', src_s), updates=V('n/a (closed form)', src_s),
              epochs=V('n/a (closed form)', src_s), global_batch=V('n/a (closed form)', src_s), seed=V('n/a (closed form)', src_s),
              subset_seed=V('first 8,192 T1 NuminaMath records (cohort order)', '%s/README.md s3.2' % pkg),
              schedule=V('FP64 statistics, BF16 export, rtol %s' % s.get('rtol'), src_s),
              wall_seconds=V((s.get('timing') or {}).get('total_seconds'), src_s + ' timing.total_seconds'),
              gpu_hours=V(s.get('gpu_hours'), src_s), gpus=V('1 x %s (job %s)' % (s.get('gpu_name'), s.get('job_id')), src_s),
              data_manifest_sha=V(s.get('contract'), src_s + ' contract'), package_manifest_sha256=man,
              repo_commit=repo_commit('rebuttal/runs/' + pkg), used_in=V('L6 lsq arms (maps behind the LoRA) and lsq_only control (rebuttal)', '%s/README.md' % pkg),
              reviewer_item=V('aBh8 W1', '%s/README.md' % pkg),
              eval_result=V('not recorded (no aggregated L6 results.json as of %s)' % BUILD_DATE, ''),
              release=V('solve release passed', '%s/validation/solve_release.json' % pkg))
        RUNS.append(r)


def fivew_refit_pkg(pkg, root, node_ok, run_ids, used, reviewer, pair, cohort_text, receipt_fn):
    base = os.path.join(root, pkg)
    if not os.path.isdir(base):
        return
    man, man_path = pkg_manifest(root, pkg)
    exclude(pkg, 'preflight/* fits', len(glob.glob(os.path.join(base, 'preflight', '*'))), 'preflight (2-update) fits')
    exclude(pkg, 'fits/*/resume.pt', len(glob.glob(os.path.join(base, 'fits', '*', 'resume.pt'))), 'intermediate resume checkpoints')
    for run_id in run_ids:
        d = os.path.join(base, 'fits', run_id)
        s = maybe(os.path.join(d, 'summary.json'))
        rp, rcpt = receipt_fn(base, run_id)
        if not (s and s.get('complete') and not s.get('preflight')):
            continue
        r = Run('rebuttal', pkg, run_id, status='copy' if node_ok else 'node09_not_copied')
        exp_sha = None
        if rcpt:
            exp_sha = rcpt.get('export_sha256') or (rcpt.get('checkpoint_sha256'))
        fivew_files(r, d, pkg, exp_sha, (os.path.relpath(rp, root) + ' export/checkpoint sha256') if exp_sha else None)
        for name in ('summary.json', 'progress.json'):
            r.record(os.path.join(d, name))
        if rp:
            r.record(rp)
        for g in glob.glob(os.path.join(base, 'validation', '*%s*release.json' % run_id)) + glob.glob(os.path.join(base, 'validation', '*fit*audit*.json')):
            r.record(g)
        for name in ('README.md', 'plan.json', 'package_sha256.txt', 'required_files.sha256', 'execution_policy.json'):
            r.record(os.path.join(base, name), 'package_' + name)
        r.record(local('rebuttal/runs/%s/summary.json' % pkg), 'package_summary.json')
        r.record(local('rebuttal/runs/%s/results.md' % pkg), 'package_results.md')
        r.record(local('rebuttal/runs/%s/results/summary.json' % pkg), 'package_results_summary.json')
        prov, bund = provenance_record(r, base, 'fit')
        src_s = '%s/fits/%s/summary.json' % (pkg, run_id)
        pr, dr = PAIRS[pair]
        r.set(drafter_model=V(dr, PAIR_SRC), drafter_family=V('DFlash', 'export.json'), target=V(pr, PAIR_SRC),
              method=V('five per-stream maps W_i folded into fc.weight (paper cross-model fivew recipe, fit_cross.py)', '%s/README.md' % pkg),
              init=V('paper cross-model init (Xavier-uniform maps, seed 42) per the unchanged paper recipe', '%s/README.md (recipe = paper fit_cross.py unchanged)' % pkg),
              objective=V('Eq. 5 reconstruction (per-stream + fused-context normalized MSE) at the canonical 25% positions', '%s/README.md (paper recipe)' % pkg),
              data_cohort=V(cohort_text, '%s/README.md; validation release notes' % pkg),
              n_examples=V(16384, '%s validation release notes (16,384 records)' % pkg),
              updates=V(s.get('updates'), src_s), wall_seconds=V(round(s['training_seconds'], 1) if s.get('training_seconds') else None, src_s),
              gpu_hours=V(round(s['training_gpu_hours'], 4) if s.get('training_gpu_hours') else None, src_s),
              data_manifest_sha=V(s.get('contract'), src_s + ' contract (fit contract incl. manifest digest)'),
              package_manifest_sha256=man, repo_commit=repo_commit('rebuttal/runs/' + pkg),
              bundle_sha256=V((bund if isinstance(bund, str) else compact(bund, 300)) if bund else None, 'provenance/fit_<job>.json'),
              used_in=V(used, '%s/README.md' % pkg), reviewer_item=V(reviewer, '%s/README.md' % pkg),
              release=V('post-fit receipt/export release passed' if rcpt and rcpt.get('passed', True) else None, os.path.relpath(rp, root) if rp else ''))
        rc = REFIT_RECIPE.get(pkg)
        if rc:
            src = rc['source']
            r.set(init=V(rc['init'], src), objective=V(rc['objective'], src), lr=V(rc['lr'], src), epochs=V(rc['epochs'], src),
                  global_batch=V(rc['global_batch'], src), schedule=V(rc['schedule'], src), seed=V(42, src),
                  subset_seed=V(rc.get('subset_seed', 'seed 42'), src), gpus=V(rc['gpus'], src),
                  trainable_params=V(rc.get('params'), src if rc.get('params') else ''))
        RUNS.append(r)


REFIT_RECIPE = {
    'e2b_t2_refit_20261107': dict(source='rebuttal/runs/e2b_t2_refit_20261107/README.md s2 ("Fit (unchanged)")',
                                  init='five Xavier-initialized maps (seed 42)', objective='mean per-stream normalized MSE + fused-context normalized MSE (Eq. 5)',
                                  lr=0.001, epochs=3, global_batch='8 on 2 GPUs (2 ranks x 2 micro-batches x 2)', gpus='2',
                                  schedule='AdamW lr 1e-3, weight decay 0, 5% warmup + cosine, clip 1, final checkpoint, no selection',
                                  subset_seed='paper fit manifest (selection seed 20260922 cohort); seed 42'),
    'e3_t4_mixed_20261107': dict(source='rebuttal/runs/e3_t4_mixed_20261107/README.md s2 (fit recipe)',
                                 init='five independent bias-free Xavier-uniform maps (seed 42), 2560x4096', objective='Eq. 5 reconstruction at the 25% positions',
                                 lr=0.001, epochs=3, global_batch='8 = 2 GPUs x 2 microbatches x 2 accumulation', gpus='2', params=52428800,
                                 schedule='AdamW peak LR 1e-3, 5% linear warmup then cosine, weight decay 0, betas (0.9, 0.999), eps 1e-8, clip 1',
                                 subset_seed='mixed cohort 5,462 NuminaMath / 5,461 CodeAlpaca / 5,461 chat (selection seed 20260922 cohorts); seed 42'),
    'e3b_t2_mixed_20261107': dict(source='rebuttal/runs/e3b_t2_mixed_20261107/README.md s2 (fit recipe)',
                                  init='five independent bias-free Xavier-uniform maps (seed 42), 4096x2560', objective='Eq. 5 reconstruction at the 25% positions',
                                  lr=0.001, epochs=3, global_batch='8 = 2 GPUs x 2 microbatches x 2 accumulation', gpus='2', params=52428800,
                                  schedule='AdamW peak LR 1e-3, 5% linear warmup then cosine, weight decay 0, clip 1'),
}


def e2b_receipt(base, run_id):
    p = os.path.join(base, 'validation', 'T2_codealpaca_fit_receipt.json')
    return (p, maybe(p)) if os.path.exists(p) else (None, None)


def e3_receipt(base, run_id):
    p = os.path.join(base, 'validation', 'export_release.json')
    return (p, maybe(p)) if os.path.exists(p) else (None, None)


def l7_pkg():
    pkg = 'l7_eagle_lora_20261107'
    base = os.path.join(RUNS08, pkg)
    man, man_path = pkg_manifest(RUNS08, pkg)
    results = maybe(local('rebuttal/runs/%s/results.json' % pkg))
    exclude(pkg, 'fit/*/gate/* (fit-gate exports, 2 updates)', len(glob.glob(os.path.join(base, 'fit', '*', 'gate', '*', 'export', 'model.safetensors'))), 'preflight (gate) exports')
    exclude(pkg, 'repro/seed42/runs/* (byte-identical copies of the paper EAGLE seed-42 exports)', len(glob.glob(os.path.join(base, 'repro', 'seed42', 'runs', '*', 'export', 'model.safetensors'))), 'duplicate of paper/eagle_seed42 entries (sha256 equal)')
    exclude(pkg, 'capture/ paired features', 1, 'feature caches')
    for arm_dir in sorted(glob.glob(os.path.join(base, 'fit', '*'))):
        arm = os.path.basename(arm_dir)
        for d in sorted(glob.glob(os.path.join(arm_dir, 'runs', '*'))):
            dom = os.path.basename(d)
            s = maybe(os.path.join(d, 'summary.json'))
            rel = maybe(os.path.join(base, 'validation', 'fit_%s_%s_release.json' % (arm, dom)))
            aud = maybe(os.path.join(base, 'audit', 'export_%s_%s.json' % (arm, dom)))
            if not (s and not s.get('gate') and rel and rel.get('passed') and aud and aud.get('passed')):
                exclude(pkg, 'unreleased fit %s/%s' % (arm, dom), 1, 'no passed release + export audit')
                continue
            r = Run('rebuttal', pkg, '%s__%s' % (arm, dom))
            tr = 'adapter.pt' if os.path.exists(os.path.join(d, 'adapter.pt')) else 'mapper.pt'
            r.weight(os.path.join(d, tr), tr, 'trained parameters (%s)' % ('LoRA adapter' if tr == 'adapter.pt' else 'maps'),
                     'LoRA adapter (torch)' if tr == 'adapter.pt' else 'map tensors (torch)')
            r.weight(os.path.join(d, 'export', 'model.safetensors'), 'export/model.safetensors', 'evaluated export: full EAGLE-3 draft with trained tensors merged',
                     'full drafter export (safetensors)', aud.get('export_sha256'), '%s/audit/export_%s_%s.json export_sha256' % (pkg, arm, dom))
            r.weight(os.path.join(d, 'export', 'config.json'), 'export/config.json', 'drafter config', 'json', companion=True)
            for name in ('summary.json', 'progress.json'):
                r.record(os.path.join(d, name))
            r.record(os.path.join(base, 'validation', 'fit_%s_%s_release.json' % (arm, dom)))
            r.record(os.path.join(base, 'audit', 'export_%s_%s.json' % (arm, dom)))
            r.record(os.path.join(arm_dir, 'validation', dom + '.json'), 'fit_validation_%s.json' % dom)
            prov, bund = provenance_record(r, base, 'fit_%s_%s' % (arm, dom))
            for name in ('README.md', 'package_sha256.txt', 'execution_policy.json'):
                r.record(os.path.join(base, name), 'package_' + name)
            r.record(local('rebuttal/runs/%s/results.json' % pkg), 'package_results.json')
            r.record(local('rebuttal/runs/%s/results.md' % pkg), 'package_results.md')
            src_s = '%s/fit/%s/runs/%s/summary.json' % (pkg, arm, dom)
            ev, evs = None, None
            if results and ('%s/%s' % (arm, dom)) in results.get('cells', {}):
                ev = compact(results['cells']['%s/%s' % (arm, dom)], 700)
                evs = '%s/results.json cells.%s/%s' % (pkg, arm, dom)
            r.set(drafter_model=V(EAGLE4B, MODEL_SRC), drafter_family=V('EAGLE-3', '%s/README.md' % pkg),
                  target=V(LORA_TARGET.get(dom), MODEL_SRC),
                  method=V('EAGLE-3 %s' % ('drafter LoRA (q/k/v/o/gate/up/down of the midlayer), frozen released fc' if tr == 'adapter.pt' else 'per-stream maps in front of the frozen fusion'), '%s/README.md s2; summary initializer' % pkg),
                  init=V(s.get('initializer'), src_s + ' initializer'), objective=V(s.get('loss'), src_s + ' loss'),
                  data_cohort=V('E2 training subset 43 of the %s LoRA target (L7 capture of paired EAGLE features)' % dom, '%s/README.md s3 (Part A/B); replication of eagle_repeats subset 43' % pkg),
                  n_examples=V(s.get('examples'), src_s), subset_seed=V('subset 43; seed %s' % s.get('seed'), src_s),
                  lr=V(s.get('lr'), src_s), epochs=V(s.get('epochs'), src_s), updates=V(len(s.get('history', [])) and s['history'][-1].get('total'), src_s + ' history[-1].total'),
                  global_batch=V(s.get('reduction'), src_s + ' reduction'), schedule=V(None, ''), seed=V(s.get('seed'), src_s),
                  trainable_params=V(s.get('trainable_parameters'), src_s), wall_seconds=V(round(s['training_seconds'], 1) if s.get('training_seconds') else None, src_s),
                  gpus=V('world_size %s' % s.get('world_size') if s.get('world_size') else None, src_s), package_manifest_sha256=man,
                  repo_commit=repo_commit('rebuttal/runs/' + pkg), bundle_sha256=V((bund if isinstance(bund, str) else compact(bund, 300)) if bund else None, 'provenance/fit_%s_%s_<job>.json' % (arm, dom)),
                  used_in=V('L7 EAGLE-3 drafter LoRA vs maps (rebuttal)', '%s/README.md' % pkg), reviewer_item=V('aBh8 W1', '%s/README.md' % pkg),
                  eval_result=V(ev, ''), eval_source=V(evs, ''),
                  release=V('fit gate release + export audit passed (%s)' % rel.get('time_utc', ''), '%s/validation/fit_%s_%s_release.json; audit/export_%s_%s.json' % (pkg, arm, dom, arm, dom)))
            if r.f['schedule']['value'] == NR:
                r.f['schedule'] = V('paper EAGLE trainer schedule (not restated in the fit summary)', '%s/README.md s2.2 ("everything else is the paper trainer")' % pkg)
            last = (s.get('history') or [{}])[-1]
            if 'lr' in last:
                r.notes.append('history[-1] = %s' % compact(last, 300))
            RUNS.append(r)


def node09_metadata():
    """Packages whose weights live only on node09 scratch: listed (not copied) because node09 is not reachable from a
    node08 job and a cross-node transfer was not permitted in the build session."""
    # E9 full fits (node09)
    dflash_lora_target_pkg('e9_new_targets_20261107', RUNS09, e9_study, 'plan E9 (see package README reviewer table)', node_ok=False)
    # E3b (node09)
    fivew_refit_pkg('e3b_t2_mixed_20261107', RUNS09, False, ['T2_subsetmixed_20261107_fivew'], 'E3b T2 mixed-domain fit (rebuttal)',
                    'see e3b README reviewer table', 'T2', 'mixed-domain T2 cohort (see e3b README / cohort_selection.json)',
                    lambda base, rid: next(((p, maybe(p)) for p in [os.path.join(base, 'validation', 'export_release.json')] if os.path.exists(p)), (None, None)))
    # E4 (node09)
    pkg = 'e4_baselines_auf_20261107'
    base = os.path.join(RUNS09, pkg)
    if os.path.isdir(base):
        for d in sorted(glob.glob(os.path.join(base, 'runs', 'fit', '*', '*', 's*'))):
            meth, dom, seed = d.split('/')[-3:]
            rc = maybe(os.path.join(d, 'e4_receipt.json'))
            r = Run('rebuttal', pkg, '%s__%s__%s' % (meth, dom, seed), status='node09_not_copied')
            for f in sorted(glob.glob(os.path.join(d, '**', '*.pt'), recursive=True)):
                r.weight(f, os.path.relpath(f, d), 'trained module (%s)' % os.path.basename(f), 'torch')
            for name in ('e4_fit.json', 'e4_receipt.json', 'run_contract.json', 'rebind.json'):
                r.record(os.path.join(d, name))
            r.set(used_in=V('E4 baselines with the AUF objective (rebuttal)', '%s/README.md' % pkg),
                  release=V('e4_receipt present' if rc else None, '%s/runs/fit/%s/%s/%s/e4_receipt.json' % (pkg, meth, dom, seed)))
            r.notes.append('node09-resident; full provenance in the E4 package records (e4_fit.json, e4_receipt.json, run_contract.json).')
            RUNS.append(r)
        exclude(pkg, 'runs/fit_pf/* (preflight fits)', len(glob.glob(os.path.join(base, 'runs', 'fit_pf', '*', '*', 's*'))), 'preflight fits')
        exclude(pkg, 'runs/capture* (features/target hidden states)', 1, 'feature caches (~600 GB)')
        exclude(pkg, 'partner/* (partner intake: modules/, modules_relayspec/, model_staging/adapters/)', 1, 'partner hand-off copies and third-party target adapters; see E4 README')

# ------------------------------------------------------------------------------------------------- paper-era spec

def paper_from_spec():
    spec = maybe(os.path.join(WP, 'paper_spec.json'))
    if not spec:
        print('WARNING: paper_spec.json missing; paper-era entries skipped', file=sys.stderr)
        return
    destl = L08 + DEST[len(J08):]
    for e in spec['runs']:
        r = Run('paper', e['group'], e['run_id'], status=e.get('status', 'copy'))
        if e.get('status_local'):
            # local-repo-only weight: uploaded straight into its final place (upload_local.sh); verified in place
            r.status = 'copy' if all(os.path.exists(os.path.join(destl, r.dest_dir, f['dest'])) for f in e['files']) else 'local_pending'
            r.notes.append('Weight uploaded from the local repo (%s); sha256 checked against the local file.' % ', '.join(f['src'].replace('/home/yashas/spec_decode/', '') for f in e['files']))
        for f in e['files']:
            src = os.path.expanduser(f['src'])
            if e.get('status_local'):
                src = os.path.join(destl, r.dest_dir, f['dest'])
            r.weight(src, f['dest'], f['role'], f['format'], f.get('expected_sha256'), f.get('expected_source'),
                     companion=f.get('companion', False), tar_member=f.get('tar_member'))
            if f.get('tar_member'):
                r.files[-1]['bytes'] = f.get('bytes')
            if e.get('status_local'):
                r.files[-1]['local_src'] = f['src']
                if r.files[-1]['bytes'] is None:
                    r.files[-1]['bytes'] = f.get('bytes')
        for rec in e.get('records', []):
            src = os.path.expanduser(rec['src'])
            if src.startswith('local:'):
                src = local(src[6:])
            if not r.record(src, rec.get('dest')):
                r.notes.append('record not found at build time: %s' % rec['src'])
        for k, v in e.get('fields', {}).items():
            r.f[k] = V(v[0], v[1]) if isinstance(v, list) else V(v, '')
        if 'repo_path' in e:
            r.f['repo_commit'] = repo_commit(e['repo_path'])
        r.notes += e.get('notes', [])
        RUNS.append(r)
    for x in spec.get('excluded', []):
        exclude(x['group'], x['what'], x['count'], x['reason'])

# --------------------------------------------------------------------------------------------------- rendering

def md_escape(s):
    return str(s).replace('|', '\\|').replace('\n', ' ')


def training_md(r):
    L = ['# %s' % r.run_id, '', '- Package entry: `%s/`' % r.dest_dir, '- Category: %s; experiment/package: `%s`' % (r.category, r.group),
         '- Status: %s' % {'copy': 'included (weights copied and sha256-verified)', 'node09_not_copied': 'NOT COPIED: weights live only on node09 scratch (listed for completeness)',
                          'local_pending': 'PENDING UPLOAD from the local repo (not yet in this directory)'}.get(r.status, r.status), '',
         '## Weight files', '', '| file | role | format | bytes | recorded sha256 (source) |', '|---|---|---|---:|---|']
    for f in r.files:
        L.append('| `%s` | %s | %s | %s | %s |' % (f['dest'], md_escape(f['role']), md_escape(f['format']), f['bytes'] if f['bytes'] is not None else '?',
                                                  ('`%s` (%s)' % (f['expected_sha256'], md_escape(f['expected_source']))) if f.get('expected_sha256') else 'none recorded'))
    L += ['', 'The sha256 of every copied file is in `SHA256SUMS` next to this file (computed from the source and re-checked on the copy).', '',
          '## How it was trained (facts from records; "not recorded" = no record states it)', '', '| field | value | source |', '|---|---|---|']
    for k in FIELDS:
        v = r.f[k]
        L.append('| %s | %s | %s |' % (k, md_escape(v['value']), md_escape(v['source'])))
    L += ['', '## Training records (verbatim copies)', '']
    L += ['- `%s`' % x['dest'] for x in r.records] or ['- none']
    if r.notes:
        L += ['', '## Notes', ''] + ['- %s' % n for n in r.notes]
    gaps = [k for k in FIELDS if r.f[k]['value'] == NR]
    L += ['', '## Provenance gaps', '', ('Fields not recorded: ' + ', '.join(gaps)) if gaps else 'none', '']
    return '\n'.join(L)


INDEX_COLS = ['id', 'run_id', 'category', 'group', 'status', 'rel_path', 'file_role', 'format', 'bytes', 'recorded_sha256',
              'recorded_sha256_source'] + FIELDS + ['provenance_gaps']


def index_rows(r):
    rows = []
    gaps = ';'.join(k for k in FIELDS if r.f[k]['value'] == NR)
    for f in r.files:
        if f['companion']:
            continue
        row = dict(id='%s/%s' % (r.id, f['dest']), run_id=r.run_id, category=r.category, group=r.group, status=r.status,
                   rel_path=('%s/%s' % (r.dest_dir, f['dest'])) if r.status == 'copy' else '',
                   file_role=f['role'], format=f['format'], bytes=f['bytes'], recorded_sha256=f.get('expected_sha256') or '',
                   recorded_sha256_source=f.get('expected_source') or '', provenance_gaps=gaps)
        for k in FIELDS:
            row[k] = r.f[k]['value']
        rows.append(row)
    return rows


def write_readme(rows):
    tpl = open(os.path.join(WP, 'readme_template.md')).read()
    agg = {}
    for r in RUNS:
        k = (r.category, r.group, r.status)
        a = agg.setdefault(k, [0, 0, 0])
        a[0] += 1
        a[1] += sum(1 for f in r.files if not f['companion'])
        a[2] += sum(f['bytes'] or 0 for f in r.files)
    lines = ['| category | experiment / package | runs | weight files | GB | status |', '|---|---|---:|---:|---:|---|']
    tot = [0, 0, 0]
    for k in sorted(agg):
        a = agg[k]
        lines.append('| %s | `%s` | %d | %d | %.2f | %s |' % (k[0], k[1], a[0], a[1], a[2] / 1e9, {'copy': 'included', 'node09_not_copied': '**listed only (node09; not copied)**', 'local_pending': '**pending upload from the local repo**'}.get(k[2], k[2])))
        if k[2] == 'copy':
            tot = [tot[0] + a[0], tot[1] + a[1], tot[2] + a[2]]
    lines.append('| **included total** | | **%d** | **%d** | **%.2f** | |' % (tot[0], tot[1], tot[2] / 1e9))
    n09 = [r for r in RUNS if r.status == 'node09_not_copied']
    node09 = ''
    if n09:
        g = {}
        for r in n09:
            g.setdefault(r.group, []).append(r)
        node09 = ('**Listed but not copied: weights that live only on node09 scratch** (%d runs, %.1f GB). node09 scratch is not mounted '
                  'inside node08 jobs, and no cross-node transfer was permitted when this package was built. Their rows are in '
                  '`INDEX.csv` (status `node09_not_copied`, empty `rel_path`) with source paths in `index.json`; copy them later '
                  'with a node09-side job if needed:\n\n' % (len(n09), sum(f['bytes'] or 0 for r in n09 for f in r.files) / 1e9))
        for grp, rs in sorted(g.items()):
            node09 += '* `%s` (node09 `/tmp/yashas.kotre/spec_decode/rebuttal/runs/%s/`): %d runs: %s\n' % (grp, grp, len(rs), ', '.join(x.run_id for x in rs))
    ex = ['| experiment / package | what | count | reason |', '|---|---|---:|---|']
    for e in EXCLUDED:
        ex.append('| `%s` | %s | %s | %s |' % (e['group'], md_escape(e['what']), e['count'], md_escape(e['reason'])))
    gap_count = {}
    for r in RUNS:
        if r.status != 'copy':
            continue
        for k in FIELDS:
            if r.f[k]['value'] == NR:
                gap_count.setdefault(k, set()).add(r.group)
    gaps = ['| field | runs missing it | experiments / packages |', '|---|---:|---|']
    for k in FIELDS:
        if k in gap_count:
            n = sum(1 for r in RUNS if r.status == 'copy' and r.f[k]['value'] == NR)
            gaps.append('| %s | %d | %s |' % (k, n, ', '.join(sorted(gap_count[k]))))
    txt = (tpl.replace('{BUILT}', time.strftime('%Y-%m-%d %H:%M %Z')).replace('{COUNTS}', '\n'.join(lines))
           .replace('{COLUMNS}', ', '.join('`%s`' % c for c in INDEX_COLS)).replace('{NODE09}', node09)
           .replace('{EXCLUDED}', '\n'.join(ex)).replace('{GAPS}', '\n'.join(gaps) if len(gaps) > 2 else 'none'))
    with open(os.path.join(OUT, 'README.md'), 'w') as f:
        f.write(txt)


def main():
    import shutil
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, 'TRAINING'), exist_ok=True)
    paper_from_spec()
    dflash_lora_target_pkg('l1_lora_sweep_20261107', RUNS08, l1_study, 'aBh8 W1; UbxB W1/Q1; 24zd W1/Q1')
    dflash_lora_target_pkg('l1b_lowrank_maps_20261107', RUNS08, l1b_study, 'aBh8 W1 (see L1b README)')
    dflash_lora_target_pkg('l45_maps_vs_lora_20261107', RUNS08, l45_study, 'aBh8 W1')
    l6_pkg()
    l7_pkg()
    t1o_pkg()
    fivew_refit_pkg('e2b_t2_refit_20261107', RUNS08, True, ['T2_subsetmatched_codealpaca_20260922_fivew'],
                    'E2b one T2 refit with the frozen recipe, evaluated on fresh cohorts (rebuttal)', 'UbxB Q2; 24zd Q3', 'T2',
                    'T2 matched-domain CodeAlpaca cohort (16,384 records; paper manifest digest 63d6d559, collection 61575f88 regenerated)', e2b_receipt)
    fivew_refit_pkg('e3_t4_mixed_20261107', RUNS08, True, ['T4_subsetmixed_20261107_fivew'],
                    'E3 T4 mixed-domain fit (rebuttal)', 'see E3 README reviewer table', 'T4',
                    'T4 mixed-domain cohort: 16,384 items = 5,462 / 5,461 / 5,461 (math / CodeAlpaca / chat) from the released collections', e3_receipt)
    node09_metadata()
    # e2b/e3 eval results
    for r in RUNS:
        if r.group == 'e2b_t2_refit_20261107':
            s = maybe(local('rebuttal/runs/e2b_t2_refit_20261107/summary.json')) or {}
            if s:
                r.set(eval_result=V(compact({'refit': s.get('refit'), 'fresh': s.get('fresh')}, 900), 'rebuttal/runs/e2b_t2_refit_20261107/summary.json refit, fresh'))
        if r.group == 'e3_t4_mixed_20261107':
            s = maybe(local('rebuttal/runs/e3_t4_mixed_20261107/results/summary.json')) or {}
            if s:
                r.set(eval_result=V(compact([{k: c.get(k) for k in ('cell', 'x_native', 'mapped_tau', 'native_tau', 'mapped_passes')} for c in s.get('cells', [])], 900),
                                    'rebuttal/runs/e3_t4_mixed_20261107/results/summary.json cells'))
    for r in RUNS:
        if r.f['eval_source']['value'] == NR and r.f['eval_result']['value'] != NR and r.f['eval_result']['source']:
            r.f['eval_source'] = V(r.f['eval_result']['source'], 'eval_result source')
    plan = dict(built=time.strftime('%Y-%m-%dT%H:%M:%S%z'), dest=DEST, runs=[r.to_json() for r in RUNS], excluded=EXCLUDED)
    for r in RUNS:
        with open(os.path.join(OUT, 'TRAINING', r.id.replace('/', '__') + '.md'), 'w') as f:
            f.write(training_md(r))
    rows = [row for r in RUNS for row in index_rows(r)]
    with open(os.path.join(OUT, 'INDEX.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLS)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    with open(os.path.join(OUT, 'index.json'), 'w') as f:
        json.dump(dict(built=plan['built'], runs=[dict(r.to_json(), training_md='%s/TRAINING.md' % r.dest_dir) for r in RUNS], excluded=EXCLUDED), f, indent=1)
    with open(os.path.join(OUT, 'plan.json'), 'w') as f:
        json.dump(plan, f, indent=1)
    write_readme(rows)
    by = {}
    for r in RUNS:
        k = (r.category, r.group, r.status)
        n, b = by.get(k, (0, 0))
        by[k] = (n + 1, b + sum(x['bytes'] or 0 for x in r.files))
    tot = 0
    for k in sorted(by):
        print('%-9s %-48s %-18s runs=%4d  %8.2f GB' % (k[0], k[1], k[2], by[k][0], by[k][1] / 1e9))
        if k[2] != 'node09_not_copied':
            tot += by[k][1]
    print('TOTAL to copy: %.2f GB, runs=%d (all), index rows=%d' % (tot / 1e9, len(RUNS), len(rows)))
    old = OUT_FINAL + '.old'
    if os.path.exists(old):
        shutil.rmtree(old)
    if os.path.exists(OUT_FINAL):
        os.rename(OUT_FINAL, old)
    os.rename(OUT, OUT_FINAL)
    missing = [(r.id, f['login_src']) for r in RUNS for f in r.files if r.status == 'copy' and f['bytes'] is None and not f.get('tar_member')]
    if missing:
        print('MISSING SOURCES:', len(missing))
        for m in missing[:30]:
            print('  ', m)


if __name__ == '__main__':
    main()
