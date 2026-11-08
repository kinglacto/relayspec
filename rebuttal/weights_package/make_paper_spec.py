#!/usr/bin/env python3
"""Run LOCALLY. Writes paper_spec.json (paper-era + local exploration weights) and local_extra_records.txt for
stage_local.sh. Every field comes from a record file named in its source. Facts only; missing -> "not recorded".

Inputs: the local repo (/home/yashas/spec_decode), the small backup records fetched to $BACKUP_REC (summary/export/
contract JSON of the backup fits, read-only copies), and the Turing paths of the weight files (home stages, backup copy).
Local-only weights get status 'local_pending' until uploaded into the destination (see upload_local.sh)."""
import glob, hashlib, json, os, sys

R = '/home/yashas/spec_decode'
E = R + '/experiments'
HERE = os.path.dirname(os.path.abspath(__file__))
BREC = os.environ.get('BACKUP_REC', '/tmp/claude-1000/-home-yashas-spec-decode/21fb1e72-e09d-480d-94b9-cfda34abfae5/scratchpad/weights_package/backup_records')
BK = '/scratch/node08/yashas.kotre/shared/rebuttal_backup_20261006/node09/spec_decode/experiments'   # login view
HM = '/home/yashas.kotre/spec_decode'
DESTL = '/scratch/node08/yashas.kotre/shared/relayspec_trained_weights_20261108'                   # login view of DEST
NR = None
extra = set()      # local repo files (relative) to stage as records


def rj(p):
    return json.load(open(p))


def mb(p):
    try:
        return rj(p)
    except Exception:
        return None


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def rec_local(rel, dest=None):
    if os.path.exists(os.path.join(R, rel)):
        extra.add(rel)
        return dict(src='local:' + rel, dest=dest or os.path.basename(rel))
    return None


def F(v, s):
    return [v, s]


DFLASH4B = 'z-lab/Qwen3-4B-DFlash-b16 (staged as model_staging/dflash_qwen3_4b/draft)'
EAGLE4B = 'AngelSlim/Qwen3-4B_eagle3 (staged as model_staging/eagle3_qwen3_4b)'
TGT = {'math': 'Qwen/Qwen3-4B + target LoRA witcheer/qwen3-4b-gsm8k-grpo (GSM8K)',
       'kicad': 'Qwen/Qwen3-4B + target LoRA AbijahKaj/qwen3-4b-kicad-netlist (KiCad)',
       'nanocoder': 'Qwen/Qwen3-4B + target LoRA usernamebetter/nanocoder-v1 (NanoCoder)'}
MSRC = 'model_staging/*/manifest.json + download_manifest.json (local repo)'
runs, excluded = [], []
BW = set(l.split('\t')[1].strip() for l in open(os.path.join(os.path.dirname(BREC), 'backup_weights.tsv')))   # backup weight inventory


def fivew_backup(group, run_id, exp_sha, exp_src, fields, recs, notes=()):
    d = '%s/%s/fits/%s' % (BK, group, run_id)
    lb = '%s/%s/fits/%s' % (BREC, group, run_id)
    files = [dict(src=d + '/export/overrides.safetensors', dest='export/overrides.safetensors', role='evaluated export: folded fc.weight',
                  format='folded fc.weight (safetensors BF16, key fc.weight)', expected_sha256=exp_sha, expected_source=exp_src)]
    if os.path.exists(lb + '/export/export.json'):
        files.append(dict(src=d + '/export/export.json', dest='export/export.json', role='export metadata', format='json', companion=True))
    inv = 'node09/spec_decode/experiments/%s/fits/%s/' % (group, run_id)
    if inv + 'interface.pt' in BW:
        files.append(dict(src=d + '/interface.pt', dest='interface.pt', role='interface bundle {initial, fusion (frozen fc), maps}', format='map tensors (torch dict)'))
    for i in range(5):
        if inv + 'stream_%d.pt' % i in BW:
            files.append(dict(src=d + '/stream_%d.pt' % i, dest='stream_%d.pt' % i, role='per-stream solved map {W, diagnostics}', format='map tensors (torch, FP64)'))
    rl = []
    for name in ('summary.json', 'progress.json', 'contract.json', 'objective_diagnostics.json'):
        if os.path.exists(lb + '/' + name):
            rl.append(dict(src=d + '/' + name, dest=name))
    rl += [x for x in recs if x]
    runs.append(dict(group=group, run_id=run_id, files=files, records=rl, fields=fields, repo_path='experiments/' + group, notes=list(notes)))


def backup_summary(group, run_id):
    return mb('%s/%s/fits/%s/summary.json' % (BREC, group, run_id)) or {}


# ------------------------------------------------------------------ T1 matched-domain fits (paper_expansion_20260919)
e2a = {}
for line in open(R + '/rebuttal/runs/e2a_fresh_transfer_20261106/checkpoint_sha256.txt'):
    s, p = line.split()
    e2a[p.split('/fits/')[1].split('/')[0]] = s
E2A_SRC = 'rebuttal/runs/e2a_fresh_transfer_20261106/checkpoint_sha256.txt'
robT1 = rj(E + '/dflash_matched_domain_20260922/results/robustness_summary.json')
expd = rj(R + '/ICLR_v2/audit/expansion_data.json')['domain']
p1 = mb(E + '/p1_code_pairing_20260925/summary.json') or {}
T1_REC_COMMON = [rec_local('experiments/dflash_matched_domain_20260922/README.md', 'experiment_README.md'),
                 rec_local('experiments/dflash_matched_domain_20260922/launch_receipt.json'),
                 rec_local('experiments/dflash_matched_domain_20260922/results/robustness_summary.json'),
                 rec_local('experiments/dflash_matched_domain_20260922/setup/data_contract.json'),
                 rec_local('experiments/dflash_phase2_20260913/configs/T1.json', 'pair_config_T1.json'),
                 rec_local('experiments/paper_expansion_20260919/fit_cross.py', 'fit_cross.py'),
                 rec_local('matched_domain_robustness.md'),
                 rec_local('experiment_logs/2026-09-23_dflash_matched_domain_robustness.md')]
for dom, src_name in (('chat', 'openbmb/UltraFeedback (sharegpt.jsonl, revision 40b43656)'), ('codealpaca', 'HuggingFaceH4/CodeAlpaca_20K (revision 798c567f)')):
    for i, seed in enumerate((20260922, 20260923, 20260924)):
        rid = 'T1_subsetmatched_%s_%d_fivew' % (dom, seed)
        s = backup_summary('paper_expansion_20260919', rid)
        cp = [c for c in robT1['checkpoints'] if c['domain'] == dom and c['checkpoint_seed'] == seed]
        ev = []
        if cp:
            c = cp[0]
            ev.append('%d passes: mean request TPS %.2f (sd %.2f), acceptance tau %.4f [experiments/dflash_matched_domain_20260922/results/robustness_summary.json checkpoints]' % (c['passes'] if isinstance(c['passes'], int) else len(c['passes']), c['mean_request_tps_mean'], c['mean_request_tps_sample_std'], c['acceptance_mean']))
        ps = expd.get('T1/' + dom, {}).get('per_seed')
        if ps:
            ev.append('x native %.4f (seed %d of %s) [ICLR_v2/audit/expansion_data.json domain.T1/%s.per_seed]' % (ps[i], seed, expd['T1/' + dom]['seeds'], dom))
        man = 'experiments/dflash_matched_domain_20260922/manifests/T1_matched_%s%s.json' % (dom, '' if seed == 20260922 else '_%d' % seed)
        mans = [x for x in [os.path.join(R, 'experiments/dflash_matched_domain_20260922/manifests/T1_matched_%s%s.json' % (dom, '' if seed == 20260922 else '_%d' % seed))] if os.path.exists(x)]
        rels = glob.glob(E + '/paper_expansion_20260919/validation/%s_release.json' % rid)
        recs = list(T1_REC_COMMON) + [rec_local(os.path.relpath(x, R)) for x in rels]
        fields = dict(
            drafter_model=F(DFLASH4B, 'experiments/dflash_phase2_20260913/configs/T1.json'), drafter_family=F('DFlash', 'configs/T1.json'),
            target=F('Qwen/Qwen3-8B (T1: Qwen3-8B target <- Qwen3-4B DFlash drafter; layers 1/9/17/25/33)', 'experiments/dflash_phase2_20260913/configs/T1.json'),
            method=F('five per-stream cross-model maps W_i (2560x4096) folded into fc.weight (fit_cross.py, kind fivew)', 'experiments/paper_expansion_20260919/fit_cross.py; export.json kind'),
            init=F('five seeded Xavier 2560x4096 maps (canonical T1 recipe statement; not restated in a per-fit record)', 'experiments/mixed_fit_t1_20260925/README.md'),
            objective=F('Eq. 5: normalized per-stream reconstruction MSE + fused-context MSE on 25% of prompt+response positions', 'fit_cross.py; experiment_logs/2026-09-23_dflash_matched_domain_robustness.md'),
            data_cohort=F('T1 matched-domain %s cohort: %s; prompts <= 1,024 tokens; Qwen3-8B vLLM BF16 greedy rollouts, response cap 4,096' % (dom, src_name), 'experiments/dflash_matched_domain_20260922/README.md; launch_receipt.json'),
            n_examples=F(16384, 'experiments/dflash_matched_domain_20260922/README.md'),
            subset_seed=F('selection seed %d; init/shuffle/rollout/position seeds 42' % seed, 'experiments/dflash_matched_domain_20260922/README.md'),
            data_manifest_sha=F(('sha256 of %s = %s (file sha computed at build; fit-time digest is inside the fit contract)' % (os.path.relpath(mans[0], R), sha(mans[0]))) if mans else None, 'manifest file'),
            lr=F(0.001, 'fit_cross.py; experiment log 2026-09-23'), updates=F(s.get('updates', 6144), ('backup summary.json' if s else 'experiment log 2026-09-23 (3 epochs = 6,144 updates)')),
            epochs=F(3, 'experiment log 2026-09-23'), global_batch=F('8 (2 GPUs x microbatch 2 x accumulation 2)', 'fit_cross.py; experiment log 2026-09-23'),
            schedule=F('AdamW, weight decay 0; 5% warmup then cosine; clip 1; final checkpoint', 'fit_cross.py; experiment log 2026-09-23'),
            seed=F(42, 'experiments/dflash_matched_domain_20260922/README.md (torch.manual_seed(42))'),
            trainable_params=F('52,428,800 (canonical T1 recipe statement)', 'experiments/mixed_fit_t1_20260925/README.md'),
            wall_seconds=F(round(s['training_seconds'], 1) if s.get('training_seconds') else None, 'backup fits/%s/summary.json training_seconds' % rid),
            gpu_hours=F(round(s['training_gpu_hours'], 4) if s.get('training_gpu_hours') else None, 'backup fits/%s/summary.json' % rid),
            gpus=F('2', 'fit_cross.py / experiment log (global batch 8 = 2 GPUs x 2 x 2)'),
            code=F('fit_cross.py (git-tracked; sha256 of the committed file %s); fit-time code is hashed into the fit contract %s' % (sha(E + '/paper_expansion_20260919/fit_cross.py'), s.get('contract', '(contract in release JSON)')), 'local repo file; backup summary.json contract'),
            used_in=F('Table 3 tab:same-domain (T1 in-domain); Figure 2(b) + Table 11 tab:fig2b; Table 10 tab:x-domain (iterative column); Table 17 tab:theory-residual', 'ICLR_v2/build_expansion.py, build_figures.py, sections/theory.tex (via ICLR_v2/main.aux)'),
            reviewer_item=F('reused in rebuttal E2a (fresh cohorts): UbxB W2/Q2; 24zd W2/Q3', 'rebuttal/plan.md s2-3.2'),
            eval_result=F(' | '.join(ev) if ev else None, ''),
            release=F('paper fit release %s' % ('present' if rels else 'not present locally'), ', '.join(os.path.relpath(x, R) for x in rels) or ''))
        if dom == 'codealpaca' and p1:
            try:
                f = p1['T1']['lcb_indomain']['fits']
                fields['eval_result'][0] = (fields['eval_result'][0] or '') + ' | LiveCodeBench in-domain fits (seed order per pf/lcb_T1_codealpaca*): %s [experiments/p1_code_pairing_20260925/summary.json T1.lcb_indomain.fits]' % json.dumps(f)[:300]
            except Exception:
                pass
        notes = []
        if not s:
            notes.append('No summary.json survives for this fit (the backup holds only export/overrides.safetensors); wall time and per-fit loss history are not recorded.')
        fivew_backup('paper_expansion_20260919', rid, e2a.get(rid), E2A_SRC, fields, recs, notes)

# ------------------------------------------------------------------------------ T4 NuminaMath subsets 43/44
chk = {it['run']: it for it in rj(E + '/paper_expansion_20260919/validation/T4_full_fit_check.json')['items']}
ccp = rj(E + '/paper_expansion_20260919/results/cross_checkpoint_progress.json')
for sub in ('43', '44'):
    rid = 'T4_subset%s_fivew' % sub
    s = backup_summary('paper_expansion_20260919', rid)
    it = chk.get(rid, {})
    ev = []
    for c in ccp['complete_cases']:
        if c.get('pair') != 'T4':
            continue
        for ck in c.get('checkpoints', []):
            if ck.get('checkpoint_sha') == e2a.get(rid):
                ev.append('%s T=%s: %d passes, mean request TPS %.2f, x native %.4f, tau %.3f' % (c.get('task'), c.get('temperature'), ck.get('n_timing_passes') or 0, ck['mean_request_tps'], ck['speedup_vs_native'], ck['average_acceptance']))
    fields = dict(
        drafter_model=F(DFLASH4B, 'experiments/dflash_phase2_20260913/configs/T4.json'), drafter_family=F('DFlash', 'configs/T4.json'),
        target=F('unsloth/Llama-3.1-8B-Instruct (T4; target layers 1/8/15/22/29; tokenizer bridge sequence_bridge_source_labels)', 'experiments/dflash_phase2_20260913/configs/T4.json'),
        method=F('five per-stream cross-model maps W_i (2560x4096) folded into fc.weight (fit_cross.py)', 'paper_expansion_20260919/validation/T4_full_fit_check.json recipe'),
        init=F('fresh Xavier, seed 42', 'experiments/dflash_phase2_20260913/configs/T4.json'),
        objective=F(chk and rj(E + '/paper_expansion_20260919/validation/T4_full_fit_check.json')['recipe'], 'paper_expansion_20260919/validation/T4_full_fit_check.json recipe'),
        data_cohort=F('AI-MO/NuminaMath-CoT (revision 9d8d210c, first shard) training subset %s; response cap %s; position fraction %s' % (sub, it.get('response_cap'), it.get('fraction')), 'paper_expansion_20260919/source_pool_inventory.json; T4_full_fit_check.json'),
        n_examples=F(it.get('count'), 'T4_full_fit_check.json items.count'), subset_seed=F('subset %s; optimizer/anchor seeds unchanged (42)' % sub, 'T4_full_fit_check.json recipe'),
        data_manifest_sha=F(it.get('manifest_sha'), 'paper_expansion_20260919/validation/T4_full_fit_check.json items.manifest_sha'),
        lr=F(0.001, 'T4_full_fit_check.json recipe'), updates=F(s.get('updates'), 'backup summary.json'), epochs=F(3, 'T4_full_fit_check.json recipe'),
        global_batch=F('8 (two GPUs)', 'T4_full_fit_check.json recipe'), schedule=F(None, ''), seed=F(42, 'configs/T4.json'),
        trainable_params=F(None, ''), wall_seconds=F(round(s['training_seconds'], 1) if s.get('training_seconds') else None, 'backup summary.json'),
        gpu_hours=F(round(s['training_gpu_hours'], 4) if s.get('training_gpu_hours') else None, 'backup summary.json'),
        gpus=F('2 (node09; jobs 36157/36158)', 'paper_expansion_20260919/validation/e2_launch.json'),
        code=F('source_hashes of 44 files + config_sha %s in T4_full_fit_check.json; code bundle sha256 per prepared_code_staging.json' % it.get('config_sha'), 'paper_expansion_20260919/validation/T4_full_fit_check.json; prepared_code_staging.json'),
        bundle_sha256=F((mb(E + '/paper_expansion_20260919/validation/prepared_code_staging.json') or {}).get('bundle_sha256'), 'paper_expansion_20260919/validation/prepared_code_staging.json bundle_sha256'),
        used_in=F('Table 3 tab:same-domain (T4 NuminaMath, 3-fit means); Table 4 tab:cross-domain; Table 7 tab:x-e4bridge; Table 16 tab:fit-times', 'ICLR_v2/build_expansion.py, build_e4.py, build_costs.py'),
        reviewer_item=F('reused in rebuttal E2a/E3/E5/E6/L6 per rebuttal/plan.md s2', 'rebuttal/plan.md s2'),
        eval_result=F(' | '.join(ev) if ev else 'see experiments/paper_expansion_20260919/results/cross_checkpoint_progress.json complete_cases (pair T4, checkpoint sha %s)' % e2a.get(rid), 'experiments/paper_expansion_20260919/results/cross_checkpoint_progress.json'),
        release=F('T4 full-fit check passed; export audit full_export_audit_36159.json', 'paper_expansion_20260919/validation/T4_full_fit_check.json'))
    recs = [rec_local('experiments/paper_expansion_20260919/validation/T4_full_fit_check.json'),
            rec_local('experiments/paper_expansion_20260919/validation/T4_full_fit_manual_review.json'),
            rec_local('experiments/paper_expansion_20260919/validation/full_export_audit_36159.json'),
            rec_local('experiments/paper_expansion_20260919/validation/e2_launch.json'),
            rec_local('experiments/paper_expansion_20260919/validation/prepared_code_staging.json'),
            rec_local('experiments/dflash_phase2_20260913/configs/T4.json', 'pair_config_T4.json'),
            rec_local('experiments/paper_expansion_20260919/README.md', 'experiment_README.md'),
            rec_local('experiments/paper_expansion_20260919/fit_cross.py', 'fit_cross.py')]
    fivew_backup('paper_expansion_20260919', rid, e2a.get(rid), E2A_SRC, fields, recs)

# ------------------------------------------------------------------------ T4 matched-domain (0922 + seed extension)
t24 = rj(E + '/dflash_matched_domain_t2_t4_20260923/results/summary.json')
robT4 = rj(E + '/dflash_matched_domain_seed_extension_t2_t4_20260924/results/robustness_summary.json')
train = t24.get('training', {})
for dom in ('chat', 'codealpaca'):
    for i, seed in enumerate((20260922, 20260923, 20260924)):
        group = 'dflash_matched_domain_t2_t4_20260923' if seed == 20260922 else 'dflash_matched_domain_seed_extension_t2_t4_20260924'
        rid = 'T4_subsetmatched_%s_%d_fivew' % (dom, seed)
        s = backup_summary(group, rid)
        cp = [c for c in robT4['checkpoints'] if c.get('pair') == 'T4' and c['domain'] == dom and c['checkpoint_seed'] == seed]
        ev = []
        if cp:
            c = cp[0]
            ev.append('3 passes: mean request TPS %.3f, tau %.4f [experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/results/robustness_summary.json]' % (c['mean_request_tps_mean'], c['acceptance_mean']))
        ps = expd.get('T4/' + dom, {}).get('per_seed')
        if ps:
            ev.append('x native %.4f [ICLR_v2/audit/expansion_data.json domain.T4/%s.per_seed[%d]]' % (ps[i], dom, i))
        rels = glob.glob(E + '/%s/validation/%s_release.json' % (group, rid))
        fields = dict(
            drafter_model=F(DFLASH4B, 'configs/T4.json'), drafter_family=F('DFlash', ''), target=F('unsloth/Llama-3.1-8B-Instruct (T4)', 'experiments/dflash_phase2_20260913/configs/T4.json'),
            method=F('five per-stream cross-model maps W_i folded into fc.weight (fit_matched.py wrapping fit_cross.py unchanged)', 'experiments/dflash_matched_domain_t2_t4_20260923/README.md'),
            init=F(train.get('initialization') or train.get('init'), 'dflash_matched_domain_t2_t4_20260923/results/summary.json training'),
            objective=F('Eq. 5 reconstruction on a deterministic 25% of prompt+response positions', 'dflash_matched_domain_t2_t4_20260923/results/summary.json training'),
            data_cohort=F('T4 matched-domain %s cohort (prompt manifests of the T1 matched-domain study; Llama-3.1-8B vLLM BF16 greedy rollouts, seed 42, cap 4,096); selection seed %d' % (dom, seed), 'dflash_matched_domain_t2_t4_20260923/README.md; results/summary.json training_rollouts'),
            n_examples=F(16384, 'dflash_matched_domain_t2_t4_20260923/results/summary.json training'), subset_seed=F('selection seed %d; seed 42' % seed, 'run id; results/summary.json'),
            lr=F(0.001, 'results/summary.json training'), updates=F(s.get('updates', 6144), 'backup summary.json'), epochs=F(3, 'results/summary.json training'),
            global_batch=F('8 (2 GPUs)', 'results/summary.json training'), schedule=F('AdamW betas (0.9, 0.999), eps 1e-8, weight decay 0, clip 1; 5% warmup + cosine; final checkpoint', 'dflash_matched_domain_t2_t4_20260923/results/summary.json training'),
            seed=F(42, 'results/summary.json training'), trainable_params=F(None, ''),
            wall_seconds=F(round(s['training_seconds'], 1) if s.get('training_seconds') else None, 'backup fits/%s/summary.json' % rid),
            gpu_hours=F(round(s['training_gpu_hours'], 4) if s.get('training_gpu_hours') else None, 'backup summary.json'), gpus=F('2', 'results/summary.json training'),
            code=F('fit_matched.py -> fit_cross.py; fit contract %s' % s.get('contract'), 'backup summary.json contract; README'),
            data_manifest_sha=F(s.get('contract'), 'backup summary.json contract (fit contract, includes the manifest)'),
            used_in=F('Table 3 tab:same-domain (T4 in-domain row); Table 10 tab:x-domain (iterative column); Table 17 tab:theory-residual', 'ICLR_v2/build_expansion.py; sections/theory.tex'),
            reviewer_item=F('reused in rebuttal E2a/E3 per rebuttal/plan.md s2', 'rebuttal/plan.md s2'),
            eval_result=F(' | '.join(ev) if ev else None, ''), release=F('fit release present' if rels else 'release JSON not present locally', ', '.join(os.path.relpath(x, R) for x in rels)))
        recs = [rec_local('experiments/%s/README.md' % group, 'experiment_README.md'), rec_local('experiments/dflash_matched_domain_t2_t4_20260923/results/summary.json', 'study_results_summary.json'),
                rec_local('experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/validation/fit_submission.json'),
                rec_local('experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/results/robustness_summary.json'),
                rec_local('experiments/dflash_phase2_20260913/configs/T4.json', 'pair_config_T4.json')] + [rec_local(os.path.relpath(x, R)) for x in rels]
        fivew_backup(group, rid, e2a.get(rid), E2A_SRC, fields, recs)

# ----------------------------------------------------------------------------------- T4 closed-form fits
cf = {(r['pair'], r['domain']): r for r in rj(E + '/dflash_matched_domain_closed_form_20260924/results/partial_summary.json')['results']}
for dom in ('chat', 'codealpaca'):
    rid = 'T4_matched_%s_weighted_feature_ls' % dom
    s = backup_summary('dflash_matched_domain_closed_form_20260924', rid)
    r = cf.get(('T4', dom), {})
    fields = dict(
        drafter_model=F(DFLASH4B, 'export.json base_draft'), drafter_family=F('DFlash', ''), target=F('unsloth/Llama-3.1-8B-Instruct (T4)', 'configs/T4.json'),
        method=F('closed-form record-balanced weighted least squares, five maps %s folded to %s' % (s.get('map_shape'), s.get('folded_shape')), 'backup summary.json; experiments/dflash_matched_domain_closed_form_20260924/README.md'),
        init=F('n/a (closed form)', 'README'), objective=F(s.get('objective'), 'backup summary.json objective'),
        data_cohort=F('T4 matched-domain %s cohort (same-domain), %s records, %s selected positions' % (dom, s.get('records'), s.get('selected_positions')), 'backup summary.json'),
        n_examples=F(s.get('records'), 'backup summary.json'), subset_seed=F('matched-domain cohort (selection seed 20260922 manifest)', 'closed_form README / cases.json'),
        data_manifest_sha=F(s.get('contract'), 'backup summary.json contract'), lr=F('n/a (closed form)', 'README'), updates=F('n/a (closed form)', 'README'), epochs=F('n/a', 'README'),
        global_batch=F('n/a', 'README'), schedule=F('FP64 statistics, BF16 export, rtol %s' % s.get('rtol'), 'backup summary.json'), seed=F('n/a', ''),
        trainable_params=F('5 x %s' % ('x'.join(str(x) for x in s.get('map_shape', [])[1:])), 'backup summary.json map_shape'),
        wall_seconds=F((s.get('timing') or {}).get('total_seconds'), 'backup summary.json timing.total_seconds'), gpu_hours=F(s.get('gpu_hours'), 'backup summary.json'),
        gpus=F('1 x %s (job %s)' % (s.get('gpu_name'), s.get('job_id')), 'backup summary.json'),
        code=F('regression.py (git-tracked; sha256 of committed file %s); solver contract %s' % (sha(E + '/dflash_matched_domain_closed_form_20260924/regression.py'), s.get('contract')), 'local repo; backup summary.json'),
        used_in=F('Table 10 tab:x-domain (closed-form column); Table 17 tab:theory-residual (context error)', 'ICLR_v2/build_expansion.py; sections/theory.tex'),
        reviewer_item=F(None, ''),
        eval_result=F(json.dumps({k: r.get(k) for k in r if k not in ('checkpoint_sha256',)})[:600] if r else None, 'experiments/dflash_matched_domain_closed_form_20260924/results/partial_summary.json results'),
        release=F('full evaluation release (see README / validation)', 'experiments/dflash_matched_domain_closed_form_20260924/validation'))
    recs = [rec_local('experiments/dflash_matched_domain_closed_form_20260924/README.md', 'experiment_README.md'),
            rec_local('experiments/dflash_matched_domain_closed_form_20260924/results/partial_summary.json'),
            rec_local('experiments/dflash_matched_domain_closed_form_20260924/regression.py', 'regression.py'),
            rec_local('experiments/dflash_matched_domain_closed_form_20260924/cases.json')]
    fivew_backup('dflash_matched_domain_closed_form_20260924', rid, r.get('checkpoint_sha256'),
                 'experiments/dflash_matched_domain_closed_form_20260924/results/partial_summary.json checkpoint_sha256', fields, recs)

# --------------------------------------------------------------------------------- Sep-12 LoRA-target assets
man = rj(E + '/dflash_transformers_20260912/assets/manifest.json')
rer = rj(E + '/dflash_transformers_20260912/results/rerun_table.json')
USED = {'maps_full': 'Table 2 tab:main (the "original" of three fits; also Figure 2(a)); Table 25 tab:audit-scalinglora 4096/32 rows; Figure 3; Table 22 tab:objectives-main AUF row; Figure 4 serving bank (via triple_bank.pt)',
        'body_r128': 'Table 26 tab:body-lora (32-anchor column); Figure 3 (dashed)',
        'fusion_delta': 'only the ablation table that build_evidence.py omits from the PDF (not in the PDF)',
        'maps_r28': 'only the ablation table omitted from the PDF (not in the PDF)', 'maps_r56': 'only the ablation table omitted from the PDF (not in the PDF)',
        'maps_r128': 'only the ablation table omitted from the PDF (not in the PDF)'}
for e in man:
    t = e['train']
    dom, var = e['domain'], e['variant']
    rows = [x for x in rer if x.get('domain') == dom and x.get('method') == var]
    ev = json.dumps({k: rows[0].get(k) for k in ('tokens_per_second', 'mean_acceptance_length', 'tps_speedup_vs_ar', 'tps_speedup_vs_native', 'prompts', 'complete')}) if rows else None
    fields = dict(
        drafter_model=F(DFLASH4B, MSRC), drafter_family=F('DFlash', ''), target=F(TGT[dom], MSRC),
        method=F('%s (%s)' % (var, {'maps_full': 'five per-stream maps', 'fusion_delta': 'direct fc update', 'body_r128': 'drafter-body LoRA r128 (asset keeps the 35 LoRA-adapted tensors merged)', 'maps_r28': 'rank-28 maps', 'maps_r56': 'rank-56 maps', 'maps_r128': 'rank-128 maps'}[var]),
                 'experiments/dflash_transformers_20260912/assets/manifest.json variant; pack_assets.py'),
        init=F(t.get('initialization'), 'assets/manifest.json train.initialization'), objective=F('%s; %s anchors/example' % (t.get('objective'), t.get('anchors_per_example')), 'assets/manifest.json train'),
        data_cohort=F('%s LoRA-target AUF32 training set (experiments/dflash_auf32_20260912/setup/%s_train.json)' % (dom, dom), 'experiments/dflash_auf32_20260912/README.md'),
        n_examples=F(t.get('processed_examples'), 'assets/manifest.json train.processed_examples'), subset_seed=F('seed %s' % t.get('seed'), 'assets/manifest.json train.seed'),
        data_manifest_sha=F(None, ''), lr=F('%s (bias LR %s)' % (t.get('lr'), t.get('bias_lr')), 'assets/manifest.json train'), updates=F(t.get('optimizer_steps'), 'assets/manifest.json train.optimizer_steps'),
        epochs=F((t.get('history') or [{}])[-1].get('epoch'), 'assets/manifest.json train.history'),
        global_batch=F('%s GPUs x %s per GPU x accumulation %s' % (t.get('world_size'), t.get('batch_per_gpu'), t.get('gradient_accumulation')), 'assets/manifest.json train'),
        schedule=F('total schedule steps %s; checkpoint %s' % (t.get('total_schedule_steps'), t.get('checkpoint')), 'assets/manifest.json train'), seed=F(t.get('seed'), 'assets/manifest.json train.seed'),
        trainable_params=F(t.get('trainable_parameters'), 'assets/manifest.json train'), wall_seconds=F(round(t['training_seconds'], 1), 'assets/manifest.json train.training_seconds'),
        gpu_hours=F(round(t['training_gpu_hours'], 4), 'assets/manifest.json train'), gpus=F(t.get('world_size'), 'assets/manifest.json train.world_size'),
        code=F('; '.join('%s=%s' % kv for kv in sorted((t.get('source_sha256') or {}).items())), 'assets/manifest.json train.source_sha256'),
        used_in=F(USED[var], 'ICLR_v2 builders via main.aux (research summary of build_*.py)'), reviewer_item=F('L1 reference points (rebuttal/plan.md s2)', 'rebuttal/plan.md s2'),
        eval_result=F(ev, 'experiments/dflash_transformers_20260912/results/rerun_table.json (domain %s, method %s)' % (dom, var)),
        release=F('export_validation.passed = %s' % (e.get('export_validation') or {}).get('passed'), 'assets/manifest.json export_validation'))
    runs.append(dict(group='dflash_transformers_20260912', run_id='%s_%s' % (dom, var),
                     files=[dict(src=HM + '/transformers_20260912_assets/' + e['asset'], dest=e['asset'],
                                 role='evaluated asset: %s' % ('fc.weight only' if var != 'body_r128' else 'merged LoRA-adapted body tensors'),
                                 format='folded fc.weight (safetensors BF16)' if var != 'body_r128' else 'partial drafter state dict (35 LoRA-adapted tensors merged, safetensors)',
                                 expected_sha256=e['sha256'], expected_source='experiments/dflash_transformers_20260912/assets/manifest.json sha256')],
                     records=[x for x in [dict(src=HM + '/transformers_20260912_assets/manifest.json', dest='assets_manifest.json'),
                                          rec_local('experiments/dflash_transformers_20260912/README.md', 'experiment_README.md'),
                                          rec_local('experiments/dflash_transformers_20260912/pack_assets.py'),
                                          rec_local('experiments/dflash_transformers_20260912/results/rerun_table.json'),
                                          rec_local('experiments/dflash_auf32_20260912/README.md', 'auf32_README.md')] if x],
                     fields=fields, repo_path='experiments/dflash_transformers_20260912',
                     notes=['Source export (manifest "source") was %s; that full export does not survive; this asset is its repack by pack_assets.py.' % e['source']]))

# ------------------------------------------------------------------- AUF32 maps_full FP32 checkpoints (local only)
for dom in ('math', 'kicad', 'nanocoder'):
    rel = 'experiments/dflash_auf32_20260912/modules/%s_maps_full/maps_full' % dom
    s = rj(os.path.join(R, rel, 'summary.json'))
    asset = [e for e in man if e['domain'] == dom and e['variant'] == 'maps_full'][0]
    fields = dict(
        drafter_model=F(DFLASH4B, MSRC), drafter_family=F('DFlash', ''), target=F(TGT[dom], MSRC),
        method=F('maps_full: five per-stream maps; this is the FP32 training checkpoint (keys fc.A.0-4 per prepare_banks.py)', 'summary.json variant; dflash_fivew_deployment_20260912/prepare_banks.py'),
        init=F(s.get('initialization'), rel + '/summary.json'), objective=F('%s; %s anchors' % (s.get('objective'), s.get('anchors_per_example')), rel + '/summary.json'),
        data_cohort=F('%s AUF32 training set (setup/%s_train.json)' % (dom, dom), 'experiments/dflash_auf32_20260912/README.md'),
        n_examples=F(s.get('processed_examples'), rel + '/summary.json'), subset_seed=F('seed %s' % s.get('seed'), rel + '/summary.json'),
        lr=F('%s (bias LR %s)' % (s.get('lr'), s.get('bias_lr')), rel + '/summary.json'), updates=F(s.get('optimizer_steps'), rel + '/summary.json'),
        epochs=F((s.get('history') or [{}])[-1].get('epoch'), rel + '/summary.json history'),
        global_batch=F('%s GPUs x %s x accumulation %s' % (s.get('world_size'), s.get('batch_per_gpu'), s.get('gradient_accumulation')), rel + '/summary.json'),
        schedule=F('total schedule steps %s; checkpoint %s' % (s.get('total_schedule_steps'), s.get('checkpoint')), rel + '/summary.json'), seed=F(s.get('seed'), rel + '/summary.json'),
        trainable_params=F(s.get('trainable_parameters'), rel + '/summary.json'), wall_seconds=F(round(s['training_seconds'], 1), rel + '/summary.json'),
        gpu_hours=F(round(s['training_gpu_hours'], 4), rel + '/summary.json'), gpus=F(s.get('world_size'), rel + '/summary.json'),
        code=F('; '.join('%s=%s' % kv for kv in sorted((s.get('source_sha256') or {}).items())), rel + '/summary.json source_sha256'),
        used_in=F('Table 19 tab:rank-main (dflash_ready_20260913/prepare_probes.py loads this final.pt); Table 12 tab:mlp-main "Linear" rows (new_phase1.md); its BF16 export = paper/dflash_transformers_20260912/%s_maps_full' % dom, 'ICLR_v2/build_evidence.py; new_phase1.md:54'),
        eval_result=F('evaluated through its folded BF16 export (see paper/dflash_transformers_20260912/%s_maps_full)' % dom, 'assets/manifest.json source'),
        release=F('same train block as the asset manifest entry (export_validation passed)', 'experiments/dflash_transformers_20260912/assets/manifest.json'))
    lp = os.path.join(R, rel, 'final.pt')
    runs.append(dict(group='dflash_auf32_20260912', run_id='%s_maps_full' % dom, status_local=True,
                     files=[dict(src=lp, bytes=os.path.getsize(lp), dest='final.pt', role='trained maps_full module, FP32 training checkpoint', format='map tensors (torch, FP32)', expected_sha256=sha(lp),
                                 expected_source='sha256 of the local repo file %s/final.pt computed at build (no earlier record)' % rel)],
                     records=[x for x in [rec_local(rel + '/summary.json'), rec_local('experiments/dflash_auf32_20260912/README.md', 'experiment_README.md')] if x],
                     fields=fields, repo_path='experiments/dflash_auf32_20260912'))

# ------------------------------------------------------------------------------------- EAGLE-3 seed-42 exports
es = rj(E + '/eagle_seed42_passes_20260925/summary.json')
stage_sha = {}
for line in open(BREC + '/eagle_seed42_stage/sha256.txt'):
    a, b = line.split()
    stage_sha[b] = a
for dom in ('math', 'nanocoder'):
    s = mb(E + '/phase1_eagle_auf_20260916/runs/%s/summary.json' % dom) or {}
    fields = dict(
        drafter_model=F(EAGLE4B, MSRC), drafter_family=F('EAGLE-3', ''), target=F(TGT[dom], MSRC),
        method=F('three identity-initialized 2560x2560 maps on EAGLE-3 taps [2, 18, 33], merged into the export', 'experiments/phase1_eagle_auf_20260916/README.md'),
        init=F(s.get('initializer') or 'identity', 'phase1_eagle_auf_20260916/runs/%s/summary.json' % dom), objective=F(s.get('loss') or 'custom recurrent AUF over 8 steps, 32 anchors', 'phase1_eagle_auf_20260916 summary/README'),
        data_cohort=F('%s LoRA-target trajectories (4,096)' % dom, 'phase1_eagle_auf_20260916/README.md'), n_examples=F(s.get('examples', 4096), 'summary.json / README'),
        subset_seed=F('seed %s' % s.get('seed', 42), 'summary.json'), lr=F(s.get('lr', 1e-4), 'summary.json'), epochs=F(s.get('epochs', 1), 'summary.json'), updates=F(512, 'phase1_eagle_auf_20260916/README.md'),
        global_batch=F('8 (2 GPUs x 4)', 'phase1_eagle_auf_20260916/README.md'), schedule=F('AdamW 1e-4, weight decay 0, 5% warmup + cosine, clip 1', 'phase1_eagle_auf_20260916/README.md'),
        seed=F(s.get('seed', 42), 'summary.json'), trainable_params=F(s.get('trainable_parameters', 19660800), 'summary.json / README'),
        wall_seconds=F(round(s['training_seconds'], 2) if s.get('training_seconds') else None, 'phase1_eagle_auf_20260916/runs/%s/summary.json' % dom), gpus=F(s.get('world_size', 2), 'summary.json'),
        code=F('source_sha256 in eagle_seed42_stage/validation/%s.json' % dom, '~/spec_decode/eagle_seed42_stage/validation/%s.json' % dom),
        used_in=F('Table 13 tab:eagle-main (built by ICLR_v2/build_eagle.py)', 'ICLR_v2/build_eagle.py'), reviewer_item=F('reused by rebuttal L7 (repro gate)', 'rebuttal/runs/l7_eagle_lora_20261107/README.md s2.4'),
        eval_result=F(json.dumps(es.get(dom))[:600], 'experiments/eagle_seed42_passes_20260925/summary.json %s' % dom),
        release=F('stage sha256.txt + validation present', '~/spec_decode/eagle_seed42_stage/sha256.txt'))
    runs.append(dict(group='phase1_eagle_auf_20260916', run_id='%s_seed42' % dom,
                     files=[dict(src=HM + '/eagle_seed42_stage/runs/%s/export/model.safetensors' % dom, dest='export/model.safetensors', role='evaluated export: full EAGLE-3 draft with maps merged',
                                 format='full drafter export (safetensors)', expected_sha256=(es.get(dom) or {}).get('export_sha256') or stage_sha.get('runs/%s/export/model.safetensors' % dom),
                                 expected_source='experiments/eagle_seed42_passes_20260925/summary.json export_sha256 (= eagle_seed42_stage/sha256.txt)'),
                            dict(src=HM + '/eagle_seed42_stage/runs/%s/export/config.json' % dom, dest='export/config.json', role='drafter config', format='json', companion=True)],
                     records=[x for x in [dict(src=HM + '/eagle_seed42_stage/validation/%s.json' % dom, dest='stage_validation_%s.json' % dom), dict(src=HM + '/eagle_seed42_stage/sha256.txt', dest='stage_sha256.txt'),
                                          rec_local('experiments/phase1_eagle_auf_20260916/runs/%s/summary.json' % dom), rec_local('experiments/phase1_eagle_auf_20260916/README.md', 'experiment_README.md'),
                                          rec_local('experiments/eagle_seed42_passes_20260925/summary.json', 'eagle_seed42_passes_summary.json'), rec_local('eagle_auf_results.md')] if x],
                     fields=fields, repo_path='experiments/phase1_eagle_auf_20260916'))

# ------------------------------------------------------------------------ Figure 4 serving bank + router (tar)
TAR = HM + '/ready_stage_20260913/peak_node08.tar'
rt = rj(E + '/dflash_peak_deployment_20260912/results/router.json')
common_recs = [x for x in [rec_local('experiments/dflash_peak_deployment_20260912/README.md', 'experiment_README.md'),
                           rec_local('experiments/dflash_peak_deployment_20260912/results/router.json'),
                           rec_local('experiments/dflash_peak_deployment_20260912/train_router.py'),
                           rec_local('experiments/dflash_peak_deployment_20260912/validate_router.py'),
                           rec_local('experiments/dflash_peak_deployment_20260912/validation/router_runtime.json'),
                           rec_local('rebuttal/runs/l9_serving_lora_20261107/README.md', 'l9_README.md')] if x]
runs.append(dict(group='dflash_peak_deployment_20260912', run_id='triple_bank', files=[dict(src=TAR, tar_member='setup/triple_bank.pt', bytes=196609733, dest='triple_bank.pt',
                 role='Figure 4 serving bank (three maps_full fc.weight tensors stacked)', format='folded fc.weight bank (torch)', expected_sha256=None,
                 expected_source=None)], records=common_recs,
                 fields=dict(drafter_model=F(DFLASH4B, MSRC), drafter_family=F('DFlash', ''), target=F('three LoRA targets (GSM8K, KiCad, NanoCoder) on Qwen/Qwen3-4B', 'prepare_banks.py domains'),
                             method=F("bank {'architecture': 'five-W', 'domains': [math, kicad, nanocoder], 'weights': stack(exported fc.weight)} = the three Sep-12 maps_full assets", 'dflash_fivew_deployment_20260912/prepare_banks.py; validate_router.py; L9 README P-L9-7'),
                             init=F('n/a (stack of trained exports)', ''), objective=F('n/a (see the maps_full entries)', ''),
                             **{k: F('n/a: not trained itself; stack of the three maps_full exports (see paper/dflash_transformers_20260912/<target>_maps_full/TRAINING.md)', 'prepare_banks.py; L9 README P-L9-7')
                                for k in ('data_cohort', 'n_examples', 'subset_seed', 'data_manifest_sha', 'lr', 'updates', 'epochs', 'global_batch', 'schedule', 'seed', 'trainable_params', 'wall_seconds', 'gpu_hours', 'gpus')}, used_in=F('Figure 4 fig:serving (mapped runs, oracle policy; run.sh SD_BATCH_BANK=setup/triple_bank.pt)', 'experiments/dflash_peak_deployment_20260912/run.sh; ICLR_v2/build_figures.py'),
                             eval_result=F('Figure 4 rows from experiments/dflash_peak_deployment_20260912/measurements/peak_clients_trial0_full_oracle_mapped_c*.json (e.g. c32 aggregate 4,324.0 TPS, tau 10.576)', 'paper/data/sweep/evidence.json serving'),
                             release=F('validation/router_runtime.json exact_selected_fivew_bank = true; L9 README: weights storage sha256 a0de89ad... = the three maps_full fc.weight bytes concatenated', 'experiments/dflash_peak_deployment_20260912/validation/router_runtime.json; rebuttal/runs/l9_serving_lora_20261107/README.md')),
                 repo_path='experiments/dflash_peak_deployment_20260912',
                 notes=['Recorded file sha256 prefix 9a48e9fbaed3119b (L9 README, P-L9-7; full value not recorded) - checked against the copy by prefix.']))
runs.append(dict(group='dflash_peak_deployment_20260912', run_id='target_router', files=[dict(src=TAR, tar_member='setup/router/router.npz', bytes=752053, dest='router.npz',
                 role='learned target router (TF-IDF + logistic regression)', format='numpy npz', expected_sha256=rt['model_sha256'].get('router.npz'),
                 expected_source='experiments/dflash_peak_deployment_20260912/results/router.json model_sha256.router.npz')], records=common_recs,
                 fields=dict(drafter_model=F('n/a (request router)', ''), drafter_family=F('n/a', ''), target=F('routes requests among the three LoRA targets', 'README'),
                             method=F('TF-IDF word 1-2-grams (32,768 features, min_df 2, sublinear TF) + LogisticRegression (C=1, lbfgs, max_iter 300, tol 1e-6, seed 42)', 'train_router.py; results/router.json'),
                             init=F(None, ''), objective=F('multinomial logistic regression (sklearn)', 'train_router.py'),
                             data_cohort=F('router training requests data/train.json', 'README / train_router.py'), n_examples=F(rt.get('training_examples'), 'results/router.json training_examples'),
                             trainable_params=F(rt.get('parameters'), 'results/router.json parameters'), wall_seconds=F(rt.get('training_seconds_cpu'), 'results/router.json training_seconds_cpu'),
                             gpus=F('none (CPU, scikit-learn %s)' % rt.get('sklearn_version'), 'results/router.json'),
                             used_in=F('learned-routing cells of the peak deployment (Figure 4 plots the oracle policy, which does not use the router)', 'research summary of build_figures.py / evidence.json'),
                             eval_result=F('held-out accuracy %s on %s requests' % (rt.get('accuracy'), rt.get('evaluation_examples')), 'results/router.json'),
                             release=F('results/router.json passed = %s' % rt.get('passed'), 'results/router.json')),
                 repo_path='experiments/dflash_peak_deployment_20260912',
                 notes=['Byte-identical copies: experiments/dflash_peak_deployment_20260912/{modules,setup/router}/router.npz and all 35 router.npz files under rebuttal L9 runs (sha256 22e3f2d1...).']))

# ---------------------------------------------------------------------------------- local exploration modules
EXPL_SKIP = ('backup_architectures', 'backup_remote', '/check', 'node07_check', 'small_fit')
seen = {}
for lp in sorted(glob.glob(E + '/*/modules/**/final.pt', recursive=True) + glob.glob(E + '/*/modules/router.npz') + glob.glob(E + '/dflash_qwen8b_20260913/router/modules/router.npz')):
    rel = os.path.relpath(lp, R)
    if rel.startswith('experiments/dflash_auf32_20260912') or rel.startswith('experiments/dflash_peak_deployment_20260912'):
        continue
    if any(k in rel for k in EXPL_SKIP):
        continue
    h = sha(lp)
    if h in seen:
        excluded.append(dict(group=rel.split('/')[1], what='%s (byte-identical to %s)' % (rel, seen[h]), count=1, reason='duplicate'))
        continue
    seen[h] = rel
    exp = rel.split('/')[1]
    d = os.path.dirname(lp)
    run_id = os.path.relpath(d, os.path.join(R, 'experiments', exp)).replace('/', '__').replace('modules__', '') if lp.endswith('final.pt') else os.path.relpath(lp, os.path.join(R, 'experiments', exp)).replace('/', '__').replace('.npz', '')
    s = mb(os.path.join(d, 'summary.json')) or {}
    srel = os.path.relpath(os.path.join(d, 'summary.json'), R)
    is_router = lp.endswith('router.npz')
    rjs = mb(os.path.join(R, 'experiments', exp, 'results', 'router.json')) or mb(os.path.join(R, 'experiments', exp, 'router', 'results', 'router.json')) if is_router else None
    hist = s.get('history') or []
    fields = dict(
        drafter_model=F(DFLASH4B if not is_router else 'n/a (request router)', 'experiment README (exploration studies use the Qwen3-4B DFlash drafter)' if not is_router else ''),
        drafter_family=F('DFlash' if not is_router else 'n/a', ''), target=F(None, ''),
        method=F(s.get('variant') or ('learned target router' if is_router else None), srel if s else ''),
        init=F(s.get('initialization') or s.get('router_initialization') or s.get('expert_initialization'), srel),
        objective=F(s.get('objective'), srel), data_cohort=F(None, ''),
        n_examples=F(s.get('processed_examples') or s.get('count') or s.get('examples_per_domain') or (rjs or {}).get('training_examples'), srel if s else 'results/router.json'),
        subset_seed=F(('seed %s' % s.get('seed')) if s.get('seed') is not None else None, srel),
        lr=F(('%s%s' % (s.get('lr'), (' (bias LR %s)' % s['bias_lr']) if s.get('bias_lr') else '')) if s.get('lr') else None, srel),
        updates=F(s.get('optimizer_steps'), srel), epochs=F(s.get('epochs') or (hist[-1].get('epoch') if hist and isinstance(hist[-1], dict) else None), srel),
        global_batch=F(('%s GPUs x %s per GPU x accumulation %s' % (s.get('world_size'), s.get('batch_per_gpu'), s.get('gradient_accumulation'))) if s.get('batch_per_gpu') else None, srel),
        schedule=F(('checkpoint %s; anchors/example %s' % (s.get('checkpoint'), s.get('anchors_per_example'))) if s.get('checkpoint') else None, srel), seed=F(s.get('seed'), srel),
        trainable_params=F(s.get('trainable_parameters') or (rjs or {}).get('parameters'), srel if s else 'results/router.json'),
        wall_seconds=F(round(s['training_seconds'], 1) if s.get('training_seconds') else (rjs or {}).get('training_seconds_cpu'), srel if s else 'results/router.json'),
        gpu_hours=F(round(s['training_gpu_hours'], 4) if s.get('training_gpu_hours') else None, srel), gpus=F(s.get('world_size'), srel),
        code=F('; '.join('%s=%s' % kv for kv in sorted((s.get('source_sha256') or {}).items())) or None, srel + ' source_sha256'),
        used_in=F('not referenced by any ICLR_v2/build_*.py (pre-submission exploration study; see training_record/experiment_README.md)', 'grep of ICLR_v2/build_*.py experiment references'),
        eval_result=F(None, ''), release=F(None, ''))
    recs = [x for x in [rec_local(srel) if s else None, rec_local(os.path.relpath(os.path.join(d, 'progress.json'), R)), rec_local(os.path.relpath(os.path.join(d, 'routing.json'), R)),
                        rec_local('experiments/%s/README.md' % exp, 'experiment_README.md'),
                        rec_local('experiments/%s/results/router.json' % exp) if is_router else None,
                        rec_local('experiments/%s/router/results/router.json' % exp) if is_router else None] if x]
    runs.append(dict(group=exp, run_id=run_id, status_local=True, files=[dict(src=lp, bytes=os.path.getsize(lp), dest=os.path.basename(lp), role='trained module (exploration)' if not is_router else 'learned router (exploration)',
                     format='torch state dict' if not is_router else 'numpy npz', expected_sha256=h, expected_source='sha256 of the local repo file %s computed at build (no earlier record)' % rel)],
                     records=recs, fields=fields, repo_path='experiments/' + exp,
                     notes=['Local-repo-only artifact (its scratch copy was purged).'] + ([('continued from initial checkpoint sha %s' % s['initial_checkpoint_sha256'])] if s.get('initial_checkpoint_sha256') else [])))
for pat, what, why in (('/*/modules/**/check*/**/final.pt', 'check/* modules', 'preflight (check) fits'), ('/*/modules/**/node07_check*/**/final.pt', 'node07_check modules', 'preflight fits'),
                       ('/*/**/small_fit/router.npz', 'validation/small_fit routers', 'preflight router fits'), ('/*/backup_*/modules/**/final.pt', 'backup_* module copies', 'duplicates of modules/ (sha256 equal) or superseded copies'),
                       ('/*/modules/**/resume.pt', 'resume.pt', 'intermediate resume checkpoints'), ('/*/exports/**/mixture.pt', 'MoE exports/*/mixture.pt', 'exports derived from the included modules'),
                       ('/*/**/factors.safetensors', 'SVD factors (factors.safetensors)', 'SVD truncations computed from trained maps (not trained)'),
                       ('/*/setup/*bank*.pt', 'setup/*_bank.pt', 'banks assembled from trained modules'), ('/*/**/*_pca.pt', 'PCA bases', 'not trained'),
                       ('/*/results/*reader*.pt', 'steering readers (results/*reader*.pt)', 'analysis probes, not drafter weights'),
                       ('/*/**/*geometry.pt', 'geometry tensors', 'analysis statistics'), ('/*/calibration/*_gate.pt', 'calibration gates', 'calibration statistics'),
                       ('/*/adapter/adapter_model.safetensors', 'target LoRA adapters', 'third-party target adapters (downloaded)')):
    n = len(set(glob.glob(E + pat, recursive=True)))
    if n:
        excluded.append(dict(group='local repo experiments/', what=what, count=n, reason=why))
excluded.append(dict(group='eagle_repeats_20260925 (backup)', what='fit/subset43/gate/kicad export + mapper.pt', count=1, reason='gate fit (16 examples, 2 updates)'))
excluded.append(dict(group='mixed_fit_t1_20260925', what='T1_subsetmixed_20260925_fivew export (Table 5 mapped_mixed; sha c7978a33...)', count=1, reason='LOST: not on any scratch, the backup, or home (home tar holds code only)'))
excluded.append(dict(group='closed-form T1/T2 + EAGLE KiCad', what='T1/T2 closed-form checkpoints (partial_summary.json) and the EAGLE-3 KiCad seed-42 export (sha 5a394905...)', count=5, reason='LOST: not found in any inventoried location'))

json.dump(dict(runs=runs, excluded=excluded), open(os.path.join(HERE, 'paper_spec.json'), 'w'), indent=1)
open(os.path.join(HERE, 'local_extra_records.txt'), 'w').write('\n'.join(sorted(extra)) + '\n')
print('runs', len(runs), 'local', sum(1 for r in runs if r.get('status_local')), 'extra records', len(extra))
print('local bytes %.2f GB' % (sum(os.path.getsize(f['src']) for r in runs if r.get('status_local') for f in r['files']) / 1e9))
