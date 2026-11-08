#!/usr/bin/env python3
"""E2b package preparation (CPU only, local, idempotent). Writes ONLY inside this package.

1. fresh/qwen/code_fresh.json and fresh_matched/data/frozen/codealpaca_{confirmation,warmup}.json: byte-identical copies
   of the E2a frozen fresh cohorts (hash-checked against E2a's own provenance records) + fresh/provenance.json with the
   disjointness check against the T2 fitting manifest (normalized text, Qwen prompt tokens, source IDs).
2. reference/: the paper's T2/CodeAlpaca identities reconstructed from local records and VERIFIED:
     paper_collection_contract.json  full collection contract; digest must equal the released key 61575f88...
     paper_fit_reference.json        paper fit manifest digest (verified through the E3 closed-form contract a8bbdc32...,
                                     which hashed that exact manifest) and the derived paper fit contract
     paper_preflight_samples.json    the 6 paper collection-preflight records (ids, caps, decoded outputs)
     paper_results.json              paper numbers for the reproduction check, each with its source file sha256
3. required_files.sha256: NODE_ROOT-relative sha256 list checked by every job (sha256sum -c) before Python starts.
4. dist/e2b_supplement.tar (+ .sha256): the frozen cohort files the code bundle cannot carry
   (codealpaca_train.json is 43 MB > build_code_bundle MAX_BYTES), at their original repo-relative paths; deterministic.

Usage: prepare_package.py [--check]     (--check: verify everything, write nothing)
"""
import argparse
import hashlib
import io
import json
import shutil
import sys
import tarfile
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import (BASE, E2A, EXPANSION, OLD, P1, PAPER_CHECKPOINT_SHA, PAPER_COLLECTION_CONTRACT,  # noqa: E402
                        PAPER_E3_CONTRACT, PAPER_FIT_CONTRACT, PAPER_MANIFEST_DIGEST, PAPER_SELECTED_POSITIONS, PKG,
                        ROOT, T24, NODE_ROOT, digest, fit_contract, paper_fit_sources, paper_manifest, read, sha)

# Package versions of /home/yashas.kotre/.venv (importlib.metadata; verified on Turing 2026-11-07 from dist-info names and
# ENVIRONMENT.md). They are part of the collection contract; the reconstructed digest only matches with these values.
VERSIONS = {'torch': '2.13.0+cu129', 'transformers': '5.16.1', 'vllm': '0.28.0+cu129', 'peft': '0.20.0'}
MODEL_HASHES = ROOT / 'rebuttal/runs/node_stage_20261106/expected_model_hashes.json'
FROZEN = ['release_receipt.json', 'codealpaca_train.json', 'codealpaca_confirmation.json', 'codealpaca_warmup.json']
COPIES = [  # (source, destination, provenance record that must list the same sha256)
    (E2A / 'data/qwen/code_fresh.json', PKG / 'fresh/qwen/code_fresh.json',
     ('data/cohort_provenance.json', lambda p: p['workloads']['code']['files']['qwen']['sha256'])),
    (E2A / 'matched/data/frozen/codealpaca_confirmation.json', PKG / 'fresh_matched/data/frozen/codealpaca_confirmation.json',
     ('matched/provenance.json', lambda p: p['files']['codealpaca']['confirmation_sha256'])),
    (E2A / 'matched/data/frozen/codealpaca_warmup.json', PKG / 'fresh_matched/data/frozen/codealpaca_warmup.json',
     ('matched/provenance.json', lambda p: p['files']['codealpaca']['warmup_sha256'])),
]
REQUIRED = [  # reused code and data every E2b job depends on (NODE_ROOT-relative)
    'experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py',
    'experiments/dflash_matched_domain_t2_t4_20260923/build_fit_manifest.py',
    'experiments/dflash_matched_domain_t2_t4_20260923/fit_matched.py',
    'experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py',
    'experiments/dflash_matched_domain_t2_t4_20260923/audit_preflight.py',
    'experiments/dflash_matched_domain_t2_t4_20260923/audit_fit_eval_preflight.py',
    'experiments/dflash_matched_domain_t2_t4_20260923/release_fit_eval_preflight.py',
    'experiments/paper_expansion_20260919/common.py',
    'experiments/paper_expansion_20260919/evaluate.py',
    'experiments/paper_expansion_20260919/collect_missing.py',
    'experiments/paper_expansion_20260919/fit_cross.py',
    'experiments/paper_expansion_20260919/cross_data.py',
    'experiments/dflash_phase2_20260913/common.py',
    'experiments/dflash_phase2_20260913/interfaces.py',
    'experiments/dflash_phase2_20260913/assets.py',
    'experiments/dflash_phase2_20260913/runtime.py',
    'experiments/dflash_phase2_20260913/configs/T2.json',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/code_confirmation.json',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/warmup.json',
    'experiments/dflash_transformers_20260912/upstream/dflash/__init__.py',
    'experiments/dflash_transformers_20260912/upstream/dflash/model.py',
    'experiments/dflash_transformers_20260912/upstream/dflash/benchmark.py',
    'experiments/dflash_mse25_20260914/sampling.py',   # needs the TREES addition (README)
    'experiments/dflash_mse50_20260914/sampling.py',   # needs the TREES addition (README)
] + [f'experiments/dflash_matched_domain_20260922/data/frozen/{n}' for n in FROZEN] + [  # supplement tar
    'rebuttal/runs/e2b_t2_refit_20261107/fresh/qwen/code_fresh.json',
    'rebuttal/runs/e2b_t2_refit_20261107/fresh_matched/data/frozen/codealpaca_confirmation.json',
    'rebuttal/runs/e2b_t2_refit_20261107/fresh_matched/data/frozen/codealpaca_warmup.json',
    'rebuttal/runs/e2b_t2_refit_20261107/reference/paper_collection_contract.json',
    'rebuttal/runs/e2b_t2_refit_20261107/reference/paper_fit_reference.json',
    'rebuttal/runs/e2b_t2_refit_20261107/reference/paper_preflight_samples.json',
]


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def dump(value):
    return json.dumps(value, indent=1, ensure_ascii=False) + '\n'


def put(path, text, check, report):
    path = Path(path)
    if path.exists() and path.read_text() == text:
        report.append(f'unchanged {path.relative_to(PKG)}'); return
    if check:
        raise SystemExit(f'CHECK FAILED: {path.relative_to(PKG)} missing or differs (run without --check)')
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text); report.append(f'wrote {path.relative_to(PKG)}')


# ---------------------------------------------------------------- 1. fresh copies
def fresh_copies(check, report):
    for src, dst, (prov_file, getter) in COPIES:
        recorded = getter(read(E2A / prov_file))
        if sha(src) != recorded:
            raise SystemExit(f'E2a file {src} does not match its own provenance record')
        if dst.exists() and sha(dst) == recorded:
            report.append(f'unchanged {dst.relative_to(PKG)}'); continue
        if check:
            raise SystemExit(f'CHECK FAILED: {dst} missing or differs')
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, dst)
        assert sha(dst) == recorded; report.append(f'copied {dst.relative_to(PKG)}')
    if sha(PKG / 'fresh_matched/data/frozen/codealpaca_warmup.json') != sha(BASE / 'data/frozen/codealpaca_warmup.json'):
        raise SystemExit('fresh warmup copy must be byte-identical to the ORIGINAL matched warmup')
    train = read(BASE / 'data/frozen/codealpaca_train.json')['rows']
    heldout = read(BASE / 'data/frozen/codealpaca_confirmation.json')['rows']
    fresh_ca = read(PKG / 'fresh_matched/data/frozen/codealpaca_confirmation.json')['rows']
    fresh_lcb = read(PKG / 'fresh/qwen/code_fresh.json')
    text = {norm(r['messages'][0]['content']) for r in train}
    toks = {tuple(r['prompt_token_ids_by_family']['qwen']) for r in train}
    srcs = {r['source_row_id'] for r in train}
    orig_lcb = read(OLD / 'data/workloads/qwen/code_confirmation.json')
    overlap = dict(
        fresh_codealpaca_vs_train=dict(text=sum(norm(r['messages'][0]['content']) in text for r in fresh_ca),
                                       qwen_tokens=sum(tuple(r['prompt_token_ids_by_family']['qwen']) in toks for r in fresh_ca),
                                       source_id=sum(r['source_row_id'] in srcs for r in fresh_ca)),
        fresh_codealpaca_vs_original_confirmation=len({norm(r['messages'][0]['content']) for r in fresh_ca} &
                                                      {norm(r['messages'][0]['content']) for r in heldout}),
        fresh_lcb_vs_train_text=sum(norm(r['messages'][0]['content']) in text for r in fresh_lcb),
        fresh_lcb_vs_original_lcb_text=len({norm(r['messages'][0]['content']) for r in fresh_lcb} &
                                           {norm(r['messages'][0]['content']) for r in orig_lcb}),
        fresh_lcb_vs_original_lcb_source_id=len({r['source_row_id'] for r in fresh_lcb} & {r.get('source_row_id') for r in orig_lcb}),
    )
    flat_counts = [overlap['fresh_codealpaca_vs_train'][k] for k in ('text', 'qwen_tokens', 'source_id')] + \
                  [overlap[k] for k in overlap if k != 'fresh_codealpaca_vs_train']
    if any(flat_counts):
        raise SystemExit(f'fresh cohort overlaps fitting/original prompts: {overlap}')
    if len(fresh_ca) != 128 or len(fresh_lcb) != 128:
        raise SystemExit('fresh cohorts must have 128 prompts')
    prov = dict(
        note='Byte-identical copies of the E2a frozen fresh cohorts (built and frozen 2026-11-06, before any E2b output).',
        files={str(dst.relative_to(PKG)): dict(sha256=sha(dst), source=str(src.relative_to(ROOT)), e2a_record=prov_file)
               for src, dst, (prov_file, _) in COPIES},
        overlap_counts_all_zero=overlap, train_manifest_sha256=sha(BASE / 'data/frozen/codealpaca_train.json'))
    put(PKG / 'fresh/provenance.json', dump(prov), check, report)


# ---------------------------------------------------------------- 2. references
def collection_contract():
    """Field-by-field reconstruction of run_pair_collection.build_contract('T2','codealpaca', ...) as run on node08
    (NODE_ROOT=/tmp/yashas.kotre/spec_decode) in September; verified against the released key."""
    hashes = read(MODEL_HASHES)
    cfg = read(OLD / 'configs/T2.json')
    case = dict(target=cfg['target_model'], adapter=None, tokenizer=cfg['target_model'], draft=cfg['source_draft'],
                source_model=cfg['source_model'], layers=cfg['target_layers'], eval=cfg['eval']['chat'],
                warmup=cfg['warmup'], pair='T2')  # evaluate.resolve_case(pair=T2, task=chat, method=mapped)
    rel = lambda p: p.split('model_staging/', 1)[1]
    paths = [case['target'] + '/config.json', case['tokenizer'] + '/tokenizer_config.json', case['draft'] + '/config.json']
    code = ['experiments/dflash_phase2_20260913/configs/T2.json',
            'experiments/dflash_transformers_20260912/upstream/dflash/model.py',
            'experiments/dflash_mse25_20260914/sampling.py', 'experiments/dflash_phase2_20260913/common.py',
            'experiments/paper_expansion_20260919/collect_missing.py',
            'experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py']
    for role in ['target', 'source_model']:
        d = rel(case[role])
        paths += sorted('model_staging/' + k for k in hashes if k.startswith(d + '/') and k.endswith('.safetensors') and k.count('/') == 2)
        paths += [f'{case[role]}/{n}' for n in ['config.json', 'model.safetensors.index.json'] if f'{d}/{n}' in hashes]
    paths += [f"{case['tokenizer']}/{n}" for n in ['tokenizer.json', 'vocab.json', 'merges.txt', 'special_tokens_map.json']
              if f"{rel(case['tokenizer'])}/{n}" in hashes]
    artifacts = {f'{NODE_ROOT}/{p}': hashes[rel(p)] for p in paths}
    artifacts.update({f'{NODE_ROOT}/{c}': sha(ROOT / c) for c in code})
    ids = [r['id'] for r in read(BASE / 'data/frozen/codealpaca_train.json')['rows']]
    return dict(scope='T2_matched_codealpaca', pair='T2', domain='codealpaca', case=case,
                dataset_release_sha256=sha(BASE / 'data/frozen/release_receipt.json'),
                train_manifest_sha256=sha(BASE / 'data/frozen/codealpaca_train.json'), artifacts=artifacts,
                selected_ids_sha256=digest(ids), selected_count=len(ids), response_cap=4096, seed=42, llama_template_date=None,
                code_sha256=sha(T24 / 'run_pair_collection.py'), upstream_collector_sha256=sha(EXPANSION / 'collect_missing.py'),
                versions=VERSIONS, generator='vLLM greedy BF16; TP1; 128 sequences; 8192 batch tokens; prefix cache disabled',
                capture_backend='Transformers BF16 SDPA; paired target/source teacher-forced passes',
                position_sampling='25% of prompt/response token positions')


def references(check, report):
    contract = collection_contract()
    if digest(contract) != PAPER_COLLECTION_CONTRACT:
        raise SystemExit('reconstructed collection contract does not reproduce the released paper key')
    released = T24 / f'validation/pair_collection_T2_codealpaca_{PAPER_COLLECTION_CONTRACT}_release.json'
    put(PKG / 'reference/paper_collection_contract.json', dump(dict(
        digest=PAPER_COLLECTION_CONTRACT, verified_against=str(released.relative_to(ROOT)), verified_against_sha256=sha(released),
        model_hashes_from=str(MODEL_HASHES.relative_to(ROOT)), contract=contract)), check, report)

    m = paper_manifest()
    e3m = dict(m, domain='codealpaca', preflight_only=False,
               source_manifest='/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_t2_t4_20260923/manifests/T2_matched_codealpaca.json')
    E3 = ROOT / 'experiments/dflash_matched_domain_closed_form_20260924'
    e3 = dict(scope='same_domain_closed_form_feature_only', pair='T2', domain='codealpaca', manifest_sha256=digest(e3m),
              records=16384, fraction=0.25, segment='prompt_response', target_width=2560, source_width=4096, streams=5,
              weight='1 / (tokens_in_record * (squared_reference_norm + 1e-6))',
              solver='FP64 symmetric eigendecomposition pseudoinverse', rtol=1e-10, tf32=False,
              code={'regression.py': sha(E3 / 'regression.py'), 'common.py': sha(E3 / 'common.py'),
                    'build_manifest.py': sha(E3 / 'build_manifest.py')})
    e3_summary = ROOT / 'ICLR_v2/audit/sources/e3/T2_matched_codealpaca_summary.json'
    if digest(e3) != PAPER_E3_CONTRACT or read(e3_summary)['contract'] != PAPER_E3_CONTRACT:
        raise SystemExit('paper T2 manifest reconstruction is not confirmed by the E3 closed-form contract')
    if digest(m) != PAPER_MANIFEST_DIGEST or fit_contract(m) != PAPER_FIT_CONTRACT:
        raise SystemExit('paper manifest digest / fit contract constants are stale')
    put(PKG / 'reference/paper_fit_reference.json', dump(dict(
        paper_manifest_digest=PAPER_MANIFEST_DIGEST,
        paper_manifest_verification=dict(e3_contract=PAPER_E3_CONTRACT, e3_summary=str(e3_summary.relative_to(ROOT)),
                                         e3_summary_sha256=sha(e3_summary), e3_selected_positions=read(e3_summary)['selected_positions'],
                                         note='the E3 closed-form solve hashed the paper T2 manifest (plus domain/preflight_only/'
                                              'source_manifest); recomputing that contract from the reconstructed manifest '
                                              'reproduces a8bbdc32..., so the reconstruction is exact'),
        paper_fit_contract=PAPER_FIT_CONTRACT,
        paper_fit_contract_note='derived: fit_cross digest(manifest=paper manifest, config=T2.json, sources=fit_matched.sources(), '
                                'interface_sha); the same formula and local sources reproduce the backed-up paper T4 fit contract '
                                '13413a00ce1e50aeb0cfcdf5eb3465541499243c612db063e4e98d1dd002a568 (checked 2026-11-07 by streaming '
                                '~/rebuttal_backup_20261006/node09/.../manifests/T4_matched_codealpaca.json, read-only)',
        sources=paper_fit_sources(), config_sha256=sha(OLD / 'configs/T2.json'), interface_sha256=sha(OLD / 'interfaces.py'),
        paper_checkpoint_sha256=PAPER_CHECKPOINT_SHA,
        paper_checkpoint_sha256_source='experiments/temp1_domain_pairing_20260925/plan.json (checkpoint_sha256_node for '
                                       'T2 ca20260922) and experiments/p1_code_pairing_20260925/pf/lcb_T2_codealpaca20260922.json',
        paper_selected_positions=PAPER_SELECTED_POSITIONS)), check, report)

    audit = T24 / 'validation/T2_preflight_machine_audit.json'
    dom = next(d for d in read(audit)['domains'] if d['domain'] == 'codealpaca')
    if dom['contract'] != PAPER_COLLECTION_CONTRACT or len(dom['samples']) != 6:
        raise SystemExit('unexpected paper preflight audit')
    put(PKG / 'reference/paper_preflight_samples.json', dump(dict(
        source=str(audit.relative_to(ROOT)), source_sha256=sha(audit), contract=dom['contract'],
        samples=[{k: s[k] for k in ('id', 'source_row_id', 'cap', 'output_tokens', 'finish_reason', 'decoded_output')}
                 for s in dom['samples']])), check, report)

    t24 = T24 / 'results/summary.json'
    seedext = ROOT / 'experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/results/robustness_summary.json'
    p1s = ROOT / 'ICLR_v2/audit/sources/p1_summary.json'
    rows_tex = ROOT / 'ICLR_v2/generated/samedomain_rows.tex'
    r24 = next(r for r in read(t24)['results'] if r['pair'] == 'T2' and r['domain'] == 'codealpaca')
    f24 = next(f for f in read(t24)['fits'] if f['pair'] == 'T2' and f['domain'] == 'codealpaca')
    se = next(c for c in read(seedext)['checkpoints'] if c['pair'] == 'T2' and c['domain'] == 'codealpaca' and c['checkpoint_seed'] == 20260922)
    p1 = read(p1s)['T2']
    lcb = next(f for f in p1['lcb_indomain']['fits'] if f['checkpoint_sha'] == PAPER_CHECKPOINT_SHA)
    if abs(se['mean_request_tps_mean'] - r24['mapped_request_tps_mean']) > 1e-9:
        raise SystemExit('seed-extension and T2/T4 summaries disagree')
    t2_line = next(l for l in rows_tex.read_text().split('Temperature = 1')[0].splitlines() if 'Qwen3-4B $\\leftarrow$ Qwen3-8B' in l)
    lcb_rows = {}
    for f in sorted((P1 / 'full_raw/paper_expansion_20260919/evaluations').glob('*/part0.json')):
        c = read(f)['contract']
        if c['case'].get('pair') == 'T2' and c['method'] == 'mapped' and c['checkpoint_sha'] == PAPER_CHECKPOINT_SHA:
            lcb_rows[c['timing_pass']] = dict(file=str(f.relative_to(ROOT)), sha256=sha(f), key=read(f)['key'])
    results = dict(
        note='Paper values for the seed-20260922 T2 CodeAlpaca fit (the fit E2b re-runs) and the paper table cells '
             '(three-fit means). x_native denominators are the paper\'s own.',
        codealpaca_original=dict(
            harness='experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py',
            mapped_request_tps_passes=r24['mapped_request_tps_passes'], mapped_request_tps_mean=r24['mapped_request_tps_mean'],
            mapped_tau=r24['mapped_average_acceptance'], mapped_native_exact_output_agreement=r24['mapped_native_exact_output_agreement'],
            native_one_pass_tps=r24['native_request_tps'], native_tau=r24['native_average_acceptance'],
            x_native_vs_one_pass_native=r24['mapped_over_native_request_tps'],
            paper_denominator_tps=p1['codealpaca']['native_tps'], paper_denominator_passes=p1['codealpaca']['native_pass_tps'],
            paper_denominator_source='P1 three fresh native passes (experiments/p1_code_pairing_20260925, eval_codealpaca.py)',
            x_native_seed20260922=p1['codealpaca']['indomain_per_fit'][0],
            table_cell=dict(x_native=p1['codealpaca']['indomain_ratio'], sd=p1['codealpaca']['indomain_sd'],
                            per_fit=p1['codealpaca']['indomain_per_fit'], tau_three_fit_mean=None, printed=[x.replace('\\', '').strip() for x in t2_line.split('&')[3:5]])),
        code_original=dict(
            harness='experiments/paper_expansion_20260919/evaluate.py',
            mapped_request_tps_mean=lcb['request_tps'], mapped_tau=lcb['acceptance'], timing_sd=lcb['timing_sd'],
            outputs_equal_native=lcb['outputs_equal_native'], x_native_seed20260922=lcb['ratio'],
            paper_denominator_tps=p1['lcb_indomain']['native_tps'],
            paper_denominator_source='E2 three-pass native LiveCodeBench mean (experiments/paper_expansion_20260919/results/cross_checkpoint_progress.json)',
            mapped_rows_local=lcb_rows,
            table_cell=dict(x_native=p1['lcb_indomain']['ratio'], sd=p1['lcb_indomain']['ratio_sd'],
                            per_fit=[f['ratio'] for f in p1['lcb_indomain']['fits']], printed=[x.replace('\\', '').strip() for x in t2_line.split('&')[9:11]])),
        fit=dict(training_seconds=f24['training_seconds'], training_gpu_hours=f24['training_gpu_hours'],
                 initial_logged_minibatch_loss=f24['initial_logged_minibatch_loss'],
                 final_logged_minibatch_loss=f24['final_logged_minibatch_loss'], checkpoint_sha256=PAPER_CHECKPOINT_SHA),
        sources={str(p.relative_to(ROOT)): sha(p) for p in (t24, seedext, p1s, rows_tex)})
    results['codealpaca_original']['table_cell']['tau_three_fit_mean'] = sum(
        c['acceptance_mean'] for c in read(seedext)['checkpoints'] if c['pair'] == 'T2' and c['domain'] == 'codealpaca') / 3
    if sorted(lcb_rows) != [0, 1, 2]:
        raise SystemExit('paper seed-20260922 LiveCodeBench pass records not found locally')
    put(PKG / 'reference/paper_results.json', dump(results), check, report)


# ---------------------------------------------------------------- 3. required files + 4. supplement tar
def required(check, report):
    lines = [f'{sha(ROOT / p)}  {p}' for p in REQUIRED]
    put(PKG / 'required_files.sha256', '\n'.join(lines) + '\n', check, report)


def supplement(check, report):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w', format=tarfile.PAX_FORMAT) as t:
        for name in FROZEN:
            rel = f'experiments/dflash_matched_domain_20260922/data/frozen/{name}'
            data = (ROOT / rel).read_bytes()
            info = tarfile.TarInfo(rel); info.size = len(data); info.mtime = 1790035200; info.mode = 0o644  # 2026-09-22 UTC (release date)
            info.uid = info.gid = 0; info.uname = info.gname = ''
            t.addfile(info, io.BytesIO(data))
    blob = buf.getvalue(); h = hashlib.sha256(blob).hexdigest()
    receipt = read(BASE / 'data/frozen/release_receipt.json')['artifact_sha256_before_release_receipt']
    for name in FROZEN[1:]:
        assert sha(BASE / 'data/frozen' / name) == receipt[name], name
    dst = PKG / 'dist/e2b_supplement.tar'
    if dst.exists() and sha(dst) == h:
        report.append('unchanged dist/e2b_supplement.tar')
    elif check:
        raise SystemExit('CHECK FAILED: dist/e2b_supplement.tar missing or differs')
    else:
        dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(blob); report.append('wrote dist/e2b_supplement.tar')
    put(PKG / 'dist/e2b_supplement.tar.sha256', f'{h}  e2b_supplement.tar\n', check, report)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    report = []
    fresh_copies(a.check, report)
    references(a.check, report)
    supplement(a.check, report)
    required(a.check, report)
    print('\n'.join(report))
    print('PREPARE_OK' + (' (check only)' if a.check else ''))


if __name__ == '__main__':
    main()
