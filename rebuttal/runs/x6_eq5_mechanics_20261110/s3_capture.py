#!/usr/bin/env python3
"""S3 capture: paired T1 features (Qwen3-8B target, Qwen3-4B source) on held-out sequences, with the paper's own T1
feature definition (experiments/dflash_phase2_20260913/capture.py features(): Transformers AutoModel, BF16, SDPA,
use_cache=False, hidden_states[layer+1][0], layers [1,9,17,25,33] concatenated) at the paper's 25% prompt+response
positions (mse25 sampling.select_positions(digest(full_ids), prompt_length, len(full_ids), 'prompt_response'), as
paper_expansion collect_missing.capture does for T1).

Sequences (data/s3_sequences.json, built locally by build_s3_sequences.py): the Qwen3-8B greedy outputs of the T1o native
pass 0 on the T1 confirmation prompts (MATH, GSM8K, LiveCodeBench code, UltraFeedback chat), i.e. target-model text,
never seen by any fit. The matched-domain CodeAlpaca/UltraFeedback T1 collections named in the plan were purged from
node08 scratch (rollouts and features), so they cannot be reused (README deviation D1).

Pairing-contract check (both preflight and full): the same function is run on NuminaMath training trajectories (cohort
rows 0..7, saved token files) and compared with the training features of the paper's quarter view (T1o S2 half cache);
the relative errors are recorded and audited (must be <= 2e-2 per side; BF16 recompute, batch 1, same kernels).
"""
import argparse
import json
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6 as X  # noqa: E402
import features_x6 as FX  # noqa: E402

TASKS = ('math', 'gsm', 'code', 'chat')
PAIRING_ROWS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    X.guard('preflight_authorized' if a.preflight else 's3_capture_authorized')
    if not a.preflight:
        X.require_release('s3_capture_release.json', X.stage_contract('s3_capture'))
    X.T.verify_pins('fit')
    X.provenance('s3_capture' + ('_preflight' if a.preflight else ''))
    import torch
    from transformers import AutoModel
    torch.backends.cuda.matmul.allow_tf32 = False
    common, _ = FX.phase2()
    sampling = FX.mse25_sampling()
    c = FX.config()
    seqs = X.read(PKG / 'data/s3_sequences.json')
    assert X.sha(PKG / 'data/s3_sequences.json') == X.read(PKG / 'data/s3_sequences_receipt.json')['sha256']
    out = PKG / ('validation_s3' if a.preflight else 's3') / 'features'
    models = {side: AutoModel.from_pretrained(common.path(c[f'{side}_model']), torch_dtype=torch.bfloat16,
                                              attn_implementation='sdpa', local_files_only=True).cuda().eval()
              for side in ('target', 'source')}

    def capture(ids, prompt):
        pos = sampling.select_positions(common.digest(ids), prompt, len(ids), 'prompt_response')
        feats = {}
        with torch.inference_mode():
            x = torch.tensor([ids], device='cuda')
            for side, model in models.items():
                layers = c[f'{side}_layers']
                assert all(0 <= i < model.config.num_hidden_layers - 1 for i in layers)
                o = model(input_ids=x, use_cache=False, output_hidden_states=True)
                feats[side] = torch.cat([o.hidden_states[i + 1][0] for i in layers], -1)[pos].cpu().contiguous()
                del o
        return pos, feats['target'], feats['source']

    # pairing contract: recapture training trajectories and compare with the training features
    qcache = FX.quarter(c)
    pairing = []
    for i in range(PAIRING_ROWS):
        r = qcache.rows[i]
        saved = common.read(common.path(r['tokens_file']))
        ids, prompt = saved['full_ids'], saved['prompt_length']
        assert common.digest(ids) == r['token_hash']
        pos, ht, hs = capture(ids, prompt)
        row = qcache.load(i)
        assert row['positions'] == pos
        rel = lambda u, v: float((u.float() - v.float()).norm() / v.float().norm())  # noqa: E731
        pairing.append(dict(index=i, id=r['id'], positions=len(pos), target_rel_err=rel(ht, row['paired_target']),
                            source_rel_err=rel(hs, row['paired_source']),
                            target_bit_identical=bool(torch.equal(ht, row['paired_target'])),
                            source_bit_identical=bool(torch.equal(hs, row['paired_source']))))
        print('pairing', pairing[-1], flush=True)
    t0 = time.time()
    summary = dict(preflight=a.preflight, pairing=pairing, tasks={})
    for task in TASKS:
        items = seqs['tasks'][task][:2] if a.preflight else seqs['tasks'][task]
        (out / task).mkdir(parents=True, exist_ok=True)
        n_pos = 0
        for item in items:
            ids, prompt = item['full_ids'], item['prompt_length']
            dest = out / task / f"{common.digest(item['id'])}.pt"
            if dest.exists():
                n_pos += len(torch.load(dest, weights_only=True, mmap=True)['positions'])
                continue
            pos, ht, hs = capture(ids, prompt)
            assert torch.isfinite(ht).all() and torch.isfinite(hs).all()
            payload = dict(id=item['id'], task=task, positions=pos, prompt_length=prompt, sequence_length=len(ids),
                           token_hash=common.digest(ids), paired_target=ht, paired_source=hs,
                           contract_sha256=X.T.CONFIG_REVISION)
            tmp = dest.with_suffix('.tmp')
            torch.save(payload, tmp)
            tmp.replace(dest)
            n_pos += len(pos)
        summary['tasks'][task] = dict(sequences=len(items), positions=n_pos)
        print('S3 capture', task, summary['tasks'][task], f'{time.time() - t0:.0f}s', flush=True)
    summary['seconds'] = time.time() - t0
    X.write(out.parent / 'capture_summary.json', summary)
    print('S3_CAPTURE_DONE', json.dumps(summary['tasks']), flush=True)


if __name__ == '__main__':
    main()
