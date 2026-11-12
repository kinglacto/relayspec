#!/usr/bin/env python3
"""Amendment A1.5 (2026-11-11): compare E7 with the 4,096 surviving records of the paper's own T3 rollouts
(/home/yashas.kotre/spec_decode/phase2_shared_audit/T3/{cohort.json,tokens/}). Node08 CPU job, read-only on the paper records.

  check_paper_t3_render.py            G1 gate: e7_collect.render (the staged Llama-3.2-3B tokenizer, '11 Sep 2026' header,
                                      enable_thinking False) must reproduce the paper's prompt ids of all 4,096 records
                                      (full_ids[:length - response_length]); the cohort's target revision must be the pinned one.
  check_paper_t3_render.py --responses after G2 (D2 consistency, not a gate): share of the 4,096 records whose E7 greedy
                                      response equals the paper's exactly, and the mean shared-prefix fraction.
Writes node_reports/generate/paper_t3_render_check.json or paper_t3_response_overlap.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

PAPER = Path('/home/yashas.kotre/spec_decode/phase2_shared_audit/T3')


def paper_rows():
    cohort = E.read(PAPER / 'cohort.json')
    assert cohort['target_revision'] == E.LLAMA3B_REVISION, cohort['target_revision']
    out = {}
    for r in cohort['rows']:
        t = E.read(r['tokens_file'] if Path(r['tokens_file']).is_file() else PAPER / 'tokens' / Path(r['tokens_file']).name)
        full = t['full_ids']
        assert len(full) == r['length']
        cut = r['length'] - r['response_length']
        out[r['id']] = dict(prompt=full[:cut], response=full[cut:])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--responses', action='store_true'); a = ap.parse_args()
    E.guard('generation_authorized' if a.responses else 'collection_preflight_authorized')
    import e7_collect as C
    paper = paper_rows()
    rows = {r['id']: r for r in C.frozen_rows()}
    missing = sorted(set(paper) - set(rows))
    if not a.responses:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(E.ROOT / E.LLAMA3B, local_files_only=True)
        diff = [rid for rid, p in paper.items() if rid in rows and C.render(tok, rows[rid]['messages']) != p['prompt']]
        res = dict(paper_records=len(paper), in_e7_cohort=len(paper) - len(missing), missing_from_e7=missing[:20], prompt_id_mismatches=len(diff),
                   first_mismatches=diff[:10], tokenizer_files={f: E.sha(E.ROOT / E.LLAMA3B / f) for f in
                                                                 ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'generation_config.json')
                                                                 if (E.ROOT / E.LLAMA3B / f).is_file()},
                   passed=not diff and not missing, job_id=os.environ.get('SLURM_JOB_ID'))
        E.node_report('generate/paper_t3_render_check.json', res)
    else:
        gen = sorted((HERE / 'pair_collection' / E.GEN_PAIR / E.DOMAIN).glob('*'))
        assert len(gen) == 1, gen
        same, prefix, n = 0, 0.0, 0
        for rid, p in paper.items():
            r = E.read(gen[0] / 'rollouts' / f'{E.stem(rid)}.json')
            assert r['prompt_token_ids'] == p['prompt'], rid
            a_, b_ = r['output_ids'], p['response']
            k = next((i for i, (x, y) in enumerate(zip(a_, b_)) if x != y), min(len(a_), len(b_)))
            same += a_ == b_
            prefix += k / max(len(a_), len(b_))
            n += 1
        res = dict(records=n, identical_responses=same, identical_share=same / n, mean_shared_prefix_fraction=prefix / n,
                   job_id=os.environ.get('SLURM_JOB_ID'))
        E.node_report('generate/paper_t3_response_overlap.json', res)
    print('PAPER_T3_CHECK', json.dumps({k: v for k, v in res.items() if k not in ('tokenizer_files',)})[:1500], flush=True)


if __name__ == '__main__':
    main()
