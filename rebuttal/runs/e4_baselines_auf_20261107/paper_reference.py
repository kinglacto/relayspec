#!/usr/bin/env python3
"""Paper reference for E4: every Table 6 number per (arm, task, seed), parsed from the two source documents that the paper's
build (ICLR_v2/build_sd2.py) reads, and cross-checked against the paper's audit record ICLR_v2/audit/sd2_data.json.
CPU only, reads only. Writes data/paper_reference.json.

  python3 paper_reference.py            -> PAPER_REFERENCE_OK
"""
import hashlib
import re
import statistics as st
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_e4 import PAPER_EVAL, PAPER_RECIPE, PKG, ROOT, SEEDS, TASKS, read, write  # noqa: E402

SD2_SRC = ROOT / 'sd2_comparison2.md'
OMNI_SRC = ROOT / 'omnidraft_results.md'
AUDIT = ROOT / 'ICLR_v2/audit/sd2_data.json'
AUDIT_HASHES = ROOT / 'ICLR_v2/audit/sd2_hashes.json'
DOMS = {'GSM8K': 'gsm8k', 'KiCad': 'kicad', 'NanoCoder': 'nanocoder'}
# seed-table arm labels in sd2_comparison2.md section 1.4 -> E4 arm keys
SEED_ARMS = {'AR': 'ar', 'Unadapted': 'unadapted', 'SD²+AUF': 'sd2_auf_frozen', 'SD²+KL (frozen)': 'sd2_kl_frozen',
             'SD²+KL (full)': 'sd2ft_kl', 'RelaySpec+AUF': 'relayspec_auf'}
AUDIT_KEYS = {'sd2_kl': 'sd2_kl_frozen', 'sd2_full': 'sd2ft_kl', 'relayspec': 'relayspec_auf', 'omnidraft': 'omnidraft_rkl'}


def num(cell):
    """'172.61' -> 172.61; '155.38–155.58' -> (155.38, 155.58); '1.272×' -> 1.272; '—' -> None."""
    c = cell.strip().strip('*').rstrip('×').replace(',', '')
    if c in ('—', '-', '', 'n/a¹'):
        return None
    if '–' in c:
        lo, hi = c.split('–')
        return (float(lo.rstrip('×')), float(hi.rstrip('×')))
    return float(c)


def parse_sd2(text):
    lines = text.splitlines()
    start, stop = lines.index('### 1.4 Seed-wise data'), lines.index('### 1.5 Fitting cost')
    out, cur = {}, None
    for line in lines[start:stop]:
        m = re.match(r'\*\*(GSM8K|KiCad|NanoCoder)\*\*', line)
        if m:
            cur = DOMS[m.group(1)]
            continue
        if not (cur and line.startswith('|')):
            continue
        c = [x.strip() for x in line.strip('|').split('|')]
        if len(c) != 6 or not c[0].isdigit():
            continue
        arm = SEED_ARMS[c[1].strip('*')]
        rec = dict(tau=num(c[2]), tps=num(c[3]), x_unadapted=num(c[4]), x_ar=num(c[5]))
        out.setdefault(arm, {}).setdefault(cur, {})[int(c[0])] = rec
    hm = {}
    i3 = lines.index('### 1.3 Harmonic mean across the 3 workloads (vs. unadapted)')
    for line in lines[i3:i3 + 12]:
        c = [x.strip().strip('*') for x in line.strip('|').split('|')] if line.startswith('|') else []
        if len(c) == 2 and c[1].endswith('×'):
            hm[c[0]] = float(c[1].rstrip('×'))
    cost = {}
    i5 = lines.index('### 1.5 Fitting cost')
    for line in lines[i5:lines.index('### 1.6 SD² with the drafter fine-tuned (SD²\'s own main method)')]:
        c = [x.strip() for x in line.strip('|').split('|')] if line.startswith('|') else []
        if len(c) == 8 and c[0] in ('SD²', 'RelaySpec', 'SD² (drafter fine-tuned)'):
            cost[f'{c[0]}/{c[1]}/{c[2]}'] = dict(params=c[3].rstrip('‡'), fit_seconds_2gpu=float(c[5].rstrip('s')),
                                                  peak_mem=c[6])
    return out, hm, cost


def parse_omni(text):
    lines = text.splitlines()
    out = {}
    for line in lines[lines.index('## All measurements per seed'):]:
        c = [x.strip() for x in line.strip('|').split('|')] if line.startswith('|') else []
        if len(c) == 13 and c[0] in DOMS:
            d, s = DOMS[c[0]], int(c[1])
            out.setdefault(d, {})[s] = dict(tps=float(c[2]), tps_pooled=float(c[3]), unadapted_tps=float(c[4]),
                                            x_unadapted=float(c[5]), tau=float(c[6]), unadapted_tau=float(c[7]),
                                            output_tokens=int(c[8].replace(',', '')), total_seconds=float(c[9].replace(',', '')),
                                            verification_steps=int(c[10].replace(',', '')), fit_seconds_2gpu=float(c[12]))
    fit1 = re.search(r'took ([\d,]+) / ([\d,]+) / ([\d,]+) s on average for GSM8K / NanoCoder / KiCad', text)
    fit_1gpu = dict(zip(['gsm8k', 'nanocoder', 'kicad'], [float(x.replace(',', '')) for x in fit1.groups()]))
    return out, fit_1gpu


def build():
    sd2_text, omni_text = SD2_SRC.read_text(), OMNI_SRC.read_text()
    src_sha = {SD2_SRC.name: hashlib.sha256(sd2_text.encode()).hexdigest(),
               OMNI_SRC.name: hashlib.sha256(omni_text.encode()).hexdigest()}
    assert src_sha == read(AUDIT_HASHES), ('source documents differ from the hashes recorded by the paper build', src_sha)
    sd2, hm_doc, cost = parse_sd2(sd2_text)
    omni, omni_fit_1gpu = parse_omni(omni_text)
    cells = {}
    for arm in ('sd2_auf_frozen', 'sd2_kl_frozen', 'sd2ft_kl', 'relayspec_auf'):
        cells[arm] = {d: {s: dict(x_unadapted=sd2[arm][d][s]['x_unadapted'], tau=sd2[arm][d][s]['tau'],
                                  tps=sd2[arm][d][s]['tps']) for s in SEEDS} for d in TASKS}
    cells['omnidraft_rkl'] = {d: {s: dict(x_unadapted=omni[d][s]['x_unadapted'], tau=omni[d][s]['tau'], tps=omni[d][s]['tps'],
                                          unadapted_tps=omni[d][s]['unadapted_tps']) for s in SEEDS} for d in TASKS}
    unadapted = {d: {s: dict(tps=sd2['unadapted'][d][s]['tps'], tau=sd2['unadapted'][d][s]['tau']) for s in SEEDS} for d in TASKS}
    ar = {d: {s: sd2['ar'][d][s]['tps'] for s in SEEDS} for d in TASKS}
    # implied per-cell reference = TPS / ratio (shows which unadapted pass each paper cell divided by)
    implied = {a: {d: {s: round(v['tps'] / v['x_unadapted'], 2) for s, v in cells[a][d].items()} for d in TASKS} for a in cells}
    summary = {}
    for a in cells:
        means = {d: st.mean(cells[a][d][s]['x_unadapted'] for s in SEEDS) for d in TASKS}
        summary[a] = dict(means=means, sd={d: st.stdev(cells[a][d][s]['x_unadapted'] for s in SEEDS) for d in TASKS},
                          hm=st.harmonic_mean(list(means.values())),
                          hm_by_seed=[st.harmonic_mean([cells[a][d][s]['x_unadapted'] for d in TASKS]) for s in SEEDS])
    # cross-check against the paper's audit record (the numbers the paper prints)
    audit = read(AUDIT)
    for k, a in AUDIT_KEYS.items():
        for d in TASKS:
            assert [cells[a][d][s]['x_unadapted'] for s in SEEDS] == audit['seed'][d][k], (a, d)
            assert [cells[a][d][s]['tau'] for s in SEEDS] == audit['tau'][d][k], (a, d)
        assert abs(summary[a]['hm'] - audit['hm'][k]) < 1e-12, (a, summary[a]['hm'], audit['hm'][k])
    labels = {'RelaySpec+AUF': 'relayspec_auf', 'SD²+KL (drafter fine-tuned)': 'sd2ft_kl',
              'SD²+KL (frozen drafter)': 'sd2_kl_frozen', 'SD²+AUF (frozen drafter)': 'sd2_auf_frozen'}
    for label, a in labels.items():
        # the document's HM column is computed from rounded 3-seed means (sd2_kl_frozen: 1.251 there, 1.2504 from seeds,
        # 1.250 in Appendix A.1); allow that rounding only
        assert abs(summary[a]['hm'] - hm_doc[label]) < 0.0015, (label, summary[a]['hm'], hm_doc[label])
    # OmniDraft per-seed unadapted references are the SD2 rows' per-seed references (build_sd2.py comment)
    for d in TASKS:
        for s in SEEDS:
            u = unadapted[d][s]['tps']
            want = omni[d][s]['unadapted_tps']
            assert (u == want) if not isinstance(u, tuple) else (u[0] <= want <= u[1]), (d, s, u, want)
    ref = dict(
        sources=dict(sha256=src_sha, documents=[str(SD2_SRC.relative_to(ROOT)), str(OMNI_SRC.relative_to(ROOT))],
                     audit_record=str(AUDIT.relative_to(ROOT)), paper_table='ICLR_v2 Table 6 (sections/sd2_main.tex, generated/sd2_rows.tex)'),
        provenance=dict(
            runs_by='partner Slurm user mukund.hebbar (account priyesh.shukla), WorkDir /home/mukund.hebbar/sd2_baseline',
            dates='2026-09-19 .. 2026-09-26, nodes node07/node08 (L40S); job list in data/partner_sacct_20260919_20260927.psv',
            fitting_data='4,096 cached target rollouts + 5-tap features per task, fresh draw disjoint from earlier splits by '
                         'group_id; rollout response cap 4,096 (generate_vllm.py TRAIN_CAP); corrected Sep 20-21 prompt formats',
            eval_prompts='128 held-out prompts per task, fresh and disjoint from training (appear nowhere else in our experiments)',
            access='not readable from yashas.kotre: /home/mukund.hebbar is mode 0700 without ACL; no copy on any node scratch, '
                   'in ~/spec_decode, ~/rebuttal_backup_20261006 or the local repository (data/access_check_20261107.txt)'),
        cells=cells, unadapted=unadapted, ar=ar, implied_reference=implied, summary=summary, hm_doc=hm_doc,
        fit_cost=dict(sd2_doc=cost, omnidraft_2gpu={d: st.mean(omni[d][s]['fit_seconds_2gpu'] for s in SEEDS) for d in TASKS},
                      omnidraft_1gpu_evaluated_checkpoints=omni_fit_1gpu),
        omnidraft_measurements=omni, recipe=PAPER_RECIPE, eval_protocol=PAPER_EVAL)
    return ref


def main():
    ref = build()
    write(PKG / 'data/paper_reference.json', ref)
    for a, v in ref['summary'].items():
        print(f"{a:16s} " + ' '.join(f"{d} {v['means'][d]:.3f}" for d in TASKS) + f"  HM {v['hm']:.3f}")
    print('PAPER_REFERENCE_OK')


if __name__ == '__main__':
    main()
