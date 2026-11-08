#!/usr/bin/env python3
"""Contract diff of L7 against the paper's EAGLE-3 records (CPU; local).

  python3 -B verify_contracts.py            static part; writes audit/static_contract_diff.txt
  python3 -B verify_contracts.py <copy>     + run-time part on a read-only node copy

Static (S):
 S1 every reused source has its pinned SHA-256; the compat/EAGLE tree digest (51 .py files; cnets.py = the patched file
    recorded in dflash_ready_20260913/setup/eagle_compat.json) and the paper records read by the audits.
 S2 capture_eagle.py: exactly the two location substitutions (printed).
 S3 train.py: maps arm = exactly the two location substitutions (the compiled code is the paper trainer); LoRA arms = the
    same two + the eight trainable-part substitutions (printed); LR transform (O2 only) touches exactly the three 1e-4 literals
    and is the identity at 1e-4.
 S4 evaluator: two substitutions in phase1_eagle_auf_20260916/evaluate.py, one in phase1_extensions_20260916/evaluate.py
    (printed); the paper wrapper's own replacements are untouched.
 S5 LoRA config = the paper's body-LoRA config (alpha 2r, dropout 0, bias none, q/k/v/o/gate/up/down); the per-rank count
    65,024 follows from the released EAGLE-3 config (data/reference/eagle3_qwen3_4b_config.json, sha256 = manifest).
Run-time (R): R1 every fit/gate summary vs the paper's (phase1_eagle_auf_20260916/{runs,gate}/<d>/summary.json): allowed
differences = timing/loss history (+ trainable_parameters, initializer, arm for LoRA arms; + lr for O2); R2 every
measurement header vs the paper pass-0 header of its domain: allowed = export_sha256, worker/workers.
"""
import difflib
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l7 as C  # noqa: E402
import l7_capture  # noqa: E402
import l7_evaluate  # noqa: E402
import l7_train  # noqa: E402

SUMMARY_FREE = {'training_seconds', 'history'}
LORA_SUMMARY = {'trainable_parameters', 'initializer', 'arm'}


def changed(a, b):
    return [l for l in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm='', n=0)
            if l.startswith(('+', '-')) and not l.startswith(('+++', '---'))]


def static():
    out = []
    C.verify_pins(local=True)
    cp = C.read(C.READY / 'setup/eagle_compat.json')['patched_sha256']
    assert cp == C.PINS['experiments/dflash_ready_20260913/compat/EAGLE/eagle/model/cnets.py']
    out.append(f'S1 pins OK ({len(C.PINS)} sources, {len(C.LOCAL_PINS)} paper records, compat tree {C.COMPAT_TREE_SHA[:12]}; cnets.py = recorded patch)')
    d = changed(l7_capture.SOURCE.read_text(), l7_capture.substituted_source())
    assert len(d) == 4, d
    out.append('S2 capture_eagle.py substitutions:\n    ' + '\n    '.join(d))
    src = l7_train.SOURCE.read_text()
    dm, dl = changed(src, l7_train.substituted_source('maps')), changed(src, l7_train.substituted_source('lora'))
    assert len(dm) == 4 and len(dl) == 18, (len(dm), len(dl))   # 10 substitutions on 9 lines (two share the summary line)
    out.append('S3 train.py, maps arm (locations only; = paper trainer):\n    ' + '\n    '.join(dm))
    out.append('S3 train.py, LoRA arms:\n    ' + '\n    '.join(dl))
    import ast
    t = l7_train._LR(); ast.fix_missing_locations(t.visit(ast.parse(l7_train.substituted_source('lora'))))
    assert len(t.lines) == l7_train.LR_LITERALS
    out.append(f'S3 LR transform (O2 only): 1e-4 literals at lines {t.lines}; not applied at the paper LR')
    do = changed(l7_evaluate.OUTER.read_text(), l7_evaluate.outer_source())
    assert len(do) == 4, do
    inner = (C.P1X / 'evaluate.py').read_text()
    di = changed(inner, l7_evaluate.L7_INNER(inner))
    assert len(di) == 2, di
    out.append('S4 evaluator substitutions:\n    ' + '\n    '.join(do + di))
    cfg = C.read(PKG / 'data/reference/eagle3_qwen3_4b_config.json')
    assert C.sha(PKG / 'data/reference/eagle3_qwen3_4b_config.json') == C.EAGLE_FILES['config.json']
    h, q, kv, i = cfg['hidden_size'], cfg['num_attention_heads'] * cfg['head_dim'], cfg['num_key_value_heads'] * cfg['head_dim'], cfg['intermediate_size']
    per = (2 * h + q) + 2 * (2 * h + kv) + (q + h) + 3 * (h + i)
    assert per == C.LORA_PER_RANK == 65024 and cfg['num_hidden_layers'] == 1
    assert C.lora_config(128) == dict(r=128, lora_alpha=256, lora_dropout=0, bias='none', target_modules=C.LORA_TARGETS)
    out.append(f'S5 LoRA per rank {per} (q/k/v read 2 x hidden = {2 * h}); r128 = {128 * per:,}, r302 = {302 * per:,} vs maps {C.MAPS_PARAMS:,}')
    return out


def runtime(copy):
    out = []
    for f in sorted(copy.glob('fit/*/*/*/summary.json')):
        aid, kind, d = f.parts[-4], f.parts[-3], f.parts[-2]
        paper = C.read(C.P1A / ('gate' if kind == 'gate' else 'runs') / d / 'summary.json') \
            if (C.P1A / ('gate' if kind == 'gate' else 'runs') / d / 'summary.json').exists() else None
        if paper is None:
            continue
        s = C.read(f)
        diff = sorted(k for k in set(s) | set(paper) if s.get(k) != paper.get(k))
        allowed = SUMMARY_FREE | (LORA_SUMMARY if C.base_arm(aid) != 'maps' else set()) | ({'lr'} if C.lr_of(aid) != C.PAPER_LR else set())
        out.append(f'R1 {aid}/{kind}/{d}: differs in {diff} {"OK" if set(diff) <= allowed else "MISMATCH"}')
    for f in sorted(copy.glob('eval/*/pass*/measurements/*.json')) + sorted(copy.glob('repro/pass0/measurements/*.json')):
        m = C.read(f); d = m['domain']
        paper = C.read(C.ROOT / C.PAPER_PASS0.get(d, C.PAPER_PASS0['math'])[0]) if d in C.PAPER_PASS0 else None
        if paper is None:
            out.append(f'R2 {f.relative_to(copy)}: cap {m["cap"]} timing {m["timing"]!r}'); continue
        keys = set(m) - {'rows'}
        diff = sorted(k for k in keys | (set(paper) - {'rows'}) if m.get(k) != paper.get(k))
        out.append(f'R2 {f.relative_to(copy)}: header differs in {diff} {"OK" if set(diff) <= {"export_sha256", "worker", "workers"} else "MISMATCH"}')
    return out


def main():
    lines = static()
    text = '\n'.join(lines)
    (PKG / 'audit').mkdir(exist_ok=True)
    (PKG / 'audit/static_contract_diff.txt').write_text(text + '\n')
    print(text)
    if len(sys.argv) > 1:
        print('\n'.join(runtime(Path(sys.argv[1]))))
    print('STATIC_CONTRACTS_OK')


if __name__ == '__main__':
    main()
