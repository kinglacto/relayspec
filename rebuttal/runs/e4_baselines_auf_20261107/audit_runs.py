#!/usr/bin/env python3
"""Machine audit + run-time contract diff of one E4 stage, on a fetched node copy (CPU, local). Writes
validation/<stage>_release.json; --approve (after a human read the report) sets manual_audit=true when every check passed.

  python3 audit_runs.py --stage <stage> --copy <local copy of the node package> --tree <local copy of the partner share> [--approve]

stages: capture_preflight capture fit_preflight fit relayspec_refit eval_preflight eval retime
Per run
  A1 completed: e4_receipt.json exit 0; run_contract.json for the approved binding; the executed command equals the binding
     argv (+ the preflight overrides) exactly -> nothing was changed at run time.
  A2 one software state per stage: identical library versions and python in every run of the stage.
  A3 fits: steps (512; preflight > 0), finite final loss, checkpoint files present; trainable parameters equal the paper record
     (or the paper count within rounding); lr / grad_clip / weight_decay recorded by the trainer equal the paper record of the
     same (task, seed) cell, seed equals the cell seed, objective equals the pre-registered AUF value (contract diff vs paper).
  A4 evaluations: finite per-request TPS, n_prompts 128 (preflight: the bounded count), tau > 0; cap and prompt hash equal the
     paper record of the same cell.
  Amendment 2 (2026-11-07): the expected commands and the per-run rebinding spec come from e4_run.plan_run (identical code);
  the staged partner tree must be unchanged after every run; A5 capture: every split has the expected rows, feature widths
  (12,800 5-tap, 2,560 target-hidden) and the group_id order the partner fits read (responses order under the bound worker
  layout: load_feature_shards sorts the shard files); trainer keys the partner trainer does not record (result_schema
  unrecorded_keys, hard-coded in the pinned source) are reported, not compared; a preflight fit may stop before the epoch
  loss is recorded.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import binding_lib as bl  # noqa: E402
from common_e4 import (NEW_ARMS, NODE_PARTNER, NODE_PKG, NODE_RUNS, OPTIONAL_O1, PAPER_EVAL, PAPER_RECIPE, PKG, SEEDS, TASKS,  # noqa: E402
                       digest, read, require_release, run_dir, write)
from e4_run import key_path, plan_run  # noqa: E402

STAGES = ['capture_preflight', 'capture', 'fit_preflight', 'fit', 'relayspec_refit', 'eval_preflight', 'eval', 'retime']


def expected(stage, case):
    pf = stage.endswith('_preflight')
    if stage.startswith('capture'):
        return [('capture', 'capture', d, 'all', pf) for d in TASKS] if case == 'A2' else []
    if stage == 'fit_preflight':
        arms = list(NEW_ARMS) + (['relayspec_auf'] if case == 'A2' else [])
        return [('fit', a, d, '42', True) for a in arms for d in TASKS]
    if stage == 'fit':
        return [('fit', a, d, str(s), False) for a in NEW_ARMS for d in TASKS for s in SEEDS]
    if stage == 'relayspec_refit':
        return [('fit', 'relayspec_auf', d, str(s), False) for d in TASKS for s in SEEDS] if case == 'A2' else []
    if stage == 'eval_preflight':
        return [('eval', a, d, '42', True) for a in list(NEW_ARMS) + ['relayspec_auf'] for d in TASKS] + \
               [('eval', 'unadapted', d, '0', True) for d in TASKS]
    if stage == 'eval':
        return [('eval', a, d, str(s), False) for a in list(NEW_ARMS) + ['relayspec_auf'] for d in TASKS for s in SEEDS] + \
               [('eval', 'unadapted', d, str(p), False) for d in TASKS for p in (0, 1, 2)]
    if stage == 'retime':
        return [('eval', a, d, str(s), False) for a in OPTIONAL_O1 for d in TASKS for s in SEEDS]
    raise ValueError(stage)


def node_to_copy(path, copy):
    return Path(str(path).replace(NODE_PKG, str(copy)))


def paper_values(tree, rec_path, keys):
    """Values of the paper record at `keys` (only for JSON records; job scripts give None)."""
    if not (tree and rec_path and rec_path.endswith('.json')):
        return {}
    p = Path(tree) / rec_path
    if not p.exists():
        return {}
    obj = read(p)
    return {k: key_path(obj, v) for k, v in keys.items() if v}


def close(a, b):
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    except (TypeError, ValueError):
        return a == b


def expected_order(tree, task, commands):
    """group_ids in the order load_feature_shards() reads them, per split, for the bound extract_features commands."""
    out = {}
    for argv in commands:
        _, o = bl.parse_argv(argv)
        sp, k, w, size = o.get('--split', 'train'), int(o.get('--worker', 0)), int(o.get('--workers', 1)), int(o.get('--shard-size', 64))
        rows = read(Path(tree) / f'data/responses/{task}_{sp}.json')
        pw = math.ceil(len(rows) / w)
        mine = rows[k * pw:min(len(rows), k * pw + pw)]
        for i in range(0, len(mine), size):
            out.setdefault(sp, []).append((f'{sp}_shard{i // size:04d}_w{k}.pt', [r['group_id'] for r in mine[i:i + size]]))
    return {sp: [g for _, gs in sorted(v) for g in gs] for sp, v in out.items()}


def audit(stage, copy, tree, b, rel):
    P, rows, soft = [], [], set()
    rs = b['result_schema']
    for st_, arm, d, key, pf in expected(stage, b['case']):
        plan = plan_run(b, st_, arm, d, key, pf)
        rd = node_to_copy(plan['rd'], copy)
        tag = f'{st_}{"_pf" if pf else ""}/{arm}/{d}/{key}'
        row = dict(run=tag)
        if not (rd / 'e4_receipt.json').exists():
            P.append(f'{tag}: no receipt'); rows.append(row); continue
        rc, ct = read(rd / 'e4_receipt.json'), read(rd / 'run_contract.json')
        row.update(exit=rc.get('exit'), seconds=rc.get('seconds'))
        if rc.get('exit') != 0:
            P.append(f'{tag}: exit {rc.get("exit")}')
        if rc.get('n_partner_tree_changed') or rc.get('pins_after'):
            P.append(f'{tag}: the staged partner tree changed during the run')
        if ct.get('binding_sha256') != rel['binding_sha256']:
            P.append(f'{tag}: run used another binding')
        if ct.get('commands') != plan['commands']:
            P.append(f'{tag}: executed command differs from the approved binding')
        spec = rd / 'rebind.json'
        if not spec.exists() or read(spec) != json.loads(json.dumps(plan['spec'])):
            P.append(f'{tag}: rebinding spec differs from the approved binding')
        soft.add(json.dumps([ct.get('python'), ct.get('versions')], sort_keys=True))
        c = plan['cell']
        unrec = set(rs.get('per_arm', {}).get(arm, {}).get('unrecorded_keys', []))
        if st_ == 'capture' and rc.get('exit') == 0:
            cap = read(rd / 'e4_capture.json') if (rd / 'e4_capture.json').exists() else {}
            want = expected_order(tree, d, [x for x in (c['preflight_commands'] if pf else c['commands'])]) if tree else {}
            for cache, dim in (('sd2_features', 12800), ('sd2_target_hidden', 2560)):
                for sp, gids in want.items():
                    got = cap.get(f'{cache}/{d}/{sp}', {})
                    if got.get('group_ids') != gids:
                        P.append(f'{tag}: {cache}/{sp}: {got.get("rows")} rows, group_id order differs from the bound layout')
                    if got.get('dims') != [dim] or got.get('dtypes') != ['torch.bfloat16']:
                        P.append(f'{tag}: {cache}/{sp}: dims {got.get("dims")} dtypes {got.get("dtypes")}')
            row.update(capture={k: v.get('rows') for k, v in cap.items() if isinstance(v, dict)})
        if st_ == 'fit' and rc.get('exit') == 0:
            f = rc.get('fit', {})
            base = NEW_ARMS[arm]['base'] if arm in NEW_ARMS else arm
            recipe = PAPER_RECIPE[base]
            pv = paper_values(tree, c.get('paper_record'), rs['fit_keys'])
            sw = b['loss_switch'].get(arm, {})
            row.update(fit=f, paper=pv)
            steps = f.get('steps')
            if not (isinstance(steps, (int, float)) and (steps > 0 if pf else steps == recipe['updates'])):
                P.append(f'{tag}: steps {steps}')
            fl = f.get('final_loss')
            if not (isinstance(fl, (int, float)) and math.isfinite(fl)) and not (pf and fl is None):
                P.append(f'{tag}: final loss {fl}')
            n = f.get('trainable_params')
            if pv.get('trainable_params') is not None:
                if n != pv['trainable_params']:
                    P.append(f'{tag}: trainable params {n} != paper record {pv["trainable_params"]}')
            elif not (isinstance(n, int) and abs(n - recipe['trainable_params']) <= recipe['trainable_params_tolerance']):
                P.append(f'{tag}: trainable params {n} vs paper {recipe["trainable_params"]}')
            for k in ('lr', 'grad_clip', 'weight_decay'):
                ref = pv.get(k, recipe.get(k))
                if f.get(k) is None and k in unrec:
                    row.setdefault('unrecorded', []).append(k); continue
                if ref is not None and not close(f.get(k), ref):
                    P.append(f'{tag}: {k} {f.get(k)} != paper {ref}')
            if f.get('seed') is not None and int(f['seed']) != int(key):
                P.append(f'{tag}: seed {f.get("seed")} != {key}')
            if arm in NEW_ARMS and sw.get('mode') == 'option' and str(f.get('objective')).lower() != str(sw['e4_value']).lower():
                P.append(f'{tag}: objective {f.get("objective")} != {sw["e4_value"]}')
            if arm in NEW_ARMS and sw.get('mode') == 'option' and pv.get('objective') is not None \
                    and str(pv['objective']).lower() != str(sw['paper_value']).lower():
                P.append(f'{tag}: paper record objective {pv["objective"]} != {sw["paper_value"]}')
            if arm in NEW_ARMS and sw.get('mode') == 'substitution':
                log = rd / 'stderr.log'
                txt = log.read_text(errors='replace') if log.exists() else ''
                if '"loss": {"file": "%s"' % sw['trainer_file'] not in txt:
                    P.append(f'{tag}: no E4_PARTNER_EXEC record of the loss substitution in stderr.log')
            missing = [k for k, v in rc.get('checkpoints', {}).items() if not v] or ([] if rc.get('checkpoints') else ['<none recorded>'])
            if missing:
                P.append(f'{tag}: checkpoint files missing {missing}')
        if st_ == 'eval' and rc.get('exit') == 0:
            r = read(rd / 'e4_result.json') if (rd / 'e4_result.json').exists() else {}
            pv = paper_values(tree, c.get('paper_record'), {k: v for k, v in rs['eval_keys'].items() if k in ('cap', 'prompt_sha256')})
            row.update(tps=r.get('tps_mean_recomputed', r.get('tps_mean')), tau=r.get('tau'), n=r.get('n_prompts'))
            if not r.get('finite'):
                P.append(f'{tag}: non-finite or missing TPS')
            if not pf and r.get('n_prompts') != PAPER_EVAL['prompts_per_task']:
                P.append(f'{tag}: n_prompts {r.get("n_prompts")}')
            if not (isinstance(r.get('tau'), (int, float)) and r['tau'] > 0):
                P.append(f'{tag}: tau {r.get("tau")}')
            if r.get('cap') is not None and int(r['cap']) != int(pv.get('cap') or PAPER_EVAL['cap']):
                P.append(f'{tag}: cap {r.get("cap")} != paper {pv.get("cap") or PAPER_EVAL["cap"]}')
            if pv.get('prompt_sha256') and r.get('prompt_sha256') != pv['prompt_sha256']:
                P.append(f'{tag}: prompt hash differs from the paper record')
        rows.append(row)
    if len(soft) > 1:
        P.append(f'A2: {len(soft)} different software states in one stage: {sorted(soft)[:3]}')
    return P, rows, sorted(soft)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=STAGES, required=True)
    ap.add_argument('--copy', required=True, help='local copy of the node package directory (rsync, README 8)')
    ap.add_argument('--tree', help='local copy of the partner share (paper records)')
    ap.add_argument('--approve', action='store_true')
    a = ap.parse_args()
    rel = require_release('bind_check.json')
    b = bl.load_binding(PKG / 'binding/partner_binding.json')
    problems, rows, soft = audit(a.stage, Path(a.copy), a.tree, b, rel)
    exp = expected(a.stage, b['case'])
    out = PKG / f'validation/{a.stage}_release.json'
    contract = dict(stage=a.stage, binding=rel['binding_sha256'], runs=[r['run'] for r in rows])
    write(out, dict(passed=not problems and bool(exp), manual_audit=bool(a.approve and not problems and exp),
                    contract=digest(contract), n_expected=len(exp), problems=problems, software=soft, runs=rows))
    for p in problems[:60]:
        print('PROBLEM', p)
    print(f'{a.stage}: {len(exp)} runs, {len(problems)} problems ->', 'RELEASE_PASSED' if not problems and exp else 'RELEASE_FAILED')
    sys.exit(0 if not problems and exp else 1)


if __name__ == '__main__':
    main()
