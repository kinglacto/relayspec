"""Identical benchmark commands, consecutive evaluations within each GPU allocation."""
from common import *
from launch_node07 import SAFE, fetch_many
import control_node07 as s
from run_full_node07 import CONDITIONS, audit


def main():
    checked=json.loads((R/'validation/fullcheck_tokens.json').read_text())
    assert len(checked)==20 and all(x['exact']==8 and not x['differences'] for x in checked.values())
    complete=[('math','math',v) for v in ['original','math_fusion','math_body','math_rank2']]
    paths=[f'measurements/full_{w}_{t}_{v}/{"native" if v=="original" else "mapped"}.json' for w,t,v in complete]
    saved=fetch_many(paths)
    assert all(x['complete'] and len(x['rows'])==128 for x in saved.values())
    pending=[(w,t,v) for w,t,vs in CONDITIONS for v in vs if (w,t,v) not in complete]
    assert len(pending)==16
    stages=[]
    allocation={}
    for i in range(4):
        workload=pending[i::4]
        allocation[str(i)]=workload
        commands='\n'.join(f'python evaluate_r2.py --workload {w} --target {t} --variant {v} --tag full --model-tag full --count 128' for w,t,v in workload)
        stages.append(s.shell('finish_bundle_'+str(i),commands,SAFE))
    put(R/'setup/eval_bundles.json',{'assignments':allocation,'completed_before_bundling':complete,
        'reason':'Node07 became contended between stages; cancelled four pending zero-runtime jobs29272–29275 and retain each new allocation across four evaluations.',
        'benchmark_change':'None: each evaluation still launches an independent identical process; no model-state sharing or timing-contract change.'})
    s.c.state('cross_workload_full_bundled_pending_or_running')
    s.tasks(stages,minutes=35)
    fetch_many([f'measurements/full_{w}_{t}_{v}/{"native" if v=="original" else "mapped"}.json' for w,t,vs in CONDITIONS for v in vs])
    audit('full',128)
    import report_node07
    report_node07.main()
    s.c.state('complete_cross_workload_exact128')


if __name__=='__main__':
    try: main()
    except Exception as exc:
        s.c.state('stopped '+repr(exc))
        raise
