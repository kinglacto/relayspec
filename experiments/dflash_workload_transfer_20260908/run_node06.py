"""Keep all four evaluation GPUs allocated across the complete remaining study."""
from common import *
from launch_node06 import SAFE,fetch_many
import control_node06 as s
from node06_worker import CONDITIONS

def ref_rows(w,t):
    rows=json.loads((R/f'measurements/node06full_{w}_{t}_ar/ar.json').read_text())['rows']
    assert len(rows)==128
    return {x['group_id']:x for x in rows}

def main():
    assert json.loads((R/'validation/migration_node06.json').read_text())['passed']
    assert all(x['exact']==8 and not x['differences'] for x in json.loads((R/'validation/fullcheck_tokens.json').read_text()).values())
    s.c.state('node06_evaluation_pending_or_running')
    s.tasks([s.shell('node06_all_evaluations','python node06_worker.py',SAFE)],gpus=4,minutes=60)
    paths=[f'measurements/node06full_{w}_{t}_{v}/{"ar" if v=="ar" else "native" if v=="original" else "mapped"}.json' for w,t,vs in CONDITIONS for v in ['ar']+vs]
    paths += [f'validation/node06probe_{w}_{t}_{v}.json' for w,t,_ in CONDITIONS for v in ['ar','original']]
    fetch_many(paths)
    audit={}
    for w,t,vs in CONDITIONS:
        refs=ref_rows(w,t)
        for v in vs:
            side='native' if v=='original' else 'mapped'
            d=json.loads((R/f'measurements/node06full_{w}_{t}_{v}/{side}.json').read_text())
            assert d['complete'] and len(d['rows'])==128
            bad=[x['group_id'] for x in d['rows'] if x['output_ids']!=refs[x['group_id']]['output_ids'] or x['finish_reason']!=refs[x['group_id']]['finish_reason']]
            audit[f'{w}_{t}_{v}']={'exact':128-len(bad),'differences':bad}
    put(R/'validation/node06full_tokens.json',audit)
    assert all(not x['differences'] for x in audit.values())
    import report_node06
    report_node06.main();s.c.state('complete_node06_cross_workload_exact128')

if __name__=='__main__':
    try:main()
    except Exception as exc:s.c.state('stopped '+repr(exc));raise
