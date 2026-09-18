"""Resume the final AR prompt after timeout; preserve earlier rows and original recipes."""
from common import *
from launch_node07 import SAFE, fetch_many
import control_node07 as s
from run_full_node07 import CONDITIONS, audit


def main():
    partial = fetch_many(['measurements/full_math_math_ar/ar.json'])['measurements/full_math_math_ar/ar.json']
    assert len(partial['rows']) == 127 and not partial['complete']
    put(R/'validation/ar_math_math_timeout_partial.json', partial)
    s.c.state('resuming_last_math_AR_prompt_after_timeout')
    s.tasks([s.shell('ar_math_math_resume1',
        'cp -n measurements/full_math_math_ar/ar.json validation/ar_math_math_timeout_partial.json\n'
        'python evaluate_r2.py --workload math --target math --variant ar --tag full', SAFE)], minutes=5)
    refs = fetch_many([f'measurements/full_{w}_{t}_ar/ar.json' for w,t,_ in CONDITIONS])
    current = refs['measurements/full_math_math_ar/ar.json']
    assert current['complete'] and len(current['rows']) == 128
    assert current['rows'][:127] == partial['rows']
    put(R/'validation/ar_resume.json', {'passed': True, 'original_job': '29231',
        'reason': 'Shell timeout at660seconds; exit124; 127completed rows preserved exactly',
        'unchanged_rows': 127, 'new_rows': 1,
        'timing_note': 'Last prompt measured in a newly initialized identical runtime on node07; startup and warmup excluded.'})
    for tag,count in [('fullcheck',8),('full',128)]:
        s.c.state('cross_workload_'+tag)
        s.tasks([s.shell(f'{tag}_{w}_{t}_{v}',
            f'python evaluate_r2.py --workload {w} --target {t} --variant {v} --tag {tag} --model-tag full --count {count}', SAFE)
            for w,t,vs in CONDITIONS for v in vs], minutes=12)
        fetch_many([f'measurements/{tag}_{w}_{t}_{v}/{"native" if v=="original" else "mapped"}.json'
            for w,t,vs in CONDITIONS for v in vs])
        audit(tag,count)
    import report_node07
    report_node07.main()
    s.c.state('complete_cross_workload_exact128')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        s.c.state('stopped '+repr(exc))
        raise
