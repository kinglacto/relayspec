"""CPU audit of downloaded bounded serving outputs; never releases full runs."""
from common import *
from aggregate import vllm_metrics

def main():
    passed=[];invalid=[]
    for file in sorted((HERE/'validation/remote_audit').glob('*/preflight_vllm/*.json')):
        data=read(file);contract=data['contract'];rows=data['rows']
        if not data.get('complete') or not data.get('timing_valid') or data.get('jit_events')!=0:
            invalid.append(dict(file=str(file.relative_to(ROOT)),cell=contract['cell']['id'],
                                reason='Incomplete or JIT-contaminated interval; preserved, not usable'))
            continue
        assert len(rows)==len({r['id'] for r in rows})==4
        assert [r['cap'] for r in rows]==[1,16,64,contract['output_cap']]
        assert all('L40S' in worker.get('device_name',worker.get('device','')) for worker in data['worker_after'])
        for row in rows:
            assert 0<len(row['output_ids'])<=row['cap'] and row['seconds']>0
            assert row.get('jit_events',0)==0 and row['finish_reason'] in ['stop','length']
            assert len(row['input_ids'])+row['cap']<=contract['engine_args']['max_model_len']
            if row['finish_reason']=='length':assert len(row['output_ids'])==row['cap']
        metrics=vllm_metrics(rows,data['counter_windows'],contract['cell']['method'])
        passed.append(dict(file=str(file.relative_to(ROOT)),sha256=sha(file),cell=contract['cell']['id'],
                           method=contract['cell']['method'],cap=contract['output_cap'],
                           lens=[len(r['output_ids']) for r in rows],ends=[r['finish_reason'] for r in rows],
                           counter_windows=len(data['counter_windows']),verification_steps=metrics['verification_steps'],
                           passed=True))
    output=dict(passed=passed,valid_unique_cells=len({r['cell'] for r in passed}),invalid_preserved=invalid,
                manual_output_audit_complete=False,full_release=False,
                qualification='Runtime, capacity, termination and counter checks only; no answer-quality or semantic-equivalence claim')
    write(HERE/'validation/serving_schema_audit.json',output)
    print(output['valid_unique_cells'],'unique bounded cells pass; full runs remain gated')

if __name__=='__main__':main()
