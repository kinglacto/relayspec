"""Read-only tensor/sequence audit of downloaded missing-data preflight artifacts."""
import importlib.util
from common import *

def main():
    import torch
    torch.set_num_threads(2)
    src=ROOT/'experiments/dflash_mse25_20260914/sampling.py'
    spec=importlib.util.spec_from_file_location('collection_quarter_audit',src)
    quarter=importlib.util.module_from_spec(spec);spec.loader.exec_module(quarter)
    spec=importlib.util.spec_from_file_location('historical_feature_audit',ROOT/'experiments/dflash_phase2_20260913/common.py')
    historical=importlib.util.module_from_spec(spec);spec.loader.exec_module(historical)
    reports=[]
    quarantine=read(HERE/'validation/collection_backend_quarantine.json')
    excluded={Path(r['folder']).name for r in quarantine['affected']}
    if (HERE/'validation/collection_sampling_quarantine.json').exists():
        excluded|={r['contract'] for r in read(HERE/'validation/collection_sampling_quarantine.json')['affected']}
    for file in sorted((HERE/'validation/remote_audit').glob('*/preflight_collection/*/*/capture_summary.json')):
        summary=read(file);folder=file.parent;contract=read(folder/'contract.json');scope=contract['scope']
        if summary['contract'] in excluded:continue
        assert summary['complete'] and summary['preflight'] and digest(contract)==summary['contract']
        if scope.startswith('4b_'):
            assert summary['backend']=='canonical vLLM pooling/live LoRA'
            engine=read(folder/'capture_engine.json')
            assert engine['original_capture_sha256']==sha(ROOT/'experiments/dflash_lora_pilot_20260906/capture_runtime.py')
            assert engine['aux_layers']==[2,10,18,26,34] and engine['dense']
        raw=[read(p) for p in (folder/'rollouts').glob('*.json')]
        assert len(raw)==4 and {r['cap'] for r in raw}=={1,64,256,4096}
        assert {r['id'] for r in raw}<=set(contract['missing_ids'])
        skipped={r['id'] for r in summary['skipped']};checked=[]
        for row in raw:
            assert row['contract']==summary['contract']
            assert row['full_ids']==row['prompt_token_ids']+row['output_ids']
            assert 0<len(row['output_ids'])<=row['cap'] and row['finish_reason'] in ['stop','length']
            if row['finish_reason']=='length':assert len(row['output_ids'])==row['cap']
            if row['id'] in skipped:
                assert row['cap']==1 and len(row['output_ids'])==1
                continue
            sides=['target','source'] if scope.startswith('T') else ['target']
            features=[]
            for side in sides:
                payload=torch.load(folder/'features'/f"{digest(row['id'])}_{side}.pt",weights_only=True,mmap=True,map_location='cpu')
                assert payload['fingerprint']==summary['contract']
                if scope.startswith('T'):
                    cfg=read(ROOT/'experiments/dflash_phase2_20260913/configs'/f'{scope}.json')
                    assert payload['id']==row['id'];h=payload['features']
                    assert h.shape[1]==5*cfg[side+'_width_expected']
                    assert len(h)==len(payload['positions'])>0
                    if scope!='T4':
                        expected=quarter.select_positions(historical.digest(row['full_ids']),len(row['prompt_token_ids']),len(row['full_ids']),'prompt_response')
                        assert payload['positions']==expected
                else:
                    saved=payload['rows'][0];h=payload['features'][0]
                    assert saved['group_id']==row['id'] and saved['full_ids']==row['full_ids']
                    assert saved['prompt_token_ids']==row['prompt_token_ids'] and saved['output_ids']==row['output_ids']
                    assert h.shape==(len(row['full_ids']),12800 if scope.startswith('4b') else 20480)
                assert h.dtype==torch.bfloat16 and torch.isfinite(h).all()
                features.append(dict(side=side,shape=list(h.shape),finite=True))
            if scope.startswith('T'):assert features[0]['shape'][0]==features[1]['shape'][0]
            checked.append(dict(id=row['id'],response_tokens=len(row['output_ids']),end=row['finish_reason'],features=features))
        assert len(checked)==summary['records']==3
        reports.append(dict(scope=scope,contract=summary['contract'],passed=True,records=checked,
                            skipped=summary['skipped'],capture_summary_sha256=sha(file)))
    write(HERE/'validation/collection_tensor_audit.json',dict(scopes=reports,full_release=False,excluded_superseded_contracts=sorted(excluded),
          qualification='Sequence, coverage and tensor integrity only; representative text must be reviewed separately'))
    print('Validated complete collection scopes:',', '.join(r['scope'] for r in reports))

if __name__=='__main__':main()
