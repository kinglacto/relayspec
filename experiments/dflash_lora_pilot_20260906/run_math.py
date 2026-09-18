"""One gated LoRA mapper run, at most four assistant GPU reservations."""
import json,hashlib
from pathlib import Path
import sweep_r3 as s
R=Path(__file__).resolve().parent

def launch():
 gate=json.loads((R/'validation/math_gate.json').read_text());assert gate['passed'] and gate['manually_audited']
 for name,digest in gate['source_sha256'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest
 s.c.state('math_full_rollouts_and_controls')
 s.tasks([s.shell('math_full_generate','python math_pipeline_r2.py generate --tag full --count 4096 --cap 4096')]+[s.shell('math_full_'+side,'python math_pipeline_r2.py bench --tag full --side '+side+' --count 128 --cap 2048') for side in ['ar','native']])
 s.c.state('math_full_paired_features')
 s.tasks([s.shell('math_full_capture_'+side,'SD_CAPTURE_INDEX='+s.REMOTE+'/setup/index_full.json python math_pipeline_r2.py capture --tag full --side '+side) for side in ['base','adapted']])
 s.c.state('math_full_fit_and_mapped_evaluation')
 s.tasks([s.shell('math_full_fit_eval','python math_pipeline_r2.py fit --tag full\npython math_pipeline_r2.py bench --tag full --side mapped --count 128 --cap 2048\npython math_report.py')])
 for f in ['results/math_summary.json','modules/full/summary.json','measurements/full/ar.json','measurements/full/native.json','measurements/full/mapped.json']:s.fetch(f)
 s.c.state('math_full_completed')
if __name__=='__main__':launch()
