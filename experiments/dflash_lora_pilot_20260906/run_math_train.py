"""One gated LoRA mapper run, at most four assistant GPU reservations."""
import json,hashlib
from pathlib import Path
import sweep_r3 as s
R=Path(__file__).resolve().parent

def launch():
 gate=json.loads((R/'validation/math_training_gate.json').read_text());assert gate['passed'] and gate['manually_audited']
 for name,digest in gate['source_sha256'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest
 s.c.state('math_full_rollouts_and_controls')
 s.tasks([s.shell('math_full_generate','python math_pipeline_r2.py generate --tag full --count 4096 --cap 4096')])
 s.c.state('math_full_paired_features')
 s.tasks([s.shell('math_full_capture_'+side,'SD_CAPTURE_INDEX='+s.REMOTE+'/setup/index_full.json python math_pipeline_r2.py capture --tag full --side '+side) for side in ['base','adapted']])
 s.c.state('math_full_fit_and_mapped_evaluation')
 s.tasks([s.shell('math_full_fit','python math_pipeline_r2.py fit --tag full')])
 s.fetch('modules/full/summary.json')
 s.c.state('math_training_complete_evaluation_pending')
if __name__=='__main__':launch()
