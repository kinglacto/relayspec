"""Finish authorized training; never launch superseded 16k evaluation."""
import controller_r2 as c
try:
 c.state('rollout_generation; evaluation2048 being specified')
 c.wait(['27629','27630'])
 for phase,stages in [('paired_feature_capture',['capture_4','capture_8']),('mapper_fit_export_validation',['train'])]:
  c.state(phase);c.wait([c.submit(x) for x in stages])
 c.state('training_complete; awaiting evaluation2048 controller')
except Exception as e:
 c.state('stopped: '+repr(e));raise
