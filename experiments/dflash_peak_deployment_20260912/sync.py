from pathlib import Path
import subprocess,sys,tarfile,shlex
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
stage='/home/yashas.kotre/spec_decode/peak_deployment_stage_20260912';c.ssh('mkdir -p '+stage)
with tarfile.open(R/'setup/code.tar.gz','w:gz') as t:
 for p in [*R.glob('*.py'),*R.glob('*.sh'),*R.glob('*.md'),*(R/'setup/runtime').glob('*.py')]:t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
subprocess.run(['scp',str(R/'setup/code.tar.gz'),c.USER+'@turing.iiit.ac.in:'+stage+'/code.tar.gz'],check=True)
print(c.ssh('ssh node09 '+shlex.quote('cd /tmp/yashas.kotre/spec_decode && tar xzf '+stage+'/code.tar.gz')))
# Reuse the previously prepared five-W bank and established explicit-ID workload.
cmd='cd /tmp/yashas.kotre/spec_decode/experiments && cp dflash_fivew_deployment_20260912/setup/triple_bank.pt dflash_peak_deployment_20260912/setup/ && cp dflash_fivew_deployment_20260912/setup/requests_oracle_trial0.json dflash_peak_deployment_20260912/setup/original_oracle.json'
print(c.ssh('ssh node09 '+shlex.quote(cmd)))
# Only the six small canonical router prompt JSONs are required from node06.
rels=['dflash_lora_pilot_20260906/setup/math_train.json','dflash_workload_transfer_20260908/setup/math_eval.json','dflash_kicad_mapping_20260908/setup/train.json','dflash_kicad_mapping_20260908/setup/eval.json','dflash_nanocoder_20260909/setup/train.json','dflash_nanocoder_20260909/setup/eval.json']
for rel in rels:
 dst='/tmp/yashas.kotre/spec_decode/experiments/'+rel
 c.ssh('ssh node09 '+shlex.quote('mkdir -p '+str(Path(dst).parent)))
 c.ssh('scp '+shlex.quote('/scratch/node06/yashas.kotre/spec_decode/experiments/'+rel)+' node09:'+shlex.quote(dst))
