"""Explicitly resume reviewed stages after BOTH original allocations terminate.
Preserves old claims/failures, uses unchanged commands, and redirects downstream
completion dependencies. Trainers/evaluators enforce their own checkpoint hashes.
Run on the login node; never infers failure from an observation timeout.
"""
import argparse,json,subprocess,time
from pathlib import Path
TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',action='append',required=True);a=p.parse_args()
    raw=subprocess.check_output(['sacct','-n','-X','-j','33960,33961','--format=JobIDRaw,State','-P'],text=True)
    states={v[0]:v[1].split()[0].rstrip('+') for line in raw.splitlines() if len(v:=line.split('|'))>=2 and v[0] in ('33960','33961')}
    assert len(states)==2 and all(s in TERMINAL for s in states.values()), states
    root=Path('/scratch/node08/yashas.kotre/spec_decode/experiments/dflash_mse50_20260914')
    path=root/'stages.json';stages=json.loads(path.read_text());changes=[]
    for name in a.stage:
        matches=[s for s in stages if s['id']==name];assert len(matches)==1
        old=matches[0];node=old['node'];project=Path('/scratch')/node/'yashas.kotre/spec_decode'
        queue=project/'experiments/dflash_mse50_20260914/queue'
        assert not (queue/(name+'.done')).exists(), 'Already complete'
        claim=json.loads((queue/(name+'.claim')).read_text())
        assert any(x in claim['command'] for x in ('--jobid=33960','--jobid=33961'))
        proc=Path('/proc')/str(claim['pid'])/'cmdline'
        if proc.exists():
            argv=proc.read_bytes().split(b'\0')
            assert name.encode() not in argv, 'Original srun process still live'
        newname=name+'_resume33992_33993'
        assert not any(s['id']==newname for s in stages), 'Resume already queued'
        new=dict(old,id=newname,resumes_stage=name)
        olddone=str(queue/(name+'.done'));newdone=str(queue/(newname+'.done'))
        for stage in stages:
            stage['requires']=[newdone if r==olddone else r for r in stage.get('requires',[])]
        stages.insert(0,new)
        changes.append({'old_stage':old,'new_stage':new,'claim':claim,
                        'failure':json.loads((queue/(name+'.failed')).read_text()) if (queue/(name+'.failed')).exists() else None})
    audit=Path(__file__).resolve().parent/'validation'/f'allocation_resume_{time.time_ns()}.json'
    audit.parent.mkdir(exist_ok=True);audit.write_text(json.dumps({'terminal_states':states,'changes':changes},indent=2)+'\n')
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(stages,indent=2)+'\n');temp.replace(path)
    print('Queued',len(changes),'explicit resumes; preserved original claims/failures:',audit)
if __name__=='__main__':main()
