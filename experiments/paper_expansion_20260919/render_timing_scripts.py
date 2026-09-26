"""Files only: the revised timing campaign has no automatic submitter."""
from common import *
from render_scripts import render
from timing_matrix import timing_matrix,canonical_checkpoint

def command(e):
    root='experiments/'+HERE.name
    if e['stage']=='E5':return [f'{root}/vllm_long.py','--config',f"{root}/resolved/{e['id']}.json"]
    args=[f'{root}/evaluate.py','--method',e['method'],'--temperature',str(e['temperature']),'--timing-pass',str(e['timing_pass'])]
    if e.get('pair'):args+=['--pair',e['pair'],'--task',e['workload']]
    else:args+=['--size',e['size'],'--domain',e['domain']]
    if e['method']=='mapped':
        original=e.get('checkpoint')=='canonical_original' or (e['stage']=='E4' and 'subset42' in e['fit'])
        ck=canonical_checkpoint(e) if original else f"{root}/fits/{e['fit']}/export/"+('overrides.safetensors' if e.get('pair') else 'model.safetensors')
        args+=['--checkpoint',ck]
    if e['stage']=='E4':args+=['--profile-bridge']
    return args

def main():
    m=timing_matrix();write(HERE/'timing_matrix.json',m)
    for e in m['evaluations']:
        args=command(e)
        # Prefix keeps already audited legacy scripts/config IDs untouched.
        render('timing_'+e['id'],args,1,180 if e['stage']=='E5' else 90)
        render('timing_'+e['id']+'_preflight',args+['--preflight'],1,30)
    print('Prepared',2*len(m['evaluations']),'timing scripts; full execution remains paused')

if __name__=='__main__':main()
