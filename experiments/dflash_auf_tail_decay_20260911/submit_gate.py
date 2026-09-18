import control as c,json
from launch import EXTRA
from queue_remaining import submit
c.shell('bounded_gate','python prepare.py\npython validate_loss.py\n'+ '\n'.join(f'SD_DOMAIN={d} torchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag check_{d} --epochs 1 --max-steps 2\nSD_DOMAIN={d} python validate_export.py --tag check_{d}\nSD_DOMAIN={d} python evaluate.py --gate --variant hybrid' for d in ['math','kicad','nanocoder']),EXTRA)
c.sync();c.c.reconcile()
b=json.loads((c.c.ROOT/'turing_budget.json').read_text());parents=[x['slurm_job_id'] for x in b['active_reservations'] if x['gpu_count']>0 and x['family']!=c.R.name]
j=submit('bounded_gate',2,35,parents,'afterany');print('GATE',j)
