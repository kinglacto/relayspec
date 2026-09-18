"""Wait for the current confirmation controller to finish before seed replication."""
from common import *
import time
import control as s
if __name__=='__main__':
    p=R/'results/confirmation_compression.json'
    while not p.exists():time.sleep(15)
    d=json.loads(p.read_text());assert all(x['exact']==128 and not x['differences'] for x in d.values())
    primary=json.loads((R/'results/confirmation.json').read_text())
    assert all(x['exact']==128 for target in primary['targets'].values() for x in target.values())
    s.c.state('three_seed_replication')
    from repeat_r2 import run
    run();s.c.state('completed_rank_compression_confirmation_three_seeds')
