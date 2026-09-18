"""Overlap the final control only after the other controller stops submitting GPUs."""
from common import *
import time
import control as s
if __name__=='__main__':
    # This is the final GPU stage in repeat_r2.py. After its last submission,
    # that controller only waits, fetches and reports: no concurrent job-list writes.
    while True:
        jobs=json.loads((R/'setup/jobs.json').read_text())
        if any(x['stage']=='repeat_eval_44_fusion_svd2_from_r56' for x in jobs):break
        time.sleep(15)
    from body_compression_study import run
    run();s.c.state('completed_rank_and_compression_study')
