"""Run the fixed KiCad AUF checkpoint on two disjoint prompt shards."""
import os
import subprocess
import sys

ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
assert len(ids) == 2, ids

processes = []
for worker, device in enumerate(ids):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": device}
    processes.append(
        subprocess.Popen(
            [
                sys.executable,
                "evaluate.py",
                "--variant",
                "adapted",
                "--worker",
                str(worker),
                "--workers",
                "2",
                "--cap",
                "2048",
                "--results-suffix",
                "_cap2048",
            ],
            env=env,
        )
    )

status = [process.wait() for process in processes]
assert status == [0, 0], status
