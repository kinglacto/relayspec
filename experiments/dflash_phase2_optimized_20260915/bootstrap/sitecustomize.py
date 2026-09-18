import os
if os.environ.get('PHASE2_VLLM_TRANSFER')=='1':
 from vllm_runtime import install
 install()
if os.environ.get('CROSS_BRIDGE')=='1':
 from experiments.handoff_transfer.cross.runtime import install
 install()
