import os
if os.environ.get('PHASE2_VLLM_TRANSFER')=='1':
 from vllm_runtime import install
 install()
