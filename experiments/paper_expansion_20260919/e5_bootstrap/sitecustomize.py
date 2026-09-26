"""Apply only existing family-specific runtime extensions before vLLM imports."""
import os,runpy
if os.environ.get('EXPANSION_T4_BOOTSTRAP'):
    runpy.run_path(os.environ['EXPANSION_T4_BOOTSTRAP'])
elif os.environ.get('EXPANSION_VLLM_FAMILY')=='cross':
    from vllm_runtime import install
    install()
elif os.environ.get('EXPANSION_VLLM_FAMILY')=='lora':
    from lora_draft_sharing import install
    install()
