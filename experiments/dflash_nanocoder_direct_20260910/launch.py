from pathlib import Path
import control as c
R=Path(__file__).resolve().parent;B=c.BASE;P=B+'/experiments/dflash_lora_pilot_20260906'
EXTRA=f'''export PYTHONPATH={c.REMOTE}/setup/runtime:{c.REMOTE}:{P}/setup/safe_draft_runtime:{P}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT={P}/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR={P}/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR={P}/setup/cache_safe_v1/triton
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK'''
if __name__=='__main__':
 c.shell('tail','python prepare_remote.py\npython tail.py',EXTRA);c.sync();c.c.submit('tail',gpus=1,minutes=15)
