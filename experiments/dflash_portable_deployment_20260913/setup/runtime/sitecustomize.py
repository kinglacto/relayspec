import os
if os.environ.get('SD_BATCH_MODE') in ['native','mapped']:
 import lora_draft_sharing
 lora_draft_sharing.install()
 import batch_runtime
 batch_runtime.install()
