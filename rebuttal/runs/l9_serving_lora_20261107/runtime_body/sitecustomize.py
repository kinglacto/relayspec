import lora_draft_sharing
lora_draft_sharing.install()
import batch_runtime
batch_runtime.install()
import os
if os.environ.get("SD_BATCH_MODE")=="body":
 import l9_body_runtime
 l9_body_runtime.install()
