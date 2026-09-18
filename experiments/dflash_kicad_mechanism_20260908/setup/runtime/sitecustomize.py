import lora_draft_sharing
lora_draft_sharing.install()
import os
if os.environ.get('SD_CONTEXT_SCALE') is not None:
 import mechanism_runtime
 mechanism_runtime.install()
