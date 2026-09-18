import os
if os.environ.get("SD_TRANSFER_MODE") in {"naive","mapped"}:
 import transfer_runtime
 transfer_runtime.install()
import verifier_audit
verifier_audit.install()
