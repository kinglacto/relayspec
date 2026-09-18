import os
if os.environ.get('SD_CAPTURE_INDEX'):
 import capture_runtime
 capture_runtime.install()
if os.environ.get('SD_VERIFIER_AUDIT'):
 import verifier_audit
 verifier_audit.install()
