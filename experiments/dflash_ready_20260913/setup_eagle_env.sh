#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${BASE_PYTHON:?Set existing GPU-capable Python; its torch wheel is reused}"
"$BASE_PYTHON" -m venv --system-site-packages .venv-eagle
# A nested venv does not inherit its parent venv's site-packages automatically.
base_site=$("$BASE_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
child_site=$(.venv-eagle/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
printf '%s\n' "$base_site" > "$child_site/eagle_base_runtime.pth"
install_args=()
if [[ -n "${EAGLE_WHEEL_DIR:-}" ]]; then
  install_args=(--no-index --find-links "$EAGLE_WHEEL_DIR" --no-deps)
fi
.venv-eagle/bin/python -m pip install "${install_args[@]}" transformers==4.53.3 peft==0.15.2 accelerate==1.9.0 tokenizers==0.21.4 huggingface-hub==0.36.0
PYTHONPATH="$PWD/compat/EAGLE" .venv-eagle/bin/python -c 'from eagle.model.ea_model import EaModel; import torch,transformers; print(torch.__version__,transformers.__version__)'
