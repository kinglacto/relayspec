# Environment reproduction guide

Recorded 19 September 2026 from live Turing package metadata, saved environment snapshots and setup scripts. This inventory has not been tested as a fresh end-to-end installation. Package versions do not capture local source patches.

## Main runtime

The saved September 12 snapshot reports Python 3.12.13, Linux x86_64, NVIDIA L40S, driver 575.57.08, Torch 2.13.0+cu129 and vLLM 0.28.0+cu129. The driver is recorded provenance, not a claimed minimum. Use a CUDA-compatible driver on execution nodes.

The main environment is `/home/yashas.kotre/.venv`, with Python 3.12 site-packages. It was moved from `/home/yashas.kotre/opsd/.venv` on 6 October 2026; executable entry points and activation scripts use the new path. The old `opsd` directory, including its compatibility symlink and installation wheels, was subsequently deleted at the user's request. Historical launchers referencing `opsd/.venv` must use `/home/yashas.kotre/.venv` instead. It supports DFlash training, feature extraction, Transformers standalone evaluation and vLLM generation/serving. Backend settings still come from each study's launcher.

Scratch permissions do not automatically grant access to this home-directory environment. Build a separate environment if necessary. Project roots are `/tmp/yashas.kotre/spec_decode` on compute nodes and `/scratch/nodeXX/yashas.kotre/spec_decode` from the controller. Node06–node09 have accessible project copies; node12 has filesystem problems.

### Complete installed package list

These 216 pins were read from installed distribution metadata. They include transitive and utility dependencies. This is not a hash-locked resolver specification. Historical snapshots independently agree on the principal Torch/vLLM/Transformers/PEFT/Triton/safetensors versions.

```text
Jinja2==3.1.6
MarkupSafe==3.0.3
PyJWT==2.13.0
PyYAML==6.0.3
Pygments==2.21.0
absl-py==2.5.0
accelerate==1.14.0
agent-detector==1.1.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.3
aiosignal==1.4.0
annotated-doc==0.0.5
annotated-types==0.8.0
anthropic==1.3.0
antlr4-python3-runtime==4.13.2
anyio==4.14.2
apache-tvm-ffi==0.1.11
astor==0.8.1
attrs==26.1.0
blake3==1.0.9
cachetools==7.1.8
cbor2==6.1.4
certifi==2026.7.22
cffi==2.1.1
charset-normalizer==3.5.1
click==8.5.0
cloudpickle==3.1.2
compressed-tensors==0.17.0
cryptography==50.0.1
cuda-bindings==12.9.7
cuda-core==1.1.1
cuda-pathfinder==1.8.0
cuda-python==12.9.7
cuda-tile==1.5.0
cuda-toolkit==12.9.1
datasets==5.0.1
defusedxml==0.7.1
depyf==0.20.0
detect-installer==0.1.0
dill==0.4.1
dnspython==2.8.0
docstring_parser==0.18.0
einops==0.8.2
email-validator==2.3.0
fastapi==0.136.3
fastapi-cli==0.0.32
fastapi-cloud-cli==0.24.0
fastar==0.12.0
fastsafetensors==0.3.3
filelock==3.32.5
flashinfer-cubin==0.6.16.post3
flashinfer-jit-cache==0.6.16.post3+cu129
flashinfer-python==0.6.16.post3
frozenlist==1.8.0
fsspec==2026.6.0
googleapis-common-protos==1.75.2
grpcio==1.83.1
h11==0.16.0
hf-xet==1.6.0
httpcore==1.0.9
httpcore2==2.12.0
httptools==0.8.0
httpx==0.28.1
httpx2==2.12.0
huggingface_hub==1.29.0
humming-kernels==0.1.12
idna==3.19
ijson==3.5.1
interegular==0.3.3
jiter==0.16.0
jmespath==1.1.0
joblib==1.6.0
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
lark==1.2.2
latex2sympy2_extended==1.11.0
llguidance==1.7.6
llvmlite==0.47.0
lm-format-enforcer==0.11.3
loguru==0.7.3
markdown-it-py==4.2.0
math-verify==0.9.0
mcp==2.1.1
mcp-types==2.1.1
mdurl==0.1.2
mistral_common==1.11.7
ml_dtypes==0.6.0
model-hosting-container-standards==0.1.16
mpmath==1.3.0
msgspec==0.21.1
multidict==6.7.1
multiprocess==0.70.19
nccl4py==0.5.0
networkx==3.6.1
ninja==1.13.2
nltk==3.9.1
numba==0.65.0
numpy==2.3.5
nvidia-cublas-cu12==12.9.1.4
nvidia-cuda-cccl==13.3.3.4.1
nvidia-cuda-crt==13.3.73
nvidia-cuda-cupti-cu12==12.9.79
nvidia-cuda-nvcc==13.3.73
nvidia-cuda-nvdisasm==13.3.73
nvidia-cuda-nvrtc==13.3.33
nvidia-cuda-nvrtc-cu12==12.9.86
nvidia-cuda-runtime==13.3.29
nvidia-cuda-runtime-cu12==12.9.79
nvidia-cudnn-cu12==9.20.0.48
nvidia-cudnn-frontend==1.28.0
nvidia-cufft-cu12==11.4.1.4
nvidia-cufile-cu12==1.14.1.1
nvidia-curand-cu12==10.3.10.19
nvidia-cusolver-cu12==11.7.5.82
nvidia-cusparse-cu12==12.5.10.65
nvidia-cusparselt-cu12==0.8.1
nvidia-cutlass-dsl==4.6.2
nvidia-cutlass-dsl-libs-base==4.6.2
nvidia-cutlass-dsl-libs-core==4.6.2
nvidia-cutlass-dsl-libs-cu12==4.6.2
nvidia-cutlass-dsl-libs-cu13==4.6.2
nvidia-ml-py==13.610.43
nvidia-nccl-cu12==2.29.7
nvidia-nvjitlink-cu12==12.9.86
nvidia-nvshmem-cu12==3.4.5
nvidia-nvtx-cu12==12.9.79
nvidia-nvvm==13.3.73
nvtx==0.2.15
openai==3.7.0
openai-harmony==0.0.8
opencv-python-headless==5.0.0.93
opentelemetry-api==1.44.0
opentelemetry-exporter-otlp==1.44.0
opentelemetry-exporter-otlp-proto-common==1.44.0
opentelemetry-exporter-otlp-proto-grpc==1.44.0
opentelemetry-exporter-otlp-proto-http==1.44.0
opentelemetry-proto==1.44.0
opentelemetry-sdk==1.44.0
opentelemetry-semantic-conventions==0.65b0
opentelemetry-semantic-conventions-ai==0.5.1
outlines_core==0.2.14
packaging==26.3
pandas==3.0.5
partial-json-parser==0.2.1.1.post7
peft==0.20.0
pillow==12.3.0
pip==25.0.1
prometheus-fastapi-instrumentator==8.1.0
prometheus_client==0.26.0
propcache==0.5.2
protobuf==6.33.6
psutil==7.2.2
py-cpuinfo==9.0.0
pyarrow==25.0.1
pybase64==1.5.0
pycountry==26.2.16
pycparser==3.0
pydantic==2.13.5
pydantic-extra-types==2.11.1
pydantic-settings==2.15.0
pydantic_core==2.46.5
pynvvideocodec==2.0.4
python-dateutil==2.9.0.post0
python-dotenv==1.2.3
python-json-logger==4.2.0
python-multipart==0.0.32
pyzmq==27.2.0
quack-kernels==0.6.4
referencing==0.37.0
regex==2026.9.3
requests==2.34.2
rich==15.0.0
rich-toolkit==0.20.3
rignore==0.8.1
rouge_score==0.1.2
rpds-py==2026.6.3
safetensors==0.8.0
sentencepiece==0.2.2
sentry-sdk==2.68.1
setproctitle==1.3.7
setuptools==80.10.2
shellingham==1.5.4
six==1.17.0
sniffio==1.3.1
sse-starlette==3.4.8
starlette==1.6.0
supervisor==4.3.0
sympy==1.14.0
tabulate==0.10.0
tiktoken==0.14.0
tilelang==0.1.12
tokenizers==0.23.1
tokenspeed-mla==0.1.8
tokenspeed-triton==3.8.10.post20260721
torch==2.13.0+cu129
torch_c_dlpack_ext==0.1.5
torchaudio==2.11.0+cu129
torchcodec==0.16.0+cu129
torchvision==0.28.0+cu129
tqdm==4.70.0
transformers==5.16.1
triton==3.7.1
truststore==0.10.4
typer==0.27.2
typing-inspection==0.4.4
typing_extensions==4.16.0
urllib3==2.7.0
uvicorn==0.52.4
uvloop==0.22.1
vllm==0.28.0+cu129
watchfiles==1.2.0
websockets==17.1
xgrammar==0.2.3
xxhash==4.0.1
yarl==1.24.5
z3-solver==4.15.4.0
```

## EAGLE: separate compatibility environment

Do not install these older overrides into the main environment. The observed node08 environment is `experiments/dflash_ready_20260913/.venv-eagle`, also Python 3.12. It inherits the base Torch stack and overrides these six distributions:

```text
accelerate==1.9.0
huggingface-hub==0.36.0
peft==0.15.2
pip==25.0.1
tokenizers==0.21.4
transformers==4.53.3
```

The tracked `experiments/dflash_ready_20260913/setup_eagle_env.sh` creates a venv with system-site-packages and explicitly adds the parent site-packages through `eagle_base_runtime.pth`. It explicitly pins five packages; the list above records all six distributions observed in the overlay.

```bash
export BASE_PYTHON=/absolute/path/to/main-env/bin/python
bash experiments/dflash_ready_20260913/setup_eagle_env.sh
```

Set `EAGLE_WHEEL_DIR` for offline installation. In that mode the script uses `--no-index --find-links` and `--no-deps`; remaining dependencies must be available from the base environment. Preserve the tracked `experiments/dflash_ready_20260913/compat/EAGLE` implementation. Phase 1 EAGLE AUF workers explicitly select this environment.

## Wheels and rebuilding

Use Python 3.12/Linux x86_64-compatible wheels and the exact CUDA build tags above. Original URLs and hashes for every installed package are not available in this inventory. Do not silently substitute a different Torch or vLLM CUDA build. Exact build-tagged wheels may need the original index or an authorized wheel archive rather than default PyPI.

Save the main package block above as `main-runtime.txt`. With access to the required package sources, assemble wheels and install into a fresh environment:

```bash
python3.12 -m pip download --only-binary=:all: -r main-runtime.txt -d /path/to/wheels
python3.12 -m venv /path/to/main-env
/path/to/main-env/bin/python -m pip install --no-index --find-links=/path/to/wheels -r main-runtime.txt
/path/to/main-env/bin/python -m pip check
```

The download step needs the appropriate source for CUDA-specific packages. These commands are a rebuild procedure, not a tested universal installer. Investigate resolution failures instead of upgrading pins automatically. Wheels and virtual environments are intentionally excluded from GitHub.

### DFlash source wheel

The standalone benchmark imports `experiments/dflash_transformers_20260912/upstream/dflash`; preserve this relative layout and its provenance file. Installing DFlash elsewhere does not recreate that import path.

- Wheel: `dflash-0.1.0-py3-none-any.whl`
- URL: https://files.pythonhosted.org/packages/01/d6/7d9ccb78d957097e58f0a45181bca89771c4230b3adc904d2f3409dc71d1/dflash-0.1.0-py3-none-any.whl
- SHA-256: `b3fe38d9413efc30a952c8b38b34f1dcc696ba6d7b865acbf540a34cc53afaa2`

Restore the study upstream directory from scratch, or reconstruct it from this hash-verified wheel and restore the saved provenance. Check the study source hashes for any additional patches.

### Historical SGLang environment

This was a separate early environment, not the final DFlash/vLLM or EAGLE runtime. Do not replace the main Torch stack with these wheels. The retained manifest lists these hashes; it does not establish that the wheel binaries are still stored locally:

```text
80e988147f773f4490ac443775480a56d98ec9147b393623c9ce4bf03a0e03c5  wheelhouse/sglang-cu129/sgl_deep_gemm-0.1.7+cu129-py3-none-manylinux2014_x86_64.whl
9968834a95e4b09f702549285f6210eade0d268b3b7e52b35aff1c6529fb8022  wheelhouse/sglang-cu129/torch-2.9.1+cu129-cp312-cp312-manylinux_2_28_x86_64.whl
9d400246b3f2512e2c33611e1bb6a2f252c499c5019e9f331f9c9ee215be95ab  wheelhouse/sglang-cu129/sglang_kernel-0.4.6.post1+cu129-cp310-abi3-manylinux2014_x86_64.whl
a663aea7f1d830e656d55bd10d43597a421511cafaaccc5c37ddf498431fc761  wheelhouse/sglang-cu129/torchaudio-2.9.1+cu129-cp312-cp312-manylinux_2_28_x86_64.whl
a854a68b11caf6b4b55c241a44378a7cdede7ede325db85c955f131506703bc6  wheelhouse/sglang-cu129/sglang-0.5.10.post1-py3-none-any.whl
b91365669f0ca775e49f941fd542e89759e544bf5982b043b9e447f785179856  wheelhouse/sglang-cu129/torchvision-0.24.1+cu129-cp312-cp312-manylinux_2_28_x86_64.whl

```

Historical dependency constraints extracted from the SGLang wheel (not a complete installed-version lock):

```text
# Mandatory SGLang 0.5.10.post1 runtime dependencies, extracted from its wheel
# metadata. The CUDA core stack is staged separately in this directory.
IPython
aiohttp
apache-tvm-ffi>=0.1.5,<0.2
anthropic>=0.20.0
blobfile==3.0.0
build
compressed-tensors
cuda-python==12.9
datasets
einops
fastapi
flashinfer_python==0.6.7.post3
flashinfer_cubin==0.6.7.post3
gguf
interegular
llguidance>=0.7.11,<0.8.0
modelscope
msgspec
ninja
numpy
nvidia-cutlass-dsl>=4.4.1
nvidia-ml-py
openai-harmony==0.0.4
openai==2.6.1
orjson
outlines==0.1.11
packaging
partial_json_parser
pillow
prometheus-client>=0.20.0
psutil
py-spy
pybase64
pydantic
python-multipart
pyzmq>=25.1.2
quack-kernels>=0.3.0
requests
scipy
sentencepiece
setproctitle
flash-attn-4>=4.0.0b4
soundfile==0.13.1
tiktoken
timm==1.0.16
torch_memory_saver==0.0.9
torchao==0.9.0
torchcodec==0.9.1
tqdm
mistral_common>=1.9.0
transformers==5.3.0
uvicorn
uvloop
watchfiles
xgrammar==0.1.32
smg-grpc-servicer>=0.5.0

```

## Source dependencies and system tools

- Retain each study's runtime patches, bootstrap scripts, `sitecustomize.py`, compatibility modules and `PYTHONPATH` order. Version numbers alone cannot reproduce patched inference behavior.
- Standard DFlash standalone evaluation uses Transformers/SDPA. Serving uses vLLM with its own attention and compilation settings; installing FlashAttention alone does not make the backends equivalent.
- Keep the pinned SpecForge training source and study-specific losses. Early objective reports cite revision `953d43a`; later runs require their own source manifests rather than assuming one universal revision.
- `runtime_515` is an optional diagnostic overlay selected by `replicate_base.py` and `replicate_upstream.py`. It is not the standard benchmark environment. Node08 had no installed-distribution metadata for that overlay; no complete overlay lock is claimed here.
- Ignored upstream trees, model weights and feature caches must be restored from scratch or their pinned sources. See `directory_structure.md` and study manifests.
- Cluster workflows need Bash, SSH, rsync and Slurm. GPU drivers, KiCad ERC tools, Rust compiler tools and TeX are system dependencies, not supplied by the Python pins. Use the task-specific scripts for these optional validation/paper workflows.

## Verification

Print Python version, imported package versions and module paths in the selected environment. For EAGLE, confirm the older Transformers/PEFT overrides load. Run `python -m pip check`. On an allocated GPU verify Torch CUDA availability and GPU type. Run the study's small validation case before large training or evaluation. This documentation task launched no experiment and installed no packages.

Evidence: live metadata from the shared Turing main environment and node08 EAGLE overlay; saved `experiments/dflash_performance_20260912/setup/environment.json`, `experiments/dflash_nanocoder_direct_20260910/setup/environment.json`, `diagnostics/dflash_upstream_vllm_20260914/versions.json`; the EAGLE setup script; DFlash upstream wheel provenance; historical SGLang wheel manifest. Some raw evidence files are Git-ignored; the package inventories and historical wheel hashes are embedded here for readers of GitHub.
