#!/usr/bin/env bash
# Run only on the specific new, idle GPU host. Never rent or start an experiment here.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${CONTAINER_ID:?missing Vast container identity}"
: "${TR_INSTANCE:?set this to the approved new lease ID}"
[[ "$TR_INSTANCE" =~ ^[0-9]+$ && "$TR_INSTANCE" == "$CONTAINER_ID" ]]
[[ ! -e records && ! -e .env ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
[[ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" == "NVIDIA GeForce RTX 3090" ]]
export UV_NO_CACHE=1 UV_LINK_MODE=copy PIP_NO_CACHE_DIR=1
if command -v uv >/dev/null; then
  uv venv --python 3.12 .env
  install_packages() { uv pip install --python .env/bin/python "$@"; }
else
  python3.12 -m venv .env
  install_packages() { .env/bin/python -m pip install "$@"; }
fi
install_packages --index-url https://download.pytorch.org/whl/cu124 'torch==2.6.0'
install_packages 'torch==2.6.0' 'transformers==4.57.3' 'numpy==2.4.6' 'tokenizers==0.22.2' 'accelerate==1.12.0' 'huggingface-hub==0.36.2' 'safetensors==0.8.0'
.env/bin/python -B controller.py preflight
CUDA_VISIBLE_DEVICES='' .env/bin/python -B test_protocol.py
.env/bin/python -B -c 'import importlib.metadata as m; print("\n".join(sorted(str(i.name)+"=="+i.version for i in m.distributions())))' > versions.txt
echo 'Ready for the single serialized controller.'
