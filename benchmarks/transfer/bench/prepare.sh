#!/usr/bin/env bash
set -eu
umask 077
cd "$(dirname "$0")/.."
[[ "${TR_INSTANCE:-}" =~ ^[0-9]+$ && "$TR_INSTANCE" == "${CONTAINER_ID:-}" ]]
test ! -e records
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test ! -e .env
export UV_NO_CACHE=1
export UV_LINK_MODE=copy
uv venv --python 3.12 .env
uv pip install --python .env/bin/python --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
uv pip install --python .env/bin/python 'torch==2.6.0' transformers==4.57.3 tokenizers==0.22.2 'huggingface-hub==0.36.2' 'accelerate==1.12.0' 'nnsight==0.5.15' 'numpy==2.4.6' safetensors
uv pip check --python .env/bin/python
uv pip freeze --python .env/bin/python > environment.txt
CUDA_VISIBLE_DEVICES='' .env/bin/python -B bench/check_sight.py
echo "Prepared. Start the pilot separately with .env/bin/python -B bench/serial.py pilot"
