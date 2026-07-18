#!/bin/bash

set -euo pipefail

pyenv_name=sober-reasoning
python_bin="$(pyenv prefix "$pyenv_name")/bin/python"

"$python_bin" -m pip install -U pip setuptools wheel

# Match the CUDA 12.8 module loaded by the evaluation launcher.
"$python_bin" -m pip install -U \
    --index-url https://download.pytorch.org/whl/cu128 \
    "torch==2.10.0" \
    "torchvision==0.25.0" \
    "torchaudio==2.10.0"

"$python_bin" -m pip install -U "vllm==0.19.1"
"$python_bin" -m pip install -U "transformers==5.5.4" sentencepiece

# vLLM ships the CUDA attention kernels used by this evaluator. A standalone
# flash-attn build would be tied to the PyTorch ABI and is intentionally omitted.
"$python_bin" -m pip install -U "math-verify==0.5.2"
"$python_bin" -m pip install -U fsspec s3fs more-itertools

# PyPI lighteval 0.12/0.13 rejects vLLM >=0.10.2 at runtime. Pin the upstream
# revision that supports the current vLLM tokenizer and model APIs.
"$python_bin" -m pip install -U \
    "lighteval @ git+https://github.com/huggingface/lighteval.git@64f4f5ae173626509fad6e477ca4ee56ebb26129"
