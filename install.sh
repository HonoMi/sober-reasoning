#!/bin/bash

pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
# pip install --no-cache-dir vllm==0.7.2
pip install --no-cache-dir setuptools
pip install --no-cache-dir flash-attn --no-build-isolation
# pip install --no-cache-dir lighteval==0.8.1
pip install --no-cache-dir math-verify==0.5.2
pip install --no-cache-dir fsspec s3fs more-itertools
pip install --no-cache-dir vllm==0.10.1
pip install --no-cache-dir lighteval==0.12.2
