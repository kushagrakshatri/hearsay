#!/bin/bash
# Pod setup: system deps, Python deps, the app's pinned Parakeet model. Logs to /w/setup.log.
set -x
mkdir -p /w && cd /w
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq ffmpeg espeak-ng > /dev/null
pip install -q -U pip
pip install -q vllm edge-tts sherpa-onnx soundfile peft "kokoro>=0.9.4" accelerate
R=https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/1ab9323565ddb038682214b292f588070a538ce2
mkdir -p parakeet && for f in encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx tokens.txt; do curl -sL -o parakeet/$f $R/$f; done
md5sum parakeet/*
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
echo SETUP_DONE
