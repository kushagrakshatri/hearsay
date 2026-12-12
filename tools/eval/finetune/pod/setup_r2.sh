#!/bin/bash
# Run 2 extras after setup.sh: Parakeet fp32 export for GPU ASR, the sherpa-onnx CUDA 13 wheel (the pod's torch/vLLM ship
# CUDA 13 + cuDNN 9 pip libs; the cuda12 wheel fails against the image's CUDA 12.4 runtime), and the lib path for it.
set -x
cd /w
R=https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2/resolve/4d6040312214e0d95a267604214e60aac73c4f08
mkdir -p parakeet_fp32 && for f in encoder.onnx encoder.weights decoder.onnx joiner.onnx tokens.txt; do curl -sL -o parakeet_fp32/$f $R/$f; done
pip install -q "sherpa-onnx==2.0.4+cuda13.cudnn9.onnxruntime1.28.2" -f https://k2-fsa.github.io/sherpa/onnx/cuda.html
N=$(python -c "import nvidia,os;print(os.path.dirname(nvidia.__path__[0]))")/nvidia
echo "export LD_LIBRARY_PATH=$N/cu13/lib:$N/cudnn/lib:\$LD_LIBRARY_PATH" > /w/cudalibs.sh
echo SETUP_R2_DONE
