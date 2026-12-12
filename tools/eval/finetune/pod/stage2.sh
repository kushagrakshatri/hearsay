#!/bin/bash
# Pod stage 2: TTS, Parakeet ASR, teacher labels.
cd /w/ft
# the image's nvcc 12.4 cannot JIT flashinfer's sampler
export VLLM_USE_FLASHINFER_SAMPLER=0
python tts_asr.py tts --scripts scripts.jsonl --audio /w/audio --kokoro-frac ${KOKORO:-0.25} --conc ${CONC:-64}
python tts_asr.py asr --scripts scripts.jsonl --audio /w/audio --parakeet /w/parakeet --out asr.jsonl --workers ${WORKERS:-8}
echo ASR_DONE
python label.py --asr asr.jsonl --model ${TEACHER:-Qwen/Qwen3-30B-A3B-Instruct-2507-FP8} --out labeled.jsonl
echo LABEL_DONE
