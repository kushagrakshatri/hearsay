#!/bin/bash
# Pod stage 1: teacher check on given items, script generation, TTS, ASR, labeling.
cd /w/ft
# the image's nvcc 12.4 cannot JIT flashinfer's sampler
export VLLM_USE_FLASHINFER_SAMPLER=0
T=${TEACHER:-Qwen/Qwen3-30B-A3B-Instruct-2507-FP8}
N=${NSCRIPTS:-9000}
if [ -f check_in.jsonl ] && [ ! -f check_out.jsonl ]; then python label.py --check check_in.jsonl --model $T --out check_out.jsonl; fi
[ -f scripts.jsonl ] || python gen_scripts.py --model $T --n $N --out scripts.jsonl
echo GEN_DONE
