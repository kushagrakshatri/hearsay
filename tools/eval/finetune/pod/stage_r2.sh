#!/bin/bash
# Run 2 (targeted restart round) on the pod. usage: stage_r2.sh gen | data | train
#   gen:   invented-bank scripts (mid-sentence restarts, stutters, repeated-opener hard negatives) -> scripts_r2_raw.jsonl
#          (the sandbox then drops any that share a 5-gram with the eval sets: contam.py -> scripts_r2.jsonl, pushed back)
#   data:  TTS, Parakeet (fp32 export on CUDA, same pause cuts), teacher labels -> labeled_r2.jsonl
#   train: run 1 labels + run 2 labels -> SFT -> LoRA from base Qwen3-0.6B, same hparams as run 1 -> run2.tar
cd /w/ft
export VLLM_USE_FLASHINFER_SAMPLER=0  # the image's nvcc 12.4 cannot JIT flashinfer's sampler
# GPU Parakeet needs the CUDA 13 libs that came with torch (see setup_r2.sh)
[ -f /w/cudalibs.sh ] && . /w/cudalibs.sh
T=${TEACHER:-google/gemma-4-31B-it-qat-w4a16-ct}
case $1 in
gen)   python gen_scripts.py --model $T --n ${N:-2800} --seed 21 --id-prefix r2_ \
         --mix '{"midrestart": 0.35, "stutter": 0.2, "repeatneg": 0.45}' --out scripts_r2_raw.jsonl && echo GEN_DONE ;;
data)  python tts_asr.py tts --scripts scripts_r2.jsonl --audio /w/audio_r2 --kokoro-frac 0.25 --conc 64 && \
       python tts_asr.py asr-gpu --audio /w/audio_r2 --parakeet /w/parakeet_fp32 --out asr_r2.jsonl && echo ASR_DONE && \
       python label.py --asr asr_r2.jsonl --model $T --out labeled_r2.jsonl && echo LABEL_DONE ;;
train) python build_sft.py labeled.jsonl labeled_r2.jsonl --out sft_r2 --max 100000 --noop-unit-keep repeatneg=0.4 && \
       python train_lora.py --base Qwen/Qwen3-0.6B --data sft_r2 --out run2 --epochs 2 --lr 2e-4 --r 32 && \
       tar -C run2 -cf run2.tar merged train_log.json && echo TRAIN_DONE ;;
esac
