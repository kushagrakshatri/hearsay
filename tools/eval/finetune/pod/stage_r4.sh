#!/bin/bash
# Run 4 (targeted delta) on the pod. usage: stage_r4.sh gen | data | train
#   gen:   long-ramble hard negatives (gen_scripts.py BANK4: ramble_aside, ramble_pair) and vocab negatives for TRAINING speakers
#          only (gen_vocab.py on run 3's dictionaries: soundalike, compete_none, compete)
#          (the sandbox then runs contam.py on both, also against the names test and preservation challenge set, and pushes back
#          scripts_r4.jsonl)
#   data:  TTS, Parakeet (fp32 export on CUDA, same pause cuts), teacher labels -> labeled_r4.jsonl
#          (the sandbox then builds the delta with delta_r4.py: names patched, retriever candidate lists at the run 4 threshold,
#          and build_sft.py --base-sft sft_r3 -> sft_r4, pushed back)
#   train: LoRA from base Qwen3-0.6B, run 3's recipe, on run 3's SFT set plus the delta -> run4.tar
cd /w/ft
export VLLM_USE_FLASHINFER_SAMPLER=0
[ -f /w/cudalibs.sh ] && . /w/cudalibs.sh
T=${TEACHER:-google/gemma-4-31B-it-qat-w4a16-ct}
case $1 in
gen)   python gen_scripts.py --model $T --n ${NR:-1800} --seed 61 --id-prefix r4r_ --mix '{"ramble_aside": 0.5, "ramble_pair": 0.5}' \
         --out scripts_r4r_raw.jsonl && \
       python gen_vocab.py --model $T --dicts-in dicts.jsonl --exclude-users test_users.txt --per-user ${PU:-2} --seed 67 --id-prefix r4v_ \
         --vkind-mix '{"soundalike": 0.5, "compete_none": 0.25, "compete": 0.25}' --out scripts_r4v_raw.jsonl && echo GEN_DONE ;;
data)  python tts_asr.py tts --scripts scripts_r4.jsonl --audio /w/audio_r4 --kokoro-frac 0.25 --conc 64 && \
       python tts_asr.py asr-gpu --audio /w/audio_r4 --parakeet /w/parakeet_fp32 --out asr_r4.jsonl && echo ASR_DONE && \
       python label.py --asr asr_r4.jsonl --model $T --out labeled_r4.jsonl && echo LABEL_DONE ;;
train) python train_lora.py --base Qwen/Qwen3-0.6B --data sft_r4 --out run4 --epochs 2 --lr 2e-4 --r 32 && \
       tar -C run4 -cf run4.tar merged train_log.json && echo TRAIN_DONE ;;
esac
