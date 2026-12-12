#!/bin/bash
# Run 3 (contextual vocabulary + preservation) on the pod. usage: stage_r3.sh gen | data | train | retr
#   gen:   fictional dictionaries + vocab scripts (gen_vocab.py), preservation scripts (gen_scripts.py, BANK3 kinds) for training
#          and, with another seed, for the held-out preservation challenge set
#          (the sandbox then runs contam.py on all three and pushes back scripts_v.jsonl / scripts_p.jsonl / scripts_pc.jsonl)
#   data:  TTS, Parakeet (fp32 export on CUDA, same pause cuts), teacher labels -> labeled_v.jsonl, labeled_p.jsonl, labeled_pc.jsonl
#   train: vocab_data.py (entity patching, candidate blocks, held-out speakers) -> build_sft.py (run 1+2 replay + run 3) -> LoRA
#   retr:  tiny contrastive span<->entry retriever (retriever.py) on the corruption pairs
cd /w/ft
export VLLM_USE_FLASHINFER_SAMPLER=0
[ -f /w/cudalibs.sh ] && . /w/cudalibs.sh
T=${TEACHER:-google/gemma-4-31B-it-qat-w4a16-ct}
PMIX='{"negation": 0.17, "contrast": 0.2, "amount": 0.15, "repeat_intent": 0.14, "quoted": 0.12, "pausefix": 0.12, "perfect": 0.1}'
case $1 in
gen)   python gen_vocab.py --model $T --users ${USERS:-420} --per-user 3 --seed 31 --out-dicts dicts.jsonl --out scripts_v_raw.jsonl && \
       python gen_scripts.py --model $T --n ${NP:-2600} --seed 41 --id-prefix p_ --mix "$PMIX" --out scripts_p_raw.jsonl && \
       python gen_scripts.py --model $T --n ${NPC:-420} --seed 53 --id-prefix pc_ --mix "$PMIX" --out scripts_pc_raw.jsonl && echo GEN_DONE ;;
data)  cat scripts_v.jsonl scripts_p.jsonl scripts_pc.jsonl > scripts_r3.jsonl && \
       python tts_asr.py tts --scripts scripts_r3.jsonl --audio /w/audio_r3 --kokoro-frac 0.25 --conc 64 && \
       python tts_asr.py asr-gpu --audio /w/audio_r3 --parakeet /w/parakeet_fp32 --out asr_r3.jsonl && echo ASR_DONE && \
       python label.py --asr asr_r3.jsonl --model $T --out labeled_r3.jsonl && echo LABEL_DONE ;;
train) cat labeled_v.jsonl labeled_p.jsonl > labeled_r3.jsonl && python vocab_data.py --labeled labeled_r3.jsonl --dicts dicts.jsonl --out v3 --replay labeled.jsonl labeled_r2.jsonl && \
       python build_sft.py labeled.jsonl labeled_r2.jsonl v3/labeled_v3.jsonl --out sft_r3 --max 100000 \
         --noop-unit-keep repeatneg=0.4,negation=0.5,contrast=0.5,amount=0.5,repeat_intent=0.5,quoted=0.5,pausefix=0.5,perfect=0.5 --replay-max ${REPLAY:-30000} --weight ${WEIGHTS:-negation=2,contrast=2,amount=2,repeat_intent=2,quoted=2,pausefix=2,perfect=1} && \
       python train_lora.py --base Qwen/Qwen3-0.6B --data sft_r3 --out run3 --epochs 2 --lr 2e-4 --r 32 && \
       tar -C run3 -cf run3.tar merged train_log.json && echo TRAIN_DONE ;;
retr)  python retriever.py train --pairs v3/pairs_train.jsonl --dicts dicts.jsonl --out retr && echo RETR_DONE ;;
esac
