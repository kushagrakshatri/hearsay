#!/bin/bash
# Pod stage 3: SFT set, LoRA training, merged model packed for download.
cd /w/ft
python build_sft.py labeled.jsonl --out sft --max ${MAXN:-12000}
python train_lora.py --base ${BASE:-Qwen/Qwen3-0.6B} --data sft --out ${RUN:-run1} --epochs ${EPOCHS:-2} --lr ${LR:-2e-4} --r ${R:-32}
tar -C ${RUN:-run1} -cf ${RUN:-run1}.tar merged train_log.json
echo TRAIN_DONE
