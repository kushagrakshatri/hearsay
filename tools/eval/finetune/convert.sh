#!/bin/sh
# Sandbox: merged HF model dir -> GGUF bf16 -> Q8_0 and Q4_K_M with the vendored llama.cpp (the app's loader accepts these).
# usage: convert.sh MERGED_DIR OUT_PREFIX   (needs WORK=<project>/work with qwenvenv, mini_quant, llama-build)
set -e
W=${WORK:?}; L=${LLAMA_DIR:-$(cd "$(dirname "$0")/../../.." && pwd)/third_party/llama.cpp}
# transformers 5.x on the pod writes extra_special_tokens as a list; the sandbox's 4.x converter wants it as additional_special_tokens
python3 -c "import json,sys; p=sys.argv[1]+'/tokenizer_config.json'; d=json.load(open(p)); x=d.pop('extra_special_tokens',None)
if isinstance(x,list): d['additional_special_tokens']=x
json.dump(d,open(p,'w'),indent=1)" "$1"
PYTHONPATH=$L/gguf-py $W/qwenvenv/bin/python $L/convert_hf_to_gguf.py "$1" --outtype bf16 --outfile "$2-bf16.gguf"
$W/mini_quant "$2-bf16.gguf" "$2-Q8_0.gguf" q8_0
$W/mini_quant "$2-bf16.gguf" "$2-Q4_K_M.gguf" q4_k_m
ls -la "$2"-*.gguf
