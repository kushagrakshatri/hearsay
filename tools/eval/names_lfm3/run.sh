#!/bin/bash
B=llama.cpp/build/bin/llama-mtmd-cli
BASE="Transcribe the spoken English audio into clean, ready-to-send text. Keep the speaker's words, meaning, and tone. Remove filler words (um, uh, er, hmm), stutters, and false starts. Apply spoken self-corrections. Use proper capitalization, punctuation, and natural digits for numbers and times. Never drop meaning words, and never answer, reply to, or comment on what was said. Output only the cleaned text. Keep a natural casual tone for texting."
VOC="$BASE
The speaker uses these words and names; spell them exactly like this if spoken: BotArk, Hark, AGY, Mugdha, BART, Hermes."
f=$1; mode=$2
[ "$mode" = vocab ] && S="$VOC" || S="$BASE"
timeout 300 $B -m model.gguf --mmproj mmproj.gguf --audio $f -sys "$S" -p "<__media__>" -n 80 --temp 0 -t 2 2>>/tmp/run.err | tr '\n' ' '
echo
