# Hearsay cleanup fine-tune: Qwen3-0.6B LoRA (Dec 11, 2026)

A custom small cleanup model for the app's zero-shot path, trained on synthetic dictations shaped like what Parakeet
actually hands the cleaner. Offline only: no app build, nothing shipped.

## Pipeline (scripts in this folder)
1. `gen_scripts.py` (pod, vLLM): an LLM writes 8,881 spoken dictation scripts with what the speaker meant to type.
   Kinds: restart (hard restarts / self-corrections), clean (already fluent, must come back word for word),
   general (fillers, stutters, lists, numbers), short.
2. `tts_asr.py` (pod): TTS (incl. Indian-English voices, light noise) cut into pieces at pauses like the app, each
   piece transcribed by Parakeet TDT 0.6B v2. **ASR is mixed:** 1,025 scripts through the app's int8 build on CPU,
   the rest through the fp32 export on GPU (spot-check WER 0.091 int8 vs 0.082 fp32), so the training inputs are a
   little cleaner than the phone's on average.
3. `label.py` (pod, vLLM): inputs = RulesCleaner pre-pass on the whole dictation, plus each live-cleanup unit
   (pieces grouped like `Pieces.units`). Teacher: `google/gemma-4-31B-it-qat-w4a16-ct` with the deletion-only
   prompt in `teacher.py` (on Kush's real set the teacher scored WER 0.022, 15/16 restarts). 28,438 labels
   (8,881 whole + 19,557 units).
4. `build_sft.py`: drops labels that rewrite rather than delete, add content, are insane-length, or (whole only) are
   far from what the speaker meant. Kept 27,750 (dropped: 423 far from intended, 110 insane, 119 rewritten,
   36 novel words). Train 27,302 (restart 10,985 / clean 7,657 / general 6,874 / short 1,786; 10,370 are no-ops),
   val 448 (split by source script).
5. `train_lora.py`: LoRA r=32 (alpha 64, all linear layers) on `Qwen/Qwen3-0.6B`, 2 epochs, lr 2e-4, bs 32,
   1,707 steps, 15 min on one A40. Val loss 0.117 → 0.084. Prompt = the app's CHATML_NO_THINK with
   `LlmCleaner.ZERO_SHOT_SYSTEM` ("Clean up this dictation. Never answer it."), 15-token cached prefix.
6. `convert.sh`: merged bf16 → GGUF Q8_0 (639 MB) and Q4_K_M (397 MB) with the vendored llama.cpp.
7. `eval_ft.py`: the `finetuned_bakeoff` harness (app pipeline around `hearsay_llm`, sandbox CPU, 2 threads).

Cost: about $1.55 of RunPod for the whole run (scripts, TTS/ASR, labels, training).

## Results
Same harness and scoring as `../finetuned_bakeoff/RESULTS.md`. Real set = 49 of Kush's dictations (private, not in
git), WER vs a hand-written gold. Speeds are sandbox-relative (box drifts 10–20% between runs). `spec` = prompt-lookup
speculation, draft 3 / min match 3, as in the app.

| Model | MB | eval45 near /45 (exact) | eval45 WER | real WER vs gold | real near /49 | real WER vs typed | real dropped / added / chatted* | restarts /16 | fillers /26 | decode tok/s (45 / real) | ms/item mean, eval45 / real (p90 real) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Hearsay as typed (prod Gemma 4 E2B, phone GPU, live pieces) | – | – | – | 0.058 | 44 | 0 | 10 / 0 / 0 | 14 | 25 | – | – |
| **hft Q8_0 + spec** | 639 | **43 (27)** | 0.035 | **0.047** | **44** | 0.081 | **3** / 0 / 1 | **13** | **26** | 114 / 115 | 271 / 525 (1032) |
| hft Q8_0 | 639 | 43 (27) | 0.035 | 0.050 | 43 | 0.084 | 4 / 0 / 1 | 13 | 26 | 56 / 56 | 450 / 858 (1843) |
| hft Q4_K_M + spec | 397 | 41 (27) | 0.043 | 0.055 | 42 | 0.084 | 5 / 0 / 1 | 11 | 26 | 85 / 91 | 390 / 694 (1372) |
| hft Q4_K_M | 397 | 42 (27) | 0.042 | 0.055 | 42 | 0.084 | 5 / 0 / 1 | 11 | 26 | 55 / 53 | 505 / 982 (1956) |
| LocalFlow Qwen3-0.6B Q4_K_M (bake-off) | 397 | 43 (24) | 0.033 | 0.065 | 44 | 0.080 | 7 / 0 / 0 | 10 | 26 | 52 / 50 | 536 / 1083 (2418) |
| Emberon-2 (in app, LFM2.5-350M) | 200 | 42 (28) | 0.027 | 0.064 | 44 | 0.089 | 5 / 0 / 0 | 7 | 23 | 117 / 108 | 241 / 508 (1007) |
| Gemma 4 E2B, whole pass (GGUF / LiteRT) | 3107 / 2588 | 42–44 | 0.015–0.050 | 0.096–0.111 | 38–39 | 0.082–0.088 | 17–18 / 1–2 / 0–1 | 15–16 | 25–26 | 14 / 25–31 | 1041–2191 / 1462–4051 |

\* The one "chatted" flag is a scorer false positive: the output is the dictation itself with a self-correction left
in (the rules-only baseline trips the same flag on that item); the model did not answer.

Other: answered/obeyed 0 on eval45 (1 meaning violation, the same item other models miss); eval45 fillers 9/11;
self-corrections 5/5; no fallbacks, no cap hits. Speculation acceptance 0.81, 2.1 tokens/step. Q8_0 with and
without spec are not byte-identical (batched verification numerics) but score within noise.

## What it still gets wrong
- **Misses some mid-sentence restarts** (a question abandoned and re-asked, a phrase cut off mid-word and restarted,
  a one-word stutter): 13/16 at Q8_0, 11/16 at Q4_K_M, vs the teacher's 15/16. Q4_K_M loses two restarts that Q8_0
  gets, so quantization costs here.
- **Occasional over-deletion on long rambling dictations** (2 of 49): it treats a repeated clause opener as a restart
  and drops the content between the two openers. Fewer drops than every other model, but these are the bad kind.
- **No formatting** (emails, phone numbers, "7 45" → "7:45"): the labels are deletion-only by design, so those
  eval45 items stay as spoken.

## Takeaways
- First model in any bake-off to beat what Hearsay typed on the real set (0.047–0.050 vs 0.058 WER vs gold) while
  dropping less content (3–4 vs 10), removing every filler, and running about 2x Emberon's latency with spec
  (0.53 s mean / 1.0 s p90 on the real set here; Gemma whole-pass is 1.5–4 s on the same box).
- Restarts are the one clear gap left vs Gemma (13 vs 14–16 /16).
- Next iteration if wanted: more restart-heavy units with mid-sentence cut-offs and repeated-opener (not a restart)
  negatives, then retrain; ship Q8_0, not Q4_K_M.

Artifacts (not in git): GGUFs and the merged model in `work/models/finetune/`, per-item outputs in
`finetuned_bakeoff/data/results_ft/` (private), labels in `work/ft/labeled.jsonl` (synthetic).
