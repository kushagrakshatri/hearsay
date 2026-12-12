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

## Run 2: targeted restart round (Dec 11, 2026)
Goal: fix run 1's missed mid-sentence restarts and its over-deletion on long rambles, without new drops.

Data (added to run 1's labels; everything else unchanged):
- `gen_scripts.py` with a second invented pattern bank (`BANK2`, written fresh; `contam.py --bank` confirms no phrase shares
  a 4-gram with eval45 or the real set) and three new kinds: `midrestart` (a phrase cut off mid-sentence and restarted, a question
  abandoned and re-asked, a word cut off halfway), `stutter` (one-word repeats, half-words) and `repeatneg` (hard negatives: a
  repeated opener or sentence frame with different content each time, which must be kept; a third also hold one real restart).
  Teacher Gemma-4-31B wrote 2,796 scripts; `contam.py` dropped 118 that shared any 5-gram with either eval set, leaving 2,678
  (924 midrestart / 538 stutter / 1,216 repeatneg). Kush's dictations are eval only, never training.
- Same TTS → Parakeet (pause cuts) pipeline, all on the fp32 export on CUDA this time (`pod/setup_r2.sh`), then the same
  deletion-only teacher prompt: 12,886 labels (2,676 whole + units).
- `build_sft.py`: the targeted kinds get two extra checks: hard-negative labels must keep every content word the speaker meant to
  keep (the teacher itself over-deleted on 554, dropped), and their whole labels must be within WER 0.3 of `intended` (29 dropped).
  Most `repeatneg` units are one plain sentence with nothing to fix (the repeat spans units), so only 40% of their no-op units are
  kept (`--noop-unit-keep repeatneg=0.4`); otherwise the no-op share would have gone from 38% to 46%.
  Train 36,144 (run 1's 27k + midrestart 2,839 / stutter 2,225 / repeatneg 3,730), 42% no-ops; val 585.
- Training from base Qwen3-0.6B with run 1's exact hparams (LoRA r=32, 2 epochs, lr 2e-4, bs 32): 2,259 steps, 20 min on one A40,
  val loss 0.118 → 0.087 (val set differs from run 1's, so not comparable). Q8_0 only.

Cost: about $0.88 of RunPod (one A40, 88 min: scripts, TTS/ASR, labels, training). Pod terminated.

| Model | eval45 near /45 (exact) | eval45 WER | real WER vs gold | real near /49 | real WER vs typed | real dropped | restarts /16 | fillers /26 | ms/item mean, eval45 / real (p90 real) |
|---|---|---|---|---|---|---|---|---|---|
| run 1 Q8_0 + spec | 43 (27) | 0.035 | 0.047 | 44 | 0.081 | 3 | 13 | 26 | 271 / 525 (1032) |
| **run 2 Q8_0 + spec** | 43 (26) | 0.035 | **0.043** | **46** | 0.083 | **2** | **14** | 26 | 323 / 570 (1245) |
| run 1 Q8_0 | 43 (27) | 0.035 | 0.050 | 43 | 0.084 | 4 | 13 | 26 | 450 / 858 (1843) |
| run 2 Q8_0 | 43 (26) | 0.035 | 0.043 | 46 | 0.083 | 2 | 14 | 26 | – / 901 (1885) |

Same harness, `--spec 3,3`, same 2-thread sandbox CPU. Run 2 scores the same with and without spec. Output length is the same
(1,860 vs 1,866 generated tokens on the real set) and speculation acceptance is the same (0.82), so the latency gap is the box's
usual 10–20% drift, not the model.

Per item on the real set (spec): restarts +2 (a mid-sentence restart and a re-asked question now cleaned) and −1 (a short
restart now kept); one of run 1's two long-ramble over-deletions is fixed (that item no longer drops content), the other is
unchanged; small new slips on 4 items (an aside or an opener "And" deleted, one word swapped), each 0.02–0.05 WER. Eval45: no item
changed near-match or drop status; one exact match became near.

**Verdict: passes the gate, with low confidence.** Restarts went up (13 → 14), dropped content down (3 → 2) and WER down
(0.047 → 0.043), in both decode modes. But the real set has only 16 restart items and 49 dictations, so a 1-item restart gain and a
1-item drop gain are within noise; the evidence is "not worse, probably slightly better", not a clear win.

Artifacts (not in git): GGUFs and the merged models in `work/models/finetune/` (run 2: `hearsay-qwen3-0.6b-cleanup-run2-Q8_0.gguf`, `run2/merged`), per-item outputs in
`finetuned_bakeoff/data/results_ft/` (private), labels in `work/ft/labeled.jsonl` and `labeled_r2.jsonl` (synthetic).

## Run 3: contextual vocabulary + content preservation (Dec 11–12, 2026)
Goal: let the model use the speaker's own names and terms (personal Dictionary, on-screen names, contacts) instead of respelling
after the fact, and stop meaning-changing deletions, without regressing run 2 on the empty-vocabulary path.

### New input format (the only prompt change)
Same system prompt, same empty think block. When the app has candidates, the user turn starts with one line, then a blank line,
then the transcript:

    Relevant vocabulary: Kushagra; Mugdha; RunPod

    <transcript>

0–8 entries, separated by "; ", in any order. With no candidates the user turn is exactly run 1/2's (just the transcript), so the
cached 15-token system prefix and the empty-vocabulary path are unchanged.

### Data
- `gen_vocab.py`: Gemma-4-31B invents 409 fictional speakers, each with a personal dictionary (names, products, jargon a recognizer
  gets wrong), then dictation scripts that use those terms. Same TTS → Parakeet (fp32, pause cuts) → deletion-only teacher pipeline.
- `vocab_data.py`: name ground truth comes from what the TTS actually read, aligned into the teacher label (the teacher never
  guesses names); ambiguous alignments are dropped (1,570), as are labels whose term count disagrees with `intended` (233). Six
  categories: fix (term misheard, shown, must be corrected), keep, irrelevant / soundalike (candidates shown, nothing said, nothing
  may change), competing (a term and a sound-alike shown, only the said one), restart (self-corrections involving names), plus
  empty (no candidates, label not patched, model must not guess). 15% of speakers (61) are held out whole; every training script
  mentioning one of their terms is dropped, so the names test reports accuracy on entities never seen in training (`unseen`).
- Preservation: a third invented bank (`gen_scripts.py` BANK3: negation, contrast, amounts, repeated intent, quoted speech,
  pause fixes, already-perfect), 8,013 training rows, plus a separately seeded 392-item held-out challenge set. `contam.py` as before.
- `build_sft.py`: runs 1+2 replayed plus run 3. Train 51,279 (12,241 with a vocabulary block, 2,674 vocab-empty), val 427;
  1,078 labels dropped as over-deleted under the stricter preservation check.
- Retriever (`retriever.py`): a char-CNN (178k params, ~0.6 MB) trained contrastively on 11,106 heard↔said pairs; scores each
  dictionary entry by its best match to any 1–4 word window. On held-out speakers, recall of misheard terms: 0.99 @4 / 1.00 @8 with a
  24-entry dictionary, 0.97 / 0.99 with 100 entries (SoundAlike's matcher: 0.90). ~5 ms per dictation on one CPU thread.
- Training: base Qwen3-0.6B, run 1/2 hparams (LoRA r=32, 2 epochs, lr 2e-4, bs 32), 3,205 steps, 20 min on one A40, val loss
  0.125 → 0.082. Q8_0 only (`hearsay-qwen3-0.6b-cleanup-run3-Q8_0.gguf`, 639,446,880 bytes,
  sha256 `3734f2eebc105478cf0eb0b417b4fc5a5b659f785460b243e7bacc81d2eebab6`), converted in the sandbox with the vendored llama.cpp.

Cost: about $2.78 of RunPod (generation, TTS/ASR, labels, training, retriever). Pods terminated. Evals all in the sandbox.

Skipped: Glimpse-C1-2B as a teacher or comparison. Its weights are a 2-bit MLX build of a custom architecture that does not load
here, and its license forbids training on its outputs.

### Names test (442 held-out-speaker items, 322 with names, 258 name mentions unseen in training)
Sandbox CPU, 2 threads, greedy, spec 3,3. "False subs" = items where a shown term replaced a word the speaker did not mean as it.

| Model + candidates | entity acc | unseen acc | items all names right | false subs | dropped | WER |
|---|---|---|---|---|---|---|
| run 2, no vocab | 0.31 | 0.10 | 95 | 8 | 12 | 0.066 |
| run 2 + SoundAlike (app today) | 0.82 | 0.80 | 236 | 59 | 30 | 0.039 |
| run 3, no vocab | 0.31 | 0.10 | 97 | 3 | 10 | 0.063 |
| run 3 + oracle list | 0.94 | 0.90 | 290 | 42 | 19 | 0.020 |
| **run 3 + retriever top 4** | **0.94** | 0.89 | 290 | 40 | 19 | **0.019** |
| run 3 + retriever top 8 | 0.93 | 0.90 | 290 | 39 | 18 | 0.020 |

- Retrieved lists score the same as the oracle list, so the retriever is not the bottleneck.
- Most remaining false substitutions are in the `soundalike` category (18–20 of 60 items: a sound-alike candidate shown, nothing
  said; SoundAlike had 21) and `competing` (11–13 of 60, same as SoundAlike). Fix / keep / restart are nearly clean (≤ 7 false subs
  combined vs SoundAlike's 25), and the empty-vocabulary path is unchanged or slightly better than run 2.
- Latency on this set was 0.37–0.69 s mean depending on box drift.

### Preservation challenge set (392 held-out items, no vocabulary)

| Model | meaning errors | negation lost | number lost | content dropped | WER vs intended | WER vs teacher target |
|---|---|---|---|---|---|---|
| run 2 | 16 | 8 | 6 | 5 | 0.091 | 0.033 |
| **run 3** | **9** | **5** | **4** | **1** | 0.090 | 0.040 |

Biggest gains on repeated intent (6 → 2) and negation (4 → 2); contrast is slightly worse (2 → 3 errors, all lost negations).

### Regression gate (same harness as runs 1–2, Q8_0, spec 3,3)

| Model | eval45 near /45 (exact) | eval45 WER | real WER vs gold | real near /49 | real dropped | restarts /16 | fillers /26 | spec accept eval45 / real | ms mean real (p90) |
|---|---|---|---|---|---|---|---|---|---|
| run 2 | 43 (26) | 0.035 | 0.043 | 46 | 2 | 14 | 26 | 0.82 / 0.85 | 578 (1134) |
| run 3 | 42 (26) | 0.036 | 0.042 | 44 | 2 | 14 | 26 | 0.84 / 0.87 | 579 (1185) |

Latency is from back-to-back reruns of both models on the same box (run 3's first pass read 637 ms during drift); outputs are
deterministic and identical across reruns. Eval45 9/11 fillers and 5/5 corrections for both.

Per item on the real set: 3 items left the near band (a long ramble where a repeated opener was read as a restart and one
clause of meaning was deleted, a stray trailing word on a 7-word dictation, and one short restart now kept) and 1 entered it
(run 2's other long-ramble over-deletion, now fixed). Dropped stays at 2, but one of the two is a new item. Eval45: one item crossed
the near threshold (0.15 → 0.20 WER); no drop changes.

**Verdict.** Run 3 is a clear win on what it targeted: names go from SoundAlike's 0.82 to 0.94 with a third fewer false
substitutions (59 → 40) and fewer drops (30 → 19), WER halved, and unseen-name accuracy at 0.89, so it generalizes rather than
memorizes. Meaning errors on the preservation set nearly halve (16 → 9). On the real 49 it does **not** beat run 2: WER is
equal, near-match is 2 items lower, restarts / fillers / drop count are equal and latency is the same. That is within noise on
49 dictations, but the swap includes a new meaning-losing deletion on a long ramble, the exact failure the repeated-opener
negatives were meant to stop. Sound-alike false substitutions (~1 in 3 items where only a sound-alike is shown) are the main gap
left in vocabulary use.

Next if wanted: more soundalike / competing negatives and long-ramble repeated-opener negatives; gate retrieved candidates
with a score threshold so soundalike-only lists are shown less often.

Artifacts (not in git): `work/models/finetune/hearsay-qwen3-0.6b-cleanup-run3-Q8_0.gguf`, `run3/merged`, retriever in
`work/ft/retr2/`, per-item outputs in `work/ft/res_r3/` and `finetuned_bakeoff/data/results_ft/hft_run3_q8.json` (private).

## Run 4: long-ramble asides + sound-alike negatives, gated retrieval (Dec 12, 2026)
Goal: fix run 3's one new meaning-losing deletion (a full aside inside a long ramble read as a restart because the frame was
repeated after it) and cut sound-alike false substitutions, without regressing run 2 on the real 49.

### Retriever threshold sweep (run 3 model, names test, no training)
The retriever's top-4 list is kept only for entries whose score clears a threshold. Same 442 items as run 3's names test.

| Gate on the retrieved list | entity acc | unseen acc | items all names right | false subs | in soundalike /60 | in competing /60 | dropped | WER | soundalike items shown a list |
|---|---|---|---|---|---|---|---|---|---|
| none (run 3 as shipped: top 4, no gate) | 0.935 | 0.888 | 290 | 40 | 20 | 12 | 19 | 0.019 | 60 |
| top 4, score >= 0.45 | 0.933 | 0.891 | 289 | 36 | 18 | 11 | 18 | 0.020 | 58 |
| top 4, score >= 0.50 | 0.923 | 0.872 | 284 | 37 | 19 | 11 | 20 | 0.021 | 53 |
| top 4, score >= 0.55 | 0.911 | 0.864 | 278 | 36 | 19 | 11 | 21 | 0.022 | 48 |
| top 4, score >= 0.60 | 0.897 | 0.853 | 272 | 33 | 15 | 11 | 19 | 0.023 | 39 |
| top 4, score >= 0.60, within 0.30 of best | 0.897 | 0.853 | 272 | 33 | 15 | 11 | 19 | 0.023 | 39 |
| top 3, score >= 0.60 | 0.890 | 0.853 | 270 | 32 | 15 | 11 | 19 | 0.024 | 39 |
| top 4, score >= 0.65 | 0.876 | 0.829 | 265 | 29 | 13 | 9 | 17 | 0.024 | 28 |
| top 4, score >= 0.70 | 0.848 | 0.806 | 253 | 29 | 13 | 9 | 17 | 0.027 | 22 |

Higher thresholds trade accuracy for fewer false substitutions roughly one for one; ≥ 0.45 is the only setting that loses
nothing, so run 4 is evaluated with top 4, score ≥ 0.45.

### Data (delta on top of run 3's SFT set)
- `gen_scripts.py` BANK4 (fresh invented phrasings, none from real dictations or eval45): `ramble_aside` (a frame started, a
  complete 6–20 word aside with real content, the frame resumed; the aside must be kept) and `ramble_pair` (minimal pairs: the
  same long ramble once with a kept aside, once with a true restart where only the abandoned words go). 50–155 words.
- `gen_vocab.py` on run 3's dictionaries, training speakers only: `soundalike` (a sound-alike shown, nothing said),
  `compete_none` (a term and its confusable shown, neither said), `compete` (only the said one of a pair).
- `delta_r4.py`: patches names into the teacher labels as `vocab_data.py` does and builds the candidate block the app would
  show (retriever top 4 over the speaker's whole dictionary, gated, plus the entry the row is a hard negative for). Held-out
  names-test speakers and their terms are excluded; `contam.py` also checks against the names test and preservation set.
- 16,113 labels → 15,195 kept (286 strict over-deleted, 267 far from intended, 264 strict far, 91 rewritten, 10 other dropped).
  Delta: ramble_aside 5,233, ramble_pair 3,489, vocab_soundalike 3,609, vocab_compete_none 2,015, vocab_competing 1,767.
- `build_sft.py --base-sft sft_r3`: train 66,955 (19,576 with a vocabulary block), val 489.
- Training: base Qwen3-0.6B, run 3's recipe (LoRA r=32, 2 epochs, lr 2e-4, bs 32), 4,185 steps, 38 min on one A40, val loss
  0.112 → 0.078. Q8_0 `hearsay-qwen3-0.6b-cleanup-run4-Q8_0.gguf`, 639,446,880 bytes,
  sha256 `183935b3b126dff8f6aa7f292de63351c3cd3cc998728eb4f54ce1c9fe195fac`.

### Names test (442 items; retriever top 4, score ≥ 0.45)

| Model + candidates | entity acc | unseen acc | items all names right | false subs | soundalike false subs /60 | competing false subs /60 | dropped | WER |
|---|---|---|---|---|---|---|---|---|
| run 3, no vocab | 0.31 | 0.10 | 97 | 3 | – | – | 10 | 0.063 |
| run 4, no vocab | 0.31 | 0.09 | 96 | 2 | 0 | 0 | 8 | 0.061 |
| run 3 + top 4, no gate | 0.935 | 0.888 | 290 | 40 | 20 | 12 | 19 | 0.019 |
| run 3 + top 4, ≥ 0.45 | 0.933 | 0.891 | 289 | 36 | 18 | 11 | 18 | 0.020 |
| **run 4 + top 4, ≥ 0.45** | 0.927 | **0.899** | 287 | **21** | **5** | **9** | **11** | 0.019 |

False substitutions drop 42% (36 → 21), almost all from sound-alike items (18 → 5); drops fall from 18 to 11. Accuracy is flat
(−0.006 entity, +0.008 unseen). The empty-vocabulary path is unchanged.

### Preservation challenge set (392 items, no vocabulary)

| Model | meaning errors | negation lost | number lost | content dropped | WER vs intended | WER vs teacher target |
|---|---|---|---|---|---|---|
| run 2 | 16 | 8 | 6 | 5 | 0.091 | 0.033 |
| run 3 | 9 | 5 | 4 | 1 | 0.090 | 0.040 |
| run 4 | 10 | 5 | 4 | 2 | 0.084 | 0.032 |

Same as run 3 within one item; contrast improves (3 → 1 errors), quoted speech slips (0 → 2).

### Regression gate (Q8_0, spec 3,3)

| Model | eval45 near /45 (exact) | eval45 WER | real WER vs gold | real near /49 | real dropped | restarts /16 | fillers /26 | spec accept eval45 / real | ms mean real (p90) |
|---|---|---|---|---|---|---|---|---|---|
| run 2 | 43 (26) | 0.035 | 0.043 | 46 | 2 | 14 | 26 | 0.82 / 0.85 | 578 (1134) |
| run 3 | 42 (26) | 0.036 | 0.042 | 44 | 2 | 14 | 26 | 0.84 / 0.87 | 579 (1185) |
| run 4 | 41 (27) | 0.036 | **0.040** | 46 | 2 | 14 | 26 | 0.83 / 0.85 | 521 (1133)* |

\*Single pass on a faster box state (decode 116 tok/s vs 89 on run 3's first pass); same architecture and similar token
counts, so treat latency as unchanged rather than faster.

Per item on the real set vs run 3: run 3's long-ramble clause drop is **fixed** (10 missing content words → 0), and two other
items return to the near band. One new drop: a short spoken hedge clause between a subject and its verb is now deleted. No fact is lost, but it is the same aside pattern run 4 trained against. Vs run 2: near is equal (46), with
2 items in (including run 2's long-ramble over-deletion) and 2 out (the hedge drop and one restart left in). Eval45: two items cross the near line on formatting only ("7 45 PM" no longer becomes 7:45; a list keeps
no trailing period); no drop changes.

**Ship gate**

| Item | Target | Run 4 | |
|---|---|---|---|
| Real near | ≥ 47/49 | 46 | fail |
| No meaning-losing clause drop | none | run 3's fixed; one new hedge-aside drop, no content lost | pass (flagged) |
| No eval45 regression vs run 2 | 43 near, WER 0.035 | 41 near, WER 0.036 | fail (formatting only) |
| Names false subs | < 40 | 21 | pass |

**Verdict.** Run 4 does what it targeted: the ramble clause drop is gone, sound-alike false substitutions fall from 18 to 5 of
60, and real WER is the best of any run (0.040). It still misses the ship gate: real near is 46/49 (run 2's level, one short of
47) and eval45 near is two items below run 2, both on number/list formatting. Not shipped; run 3's verdict stands on the real
set. Candidate fixes: a few number-formatting (time, gate/flight codes) rows to restore eval45, and short parenthetical-hedge
asides in the ramble negatives.

Artifacts (not in git): `work/models/finetune/hearsay-qwen3-0.6b-cleanup-run4-Q8_0.gguf`, `run4/merged`, per-item outputs in
`work/ft/res_r4/` and `finetuned_bakeoff/data/results_ft/hft_run4_q8.json` (private).
