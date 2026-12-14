# Step 1 (test-102): real ground truth + core split. Notes and expected latency vs test-101

Approved by Kush Dec 14, 2026 (Gemini 4 Neon's plan, step 1). Branch `step1/ground-truth-latency` off
`litert/names-run4` 491d8eb (= test-101). Audit behind it: the Dec 14 real-use audit (private working files, not in git).

## Scope change (Dec 14, 13:26 PT)

Kush dropped the chunk-pipeline patches: unit cap at ~1 sentence / 25 words, cancelling stale clean-ahead at release,
and "never re-clean from scratch" (prior-output drafts). Chunk-and-stitch is being replaced by cache-aware streaming
ASR (STREAMING.md), so they would be throwaway work. None of them is in this build; `Pieces`, `LlmCleaner`'s live
path and `ngram_spec.h` are exactly as in test-101.

## What test-102 changes

1. **Keep recordings (opt-in, off by default).** Settings → More → Recordings. When on, each finished dictation keeps
   its whole recording (mic press to release, 16 kHz 16-bit WAV) plus what speech heard, what Hearsay typed, models,
   engines and timing, in app-private storage (`files/recordings`), the newest 100 (oldest unlabeled dropped first).
   "Review and label clips" plays each one and has a "What I actually said" box prefilled with the typed text; Save
   stores it as the label (gold). "Export labeled clips" zips `clips/<id>.wav` + `manifest.jsonl` (+ README) and opens
   the share sheet. Never uploaded, never in Sentry (only a `recordings_on` tag says the switch is on).
2. **Core split + pinning.** `llm/CpuCores` reads `cpuinfo_max_freq`, takes every core faster than the slowest cluster,
   gives the fastest half to speech and the rest to cleanup. On Tensor G4: speech = cpu7 (X4) + cpu6 (A720), cleanup =
   cpu5 + cpu4 (A720), one thread per core, pinned with `sched_setaffinity` around each native call (llama.cpp's
   per-graph worker threads and ONNX Runtime's intra-op pool, created at session init, inherit the mask). If the
   kernel refuses (e.g. a cpuset of little cores) the call runs unpinned and telemetry says so. Settings → Testing →
   "Split cores between speech and cleanup" (default on) turns it off: back to 4 threads each, unpinned (test-101).
   Sherpa fallback and LiteRT (Gemma) keep the old thread count.
3. **Per-stage telemetry** (ms and counts only): context `stages` = up_to_audio_flushed / speech_done / cleanup_done /
   inserted ms after button-up; `cleanup` and `cleanup_last_piece` now carry llama.cpp's `prompt_tokens`,
   `prompt_read_ms` (prefill of the new turn) and `decode_ms` (writing); context `cores` = plan, split_on, speech
   threads/cores/pinned, cleanup_pinned, encoder_ep, encoder_ms_per_audio_s; context `audio_edges` = first/last
   300 ms dBFS vs the speech level and clipped_start / clipped_end (press or release cut into speech).
   Stale-cancel counts were dropped with the cancel patch.
4. **Encoder provider benchmark** (Settings → Testing, testing builds only): CPU / XNNPACK / NNAPI / NNAPI fp16. See
   PARAKEET_GPU.md.

## Latency check vs test-101 (standing rule)

No phone here and no Android SDK; CI compiles and runs the JVM tests. What changes on the release → text path:

| part | test-101 | test-102 | expected effect |
|---|---|---|---|
| cleanup logic (units, reuse, whole-text fallback) | — | unchanged | none; `LlmCleanerLiveTest` passes as before (reuse == units) |
| llama.cpp threads | 4, anywhere (could land on A520s) | 2, pinned to 2 A720s, never shared with speech | decode is memory-bound (0.6B Q8_0): about the same or faster, no little-core stragglers at each sync. Prefill of a 30–80-token turn is compute-bound: up to ~1.5–2x slower than 4 ideal big cores, but test-101 never had 4 uncontended big cores (ASR spun 4 threads at the same time). Net: neutral to faster while talking; the whole-text pass on long dictations is the case to watch |
| Parakeet threads | 4, anywhere | 2, pinned to X4 + A720 | the 200 ms/s on-phone encoder vs 64 ms/s desktop suggests stragglers on little cores; expected neutral to faster. Watch `cores.encoder_ms_per_audio_s` (test-101 p50 ~200) |
| recordings | none | off by default; when on, a background thread writes the WAV + JSON after the text is in | none on time to text (~2 MB write per minute of audio, off the critical path) |
| telemetry | — | edge loudness (one pass + sort of ~50 frames/s) after insert; stage marks | < 5 ms, after the text is in |

Risk and fallback: if pinning makes either engine slower on Kush's phone (e.g. the kernel moves the app to a cpuset
where only some of the chosen cores are allowed), turn off Settings → Testing → Split cores (instant A/B; applies at the
next dictation, engines reload once). Compare in Sentry by `cores.split_on`, `stages.up_to_inserted_ms`,
`cleanup.decode_ms`, `cleanup.prompt_read_ms` and `speech.encoder_ms`.

What to read after a day of use: `up_to_speech_done_ms` p50 (test-101 ASR at release ~600–800 ms),
`cleanup_wait_ms` (contention), `cores.speech_pinned` / `cleanup_pinned` true, and `audio_edges.clipped_end` rate
(if high, the release cuts speech: worth a short release tail).

## Tests added

- `app/src/test/.../recordings/RecordingStoreTest.kt`: WAV + JSON round trip, label save/clear, ring (oldest
  unlabeled first, never the new clip), export zip + manifest, delete, JSON escaping.
- `app/src/test/.../audio/EdgeEnergyTest.kt`: clipped start/end vs silence-padded speech.
- `app/src/test/.../llm/CpuCoresTest.kt`: Tensor G4 split (7,6 | 5,4), a 6-big-core chip, no split on equal cores,
  sysfs parsing.
- `DictationReportTest.stagesEdgesAndCoresGoInTheirOwnContexts`: the new Sentry contexts; no audio in the event.

These four were run locally on the JVM (kotlinc 2.x + JUnit 4.13, outside Gradle) before pushing; CI runs the full suite.
