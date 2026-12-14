# Cache-aware streaming ASR for Hearsay on Android (scoping, Dec 14, 2026; no code)

**Why.** Today speech is chunk-and-stitch: the recorder cuts pieces at pauses, volume dips or a forced 8 s, each
piece is transcribed alone by Parakeet TDT 0.6B v2 (full-attention, offline), and the pieces are glued back
(`Pieces`/`Joins`). That costs ~0.6 s p50 of speech at release (the piece in flight plus the tail) and creates the
seam errors in the Dec 14 audit. A cache-aware streaming encoder processes each new hop of audio exactly once,
reusing cached attention and convolution state, so at release only the last partial hop is left and there are no
seams to mend. Kush decided (Dec 14) that this replaces the chunk pipeline, so test-102 adds no more chunk patches.

## What exists for English (checked Dec 14, 2026)

| model | arch | size | chunk (= latency) options | WER (Open ASR avg, no PnC) | ONNX for sherpa-onnx |
|---|---|---|---|---|---|
| **nvidia/nemotron-speech-streaming-en-0.6b** (Mar 2026 ckpt) | cache-aware FastConformer, 24 layers, **RNN-T** (not TDT), PnC | 600M | 80 / 160 / 560 / 1120 ms (`att_context_size` [70,0] / [70,1] / [70,6] / [70,13], 80 ms frames, 70 frames = 5.6 s left context) | 8.43 / 7.67 / **7.07** / 6.93 | yes: `sherpa-onnx-nemotron-speech-streaming-en-0.6b-{80,160,560,1120}ms-int8-2026-04-25` (one export per chunk size; encoder.int8 623 MB, decoder 6.9 MB, joiner 1.7 MB) |
| nvidia/nemotron-3.5-asr-streaming-0.6b (Jun 2026) | same, 40 locales, language prompt | 600M | same 4 | not checked for English vs the en model | yes, `...-2026-06-11` |
| nvidia/stt_en_fastconformer_hybrid_large_streaming_{80,480,1040}ms | cache-aware FastConformer, hybrid RNN-T/CTC, no PnC | ~114M | 80 / 480 / 1040 ms | older, clearly worse than the above | yes: `sherpa-onnx-nemo-streaming-fast-conformer-{transducer,ctc}-en-*` (int8 ~96 MB for CTC) |
| nvidia/parakeet_realtime_eou_120m-v1 | cache-aware RNN-T + end-of-utterance token | 120M | low-latency | not checked | not checked |
| nvidia/parakeet-unified-en-0.6b | RNN-T, offline + streaming (min 160 ms) in one model | 600M | ≥160 ms | not checked | sherpa export is **non-streaming only** |

Baseline for comparison: Parakeet TDT 0.6B v2 (today's model) is ~6.1–6.9 % mean WER (audit §4). The arXiv study
of Nemotron-0.6B configs (2604.14493) shows the left context matters as much as the chunk: (7, 10, 7) = 0.56 s delay
with 5.6 s history gets 7.28, but with only 1.12 s history 8.51.

Sources: https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b (card, WER tables, att_context sizes);
https://k2-fsa.github.io/sherpa/onnx/nemo/nemotron-streaming.html (ONNX packages, file sizes, desktop RTF 0.16 on
1 thread for 560 ms int8); https://docs.nvidia.com/nemo/speech/latest/asr/asr_checkpoints.html (streaming model list);
https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/nemo/nemotron-speech-streaming-en-0.6b/export_onnx.py
(export: one graph per chunk size, `pre_encode_cache_size`, cache tensors as inputs/outputs);
https://arxiv.org/html/2604.14493v2 (Table 4, delay/history vs WER).

## Pick: nemotron-speech-streaming-en-0.6b, 560 ms int8 (160 ms as the low-latency variant)

- **560 ms**: WER 7.07, ~0.1–0.15 points from 1120 ms and ~0.2–1 point behind Parakeet TDT v2 on the leaderboard.
  Same size class as today's model (623 MB encoder vs Parakeet's 652 MB), PnC built in, sherpa-onnx export exists.
- **160 ms**: 7.67. Only worth it if L4 (type first, refine) wants words on screen while talking; at release the hop
  size barely matters (see below), so start with 560 ms.
- It is **RNN-T, not TDT**: one token or blank per joiner step, no duration head. Our decode loop changes (simpler).

## Latency per hop (estimate; to be measured with recordings from test-102)

- Today's phone encoder: ~200 ms per second of audio with full attention over the whole piece, plus ~160–200 ms fixed
  (audit §3.1). A 560 ms hop with cached 5.6 s left context does 7 new frames attending over ≤77; compute per hop
  should be roughly 0.15–0.35 × the hop, i.e. **~80–200 ms per 560 ms hop on 2 pinned big cores** (rough; the
  fixed per-call overhead is the unknown). That keeps up with speech with room for the LLM.
- At release: flush the last partial hop (pad to a chunk) and run it: **~100–250 ms** speech-at-release, against
  ~600 ms p50 today, with no piece-in-flight wait (live_wait) at all.
- The 560 ms right context is algorithmic look-ahead: text for a word appears ≤ ~0.6 s after it is spoken while
  talking; irrelevant at release because the tail is flushed.

## How it fits our own ONNX runner (`app/src/main/cpp/parakeet_core.cc`)

Our runner already owns fbank, the encoder session, the transducer loop and tokens, on the ORT inside the sherpa AAR.
A streaming mode needs:
1. **Streaming fbank**: keep the knf `OnlineFbank` alive across hops (we already use knf online features), take only
   new frames; per-feature normalisation is not used by the streaming models (they use fixed/none; check the
   export's metadata, sherpa's online NeMo path is the reference). Feature dim may differ (check metadata: 128 vs 80).
2. **Encoder state**: the export takes `cache_last_channel`, `cache_last_time`, `cache_last_channel_len` as inputs and
   returns updated ones; we hold them in the handle per dictation, plus the `pre_encode_cache` of mel frames
   (sherpa-onnx `online-nemo-transducer` model shows the exact tensor names and shapes).
3. **RNN-T greedy across hops**: keep decoder LSTM state and last token between hops (we already carry them inside a
   piece; they just outlive the call).
4. **API**: `begin()`, `accept(samples)` → new tokens, `finish()` → flush; Kotlin `LiveSpeech` becomes a thin feeder
   called from the recorder's 100 ms reads instead of PauseCutter pieces. The cleanup side then sees one growing
   transcript (sentence boundaries from PnC) instead of stitched pieces, which is what A2's open tail wants.
5. **Layer-11 / prosody features**: the head trained on Parakeet's layer 11 won't transfer; drop or retrain.
6. **Pinning** (test-102 CpuCores) carries over unchanged: the streaming encoder runs on the speech cores.

Risks: (a) WER gap vs TDT v2 on Kush's voice and names; measure on the exported real clips before switching
(A/B offline: Parakeet v2 int8 vs Nemotron 560 int8 vs 160 int8). (b) NVIDIA Open Model License (commercial use
allowed; check attribution terms before a public build). (c) One ONNX per chunk size: pick one, ship one.
(d) Downloads: ~630 MB more unless it replaces Parakeet.

**Next step proposal:** desktop twin first (tools/parakeet_desktop style): run the sherpa 560 ms int8 export through
a C++ streaming loop on the labeled clips from test-102, report WER vs Parakeet v2 and ms per hop on the eval box,
then port to the runner behind a Settings → Testing switch.

## test-104: built behind Settings → Testing → Speech engine (Dec 14, 2026)

Branch `step1/streaming-nemotron` off 08a667d (test-102). Route taken: **sherpa-onnx's own `OnlineRecognizer`** from
the AAR we already ship (2.0.1; Nemotron streaming support landed in 1.12.40), not our runner. It detects the NeMo
cache-aware export from its metadata and keeps the encoder caches and the RNN-T decoder state in each `OnlineStream`,
so the port to `parakeet_core.cc` above is not needed for the experiment.

- `core/StreamFeed`: the recorder hands every 100 ms read to `feed` (new `Recorder.onAudio`; no PauseCutter pieces).
  Reads are framed into hops of exactly one chunk (560 or 160 ms) and decoded on the speech thread as they fill. At
  release `finish` sends the partial hop, waits for queued hops, appends `chunk + 300 ms` of silence, marks input
  finished, runs what is ready and returns the whole text. One text to cleanup (`pieces` null, whole pass).
- `asr/NemotronStreaming`: greedy RNN-T, endpointing off (one dictation = one utterance), threads = speech cores when
  the core split is on, else the default 2–4; not pinned (sherpa's pool can't be pinned from Kotlin).
- Models: `csukuangfj2/sherpa-onnx-nemotron-speech-streaming-en-0.6b-{560,160}ms-int8-2026-04-25`, pinned to commits
  52056fd… (560) and 237e551… (160); 662 MB each (encoder 652.9 MB + decoder 7.3 + joiner 1.7 + tokens). Hashes checked
  against a sandbox download of the 560 ms files.
- Parakeet stays the fallback: a failed stream redoes the whole recording on Parakeet, as a failed live piece did.

### Sandbox CPU bench (rough estimate, not the phone)

aarch64 sandbox, **2 threads**, sherpa-onnx 2.0.1 Python, 36 Kokoro TTS clips from work/synth (augmented with noise,
reverb, codecs; mean 2.6 s, 93 s total, 250 words), trailing silence cut to 60 ms after the last word to mimic a
release right after speaking. Script `work/stream_bench/bench.py` (not in git).

| | Nemotron streaming 560 ms int8 | Parakeet TDT v2 int8 (offline, whole clip) |
|---|---|---|
| WER (lowercase, no punctuation) | **0.8 %** (2 / 250) | 2.0 % (5 / 250) |
| compute per 560 ms chunk | p50 109 ms, p90 124 ms, max 232 ms (142 chunks) | — |
| real-time factor | 0.175 (streamed, incl. flush chunks) | 0.077 |
| at release | flush p50 204 ms, max 396 ms (pad 860 ms = 1–2 chunks) | whole clip p50 178 ms (clips are 2.6 s; grows with length) |
| own punctuation / caps in output | 36 / 36 clips | — |

Tail padding at release (12 clips, same audio): pad 0 → 9.0 % WER (last words lost), 300 ms → 6.0 %, 560 ms → 3.7 %,
**chunk + 300 ms (860) → 0 %**; so the app pads `chunk + 300 ms`. Too few words to rank the two models (TTS, short
clips, ±1–2 errors decide it); it says the export runs, keeps state, flushes correctly and keeps up at ~0.2 × real time on
2 desktop-class cores. The phone's big cores are slower; the test logs' `streaming.rtf` and `hop_compute_p50_ms` are the
real numbers.
