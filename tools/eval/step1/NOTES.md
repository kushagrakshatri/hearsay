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
2. **Core split + pinning (an A/B, off by default).** `llm/CpuCores` reads `cpuinfo_max_freq`, takes every core faster than the slowest cluster,
   gives the fastest half to speech and the rest to cleanup. On Tensor G4: speech = cpu7 (X4) + cpu6 (A720), cleanup =
   cpu5 + cpu4 (A720), one thread per core, pinned with `sched_setaffinity` around each native call (llama.cpp's
   per-graph worker threads and ONNX Runtime's intra-op pool, created at session init, inherit the mask). If the
   kernel refuses (e.g. a cpuset of little cores) the call runs unpinned and telemetry says so. Settings → Testing →
   "Split cores between speech and cleanup" is **off by default** (= test-101: 4 threads each, unpinned); turning it
   on is the experiment. `llm/EngineOverlap` times every Parakeet run and llama.cpp call as alone or concurrent (the
   other engine busy at its start or starting during it), so the A/B reads: speech ms per audio second alone vs
   concurrent, cleanup ms alone vs concurrent, split on vs off (Sentry context `overlap`, plus `cores.split_on`).
   Sherpa fallback and LiteRT (Gemma) keep the old thread count.
3. **Per-stage telemetry** (ms and counts only). Second review (GPT-6.3 Astra on 491d8eb) found that `total_ms` starts
   after `Recorder.stop()` (worker join up to 500 ms + mic teardown + final VAD) and that `put()` returning doesn't
   prove the text landed. So context `stages` is timed **from finger release, before the recorder stops**:
   `recorder_drain_ms`, then up_to_audio_flushed / speech_done / cleanup_done / inserted / insert_confirmed ms, and
   `insert_confirmed` true/false. Confirmation re-reads the target field (floating mic: node text contains the
   inserted text; keyboard: text before the cursor ends with it), up to ~200 ms, only when test logs are on. `total_ms`
   is kept as before so it stays comparable with test-101; read `up_to_inserted_ms` for the true release-to-text time.
   Context `speech_queue`: max_backlog_ms (audio handed to speech but not transcribed yet, while talking),
   max_queue_wait_ms, backlog_at_release_ms, tail_ms, and tail_skipped_ms when the tail after the last piece is
   under 250 ms: `LiveSpeech.finish` does not transcribe such a tail on its own, so any word in it is lost (also a
   Sentry breadcrumb "short tail not transcribed"). Also: `cleanup` and `cleanup_last_piece` now carry llama.cpp's `prompt_tokens`,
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
| core split | — | **off by default**: same threads and scheduling as test-101 unless Kush turns it on | none by default |
| llama.cpp threads (split on) | 4, anywhere (could land on A520s) | 2, pinned to 2 A720s, never shared with speech | decode is memory-bound (0.6B Q8_0): about the same or faster, no little-core stragglers at each sync. Prefill of a 30–80-token turn is compute-bound: up to ~1.5–2x slower than 4 ideal big cores, but test-101 never had 4 uncontended big cores (ASR spun 4 threads at the same time). Net: neutral to faster while talking; the whole-text pass on long dictations is the case to watch |
| Parakeet threads (split on) | 4, anywhere | 2, pinned to X4 + A720 | the 200 ms/s on-phone encoder vs 64 ms/s desktop suggests stragglers on little cores; expected neutral to faster. Watch `cores.encoder_ms_per_audio_s` (test-101 p50 ~200) |
| recordings | none | off by default; when on, a background thread writes the WAV + JSON after the text is in | none on time to text (~2 MB write per minute of audio, off the critical path) |
| telemetry | — | edge loudness (one pass + sort of ~50 frames/s) after insert; stage marks; overlap counters (two atomics per model call) | < 5 ms, after the text is in |
| insert confirmation | — | re-reads the field after the insert, ≤ ~200 ms, test logs on only | text is already in; it can hold the floating mic's busy state up to ~200 ms when an app is slow to show the text (usually 0: the first read succeeds) |

By default (split off) the release → text path runs the same code as test-101 plus measurement. Risk and
fallback when the split is turned on: if pinning makes either engine slower on Kush's phone (e.g. the kernel moves the app to a cpuset
where only some of the chosen cores are allowed), turn off Settings → Testing → Split cores (instant A/B; applies at the
next dictation, engines reload once). It ships off, so nothing changes until he opts in. Compare in Sentry by `cores.split_on`, `stages.up_to_inserted_ms`,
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
- `app/src/test/.../llm/EngineOverlapTest.kt`: alone vs concurrent tally, warm-ups not counted.
- `DictationReportTest.stagesEdgesAndCoresGoInTheirOwnContexts`: the new Sentry contexts; no audio in the event.

These four were run locally on the JVM (kotlinc 2.x + JUnit 4.13, outside Gradle) before pushing; CI runs the full suite.

## test-103: Back up to my Google Drive (opt-in, testing builds only)

Approved by Kush Dec 14, 2026. Settings → More → Recordings → **Back up to my Google Drive**, off by default, usable
only while Keep recordings is on. Turning it on signs in with Google Identity Services `AuthorizationClient`, scope
`drive.file` only. Each kept clip goes to the Drive folder **"Hearsay recordings"** as `<id>.wav` plus `<id>.json`
(raw ASR, typed, label, labeled, timing, models, app build, surface/app/style, edges). Saving a label re-uploads only
that clip's JSON (in place; a JSON deleted in Drive is put back). Deleting a clip on the phone leaves Drive alone.
Clips kept before the switch went on are backed up too. Status in the sheet: "N backed up · last sync <when>" (+ "M
waiting") and the last error in plain words; "Back up now" re-queues at once.

- Code: `recordings/DriveSync.kt` (plain JVM: plan, per-clip JSON, state file `files/drive-backup.json`, run loop; unit
  tested in `DriveSyncTest`), `src/telemetry/.../recordings/DriveBackend.kt` (sign-in, WorkManager job, Drive v3 REST on
  HttpURLConnection: resumable upload for WAVs, multipart for JSON, PATCH-override for label updates), no-op twin in
  `src/notelemetry`. `-PnoTelemetry` drops play-services-auth and work-runtime with Sentry.
- OAuth: Google Cloud project `hearsay-517722` ("Hearsay"), Drive API enabled, consent screen External / Testing with
  kushagrakshatri16@gmail.com as the only test user, scope drive.file only. Android clients: `dev.hearsay` + release
  SHA-1 7C:43:…:FF:D7, `dev.hearsay.debug` + debug SHA-1 87:E8:…:DF:EE. Nothing secret in the app.
- Sentry gets only a `drive` breadcrumb with the outcome name and counts; never audio, text or file names.

### Latency: nothing new on the dictation path

- The only touch on a dictation is in `Recordings.keep`'s existing background thread, after the WAV/JSON save that
  already ran there: a pref read and, with backup on, a WorkManager enqueue (a small DB write, async). It happens after
  the text is in, on a thread the dictation never waits on. With backup off it's one SharedPreferences read.
- Recorder, speech, cleanup and insert code are unchanged (no new hooks in `audio/`, `core/`, `cleanup/`, `ime/`,
  `bubble/`). The mic check uses `AudioManager.getActiveRecordingConfigurations()` from the upload job, not a flag on
  the mic thread.
- The upload job: WorkManager, unmetered network required, exponential backoff from 30 s, background thread priority.
  It checks the mic before every request and every 64 KB of a WAV stream (at most every 250 ms); if any recording is
  active it stops and retries later, so it never competes with a dictation for more than ~250 ms of network writes.
  Per-step state is saved, so a stop loses at most the WAV in flight.
- WorkManager's startup initializer is removed from the manifest; WorkManager starts on demand, and at app start only
  if backup was ever turned on (`HearsayApp` → `DriveBackend.init`, a few ms on cold start for those users only).
- Not measured on a phone yet (no device here). Watch `stages.up_to_inserted_ms` with backup on vs off; expected equal.

# test-104: streaming speech (Nemotron, beta) behind a switch

Branch `step1/streaming-nemotron`, started off 08a667d (test-102) and rebased onto a95e4d0 (test-103, Drive backup),
so test-104 keeps recordings and Drive backup. Design and sandbox bench: STREAMING.md, "test-104".

## Latency check vs test-102 (standing rule)

| part | test-102 | test-104, Speech engine = Parakeet (default) | test-104, Streaming |
|---|---|---|---|
| recorder | VAD pieces to `LiveSpeech.add` | same; `onAudio` is null, no extra work per read | every read to `StreamFeed.feed` (array copy), no pieces |
| speech while talking | Parakeet per piece | same code | one Nemotron chunk per 560 ms hop on the speech thread |
| at release | wait for the piece in flight + the tail on Parakeet | same | partial hop + queued hops + 860 ms pad (1–2 chunks) |
| cleanup | pieces / open tail / whole pass | same | whole pass over one text (no clean-ahead) |
| download | Parakeet | same; retry (3 tries, 2 s / 6 s apart) only acts when a download fails | +662 MB |

With the switch on Parakeet (the default, and the only choice in public builds: `ModelManager.streaming` is null without
telemetry), the release → text path is test-102's code: the only changes on it are a null check in the recorder, a
`streaming` check in each surface, and `pieces` becoming nullable (always non-null there). Expected: identical
`up_to_inserted_ms`.

Streaming, expected: speech at release ≈ flush_ms (sandbox p50 204 ms on 2 threads, ~1–2 chunks of phone compute)
against test-101/102's ~600–800 ms p50; but cleanup loses clean-ahead (one whole pass at release), so long dictations
may be slower end to end until live cleanup is rebuilt for one growing text. Read in Sentry by `speech_mode`:
`stages.up_to_speech_done_ms`, `stages.up_to_inserted_ms`, `streaming.flush_ms`, `streaming.rtf`,
`streaming.hop_compute_p50_ms` / `_max_ms`, `streaming.max_backlog_ms` (> a chunk or two means the phone can't keep up),
`streaming.backlog_at_release_ms`, `overlap.speech_concurrent_*`.

Memory: streaming loads Nemotron (~0.7 GB) and the surfaces still preload Parakeet as the fallback, so both can be in
memory (~1.4 GB of speech models); fine on a 12 GB phone, worth watching for low-memory kills.

## Tests added

- `app/src/test/.../core/StreamFeedTest.kt`: hop framing (560 / 160 ms, partial hop at release), decoder state carried
  across hops (no sample dropped or re-read), tail flush, compute / RTF / backlog stats, backlog under a busy speech
  thread, decoder failure → null (Parakeet redo), cancel frees the decoder.
- `DictationReportTest.streamingIsTaggedAndItsNumbersGoInTheirOwnContext`: tags and context, no new text fields.
