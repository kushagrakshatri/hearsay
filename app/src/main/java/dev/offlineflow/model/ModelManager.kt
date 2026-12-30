package dev.offlineflow.model

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * Downloads, verifies and stores on-device speech models. The only network use in the app.
 * Every file is pinned by size and SHA-256; a mismatch is deleted, never loaded.
 */
class ModelManager(context: Context) {
    private val appContext = context.applicationContext
    private val prefs = context.getSharedPreferences("hearsay", Context.MODE_PRIVATE)
    private val root = File(context.filesDir, "models").apply {
        mkdirs()
        // Retired picks (untuned LFM2.5 1.2B and MiniCPM5 1B, Nov 2026): free their space.
        for (n in RETIRED) { File(this, "llm/$n").delete(); File(this, "llm/$n.part").delete() }
        // Superseded versions of a model still offered. Their partial downloads are dropped. A fully downloaded old
        // file is KEPT and keeps the model working (see [usableFile]) until the new version has downloaded and passed
        // its size + SHA-256 check; only then is it deleted (see [dropSuperseded]). The new version is fetched in the
        // background (see [downloadUpgrades]). Deleting it first left a phone with no model when the ~1 GB upgrade
        // was interrupted (Dec 2026). Size alone is not enough: a same-size corrupt replacement must not evict the
        // working file. Startup only trusts a stored verification marker (no ~1 GB hash on this path).
        for ((n, m) in SUPERSEDED) {
            val rel = if (m.subdir.isEmpty()) n else "${m.subdir}/$n"
            val old = File(this, rel)
            File(old.path + ".part").delete()
            if (!old.exists()) continue
            val current = m.assets.first()
            val currentFile = File(old.parentFile, current.name)
            if (markerValid(current, currentFile)) {
                old.delete() // the new version is already here and SHA-256 verified
                forgetVerified(old)
            } else {
                prefs.edit().putBoolean(KEY_UPGRADE + m.name, true).apply()
            }
        }
    }
    /** Evaluated LLM prompt prefixes, kept so a restarted process doesn't decode them again. */
    val prefixCacheDir = File(context.cacheDir, "llm-prefix")
    /** LiteRT-LM's own load cache (compiled GPU kernels, weight layouts). */
    val engineCacheDir = File(context.cacheDir, "litertlm")
    /** Which LiteRT-LM backends failed to start on this phone, so they aren't retried. */
    val engineStateDir = File(context.filesDir, "engine-state")

    /** STREAMING: a cache-aware streaming speech model, picked only in Settings → Testing (never in the speech picker). */
    enum class Kind { SPEECH, CLEANUP, STREAMING }
    /**
     * LLAMA: llama.cpp on the CPU (GGUF). LITERT: Google LiteRT-LM, GPU with CPU fallback (.litertlm).
     * NEMOTRON: sherpa-onnx's streaming recognizer (asr/NemotronStreaming).
     * LFM3_AUDIO: single-model audio-to-clean-text via llama.cpp + libmtmd (GGUF + mmproj).
     */
    enum class Engine { WHISPER, PARAKEET, LLAMA, LITERT, NEMOTRON, LFM3_AUDIO }

    /** [patchedBytes]: size of the same file after an on-phone patch (see [EncoderPatch]), also accepted as ready. */
    data class Asset(val name: String, val url: String, val bytes: Long, val sha256: String, val patchedBytes: Long = -1) {
        /** Cheap presence check: the file exists at the original or patched size. Does not hash. */
        fun complete(f: File) = f.exists() && (f.length() == bytes || f.length() == patchedBytes)

        /** SHA-256 this file must match: the patched digest after an on-phone patch, otherwise [sha256]. */
        fun expectedSha256(f: File): String =
            if (patchedBytes >= 0L && f.length() == patchedBytes) EncoderPatch.PATCHED_SHA else sha256
    }

    enum class Model(val label: String, val kind: Kind, val engine: Engine, val subdir: String, val assets: List<Asset>) {
        PARAKEET_V2(
            "Parakeet TDT 0.6B v2 (NVIDIA) · most accurate", Kind.SPEECH, Engine.PARAKEET, "parakeet-tdt-0.6b-v2-int8",
            listOf(
                // Downloaded as pinned upstream, then patched once on the phone to also output layer-11 states.
                hf("encoder.int8.onnx", EncoderPatch.ORIGINAL_BYTES, EncoderPatch.ORIGINAL_SHA, EncoderPatch.PATCHED_BYTES),
                hf("decoder.int8.onnx", 7_257_753, "b6bb64963457237b900e496ee9994b59294526439fbcc1fecf705b31a15c6b4e"),
                hf("joiner.int8.onnx", 1_739_080, "7946164367946e7f9f29a122407c3252b680dbae9a51343eb2488d057c3c43d2"),
                hf("tokens.txt", 9_384, "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d"),
            ),
        ),
        WHISPER_BASE_EN(
            "Whisper base.en (OpenAI) · small and light", Kind.SPEECH, Engine.WHISPER, "",
            listOf(
                Asset(
                    "ggml-base.en-q5_1.bin",
                    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en-q5_1.bin",
                    59_721_011, "4baf70dd0d7c4247ba2b81fafd9c01005ac77c2f9ef064e00dcf195d0e2fdd2f",
                ),
            ),
        ),
        /**
         * Liquid AI LFM3-Audio-2B (LFM Open License v1.0): single-model audio-to-clean-text via llama.cpp + libmtmd.
         * Runs one whole-utterance pass from 16 kHz PCM directly to cleaned text, skipping the separate cleanup LLM.
         */
        LFM3_AUDIO_2B(
            "LFM3-Audio 2B Hearsay Cleanup v4 (Liquid AI, LFM Open License) · single-model speech + cleanup",
            Kind.SPEECH, Engine.LFM3_AUDIO, "lfm3-audio-2b",
            listOf(
                // Hearsay cleanup fine-tune v4 (Dec 2026: Q4_0).
                // Base LFM3-Audio-2B-Q4_0.gguf, v1 and v2 are in SUPERSEDED: kept working until v4 is verified, then removed.
                Asset(
                    "hearsay-lfm3-audio-2b-cleanup-v4-Q4_0.gguf",
                    "https://github.com/kushagrakshatri/hearsay/releases/download/model-hearsay-lfm3-audio-2b-cleanup-v4/hearsay-lfm3-audio-2b-cleanup-v4-Q4_0.gguf",
                    1_049_618_816, "04163f9193f4e56ea4dd14ec98b430f4947d883941b2664cf79dfe8e52ca5c89",
                ),
                Asset(
                    "mmproj-LFM3-Audio-2B-Q4_K_M.gguf",
                    "$LFM3_AUDIO_REPO/mmproj-LFM3-Audio-2B-Q4_K_M.gguf",
                    172_418_048, "1a3a895160aad17c1f52117a6ee4cea8e68988651ea5a33c5b990539e8eae81d",
                ),
            ),
        ),
        QWEN35_2B(
            "Qwen3.5 2B (Alibaba) · CPU", Kind.CLEANUP, Engine.LLAMA, "llm",
            listOf(
                Asset(
                    "Qwen3.5-2B-Q4_K_M.gguf",
                    "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
                    1_280_835_840, "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
                ),
            ),
        ),
        GEMMA4_E2B_GPU(
            "Gemma 4 E2B (Google, LiteRT-LM) · GPU", Kind.CLEANUP, Engine.LITERT, "llm",
            listOf(
                Asset(
                    "gemma-4-E2B-it.litertlm",
                    "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm",
                    2_588_147_712, "181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c",
                ),
            ),
        ),
        GEMMA4_E2B(
            "Gemma 4 E2B (Google, GGUF) · CPU", Kind.CLEANUP, Engine.LLAMA, "llm",
            listOf(
                Asset(
                    "gemma-4-E2B-it-Q4_0.gguf",
                    "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_0.gguf",
                    2_841_481_184, "8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52",
                ),
            ),
        ),
        /**
         * Emberon-2 by Promethic Labs: a dictation-cleanup fine-tune of Liquid AI's LFM2.5-350M,
         * LFM Open License v1.0 (free under US$10M revenue; attribution in the picker, README, NOTICE).
         * Runs zero-shot with the one-line prompt it was trained on (see LlmCleaner.ZERO_SHOT_SYSTEM).
         */
        EMBERON2(
            "Emberon-2 (Promethic Labs, on Liquid LFM2.5 350M, LFM Open License) · CPU", Kind.CLEANUP, Engine.LLAMA, "llm",
            listOf(
                Asset(
                    "Emberon-2-Q4_K_M.gguf",
                    "https://huggingface.co/PromethicLabs/Emberon-2/resolve/main/Emberon-2-Q4_K_M.gguf",
                    199_996_928, "18fead8b8df3808ed47a84cd41a5a0617e3374d1a62dd52e3ba4bfb839810ffd",
                ),
            ),
        ),
        /**
         * Hearsay Clean (beta, testing builds): Hearsay's own cleanup fine-tune of Qwen3-0.6B (Apache 2.0),
         * LoRA merged, GGUF Q8_0. Trained (tools/eval/finetune on ft/qwen3-cleanup) on the app's Qwen3 chat
         * format with thinking off and the zero-shot line (LlmCleaner.ZERO_SHOT_SYSTEM), so it runs the
         * zero-shot path like Emberon-2. Hosted on the repo's model prerelease, pinned below.
         */
        HEARSAY_CLEAN(
            "Hearsay Clean beta (Hearsay fine-tune of Qwen3 0.6B, Apache 2.0) · CPU", Kind.CLEANUP, Engine.LLAMA, "llm",
            listOf(
                // v2 (run 2, Dec 2026). v1's file is in SUPERSEDED: deleted on start and replaced by this one.
                Asset(
                    "hearsay-qwen3-0.6b-cleanup-v2-Q8_0.gguf",
                    "https://github.com/kushagrakshatri/hearsay/releases/download/model-hearsay-qwen3-0.6b-cleanup-v2/hearsay-qwen3-0.6b-cleanup-v2-Q8_0.gguf",
                    639_446_880, "ef621c815d49b0a73b0f0a6efc2054276d750a5d5de14da2a8e0f197ba3ef159",
                ),
            ),
        ),
        /**
         * Hearsay Clean + names (beta, testing builds): fine-tune run 4 of the same Qwen3-0.6B, trained to use a short
         * "Relevant vocabulary: A; B" line before the transcript. The app fills it per stretch of speech with up to 4 of the
         * user's dictionary words, learned words and on-screen names, picked by the bundled names retriever
         * (cleanup/NameRetriever.kt). Its own file, so Hearsay Clean (v2) stays as it is beside it.
         */
        HEARSAY_CLEAN_NAMES(
            "Hearsay Clean + names beta (Hearsay fine-tune of Qwen3 0.6B, Apache 2.0) · CPU", Kind.CLEANUP, Engine.LLAMA, "llm",
            listOf(
                // v4 (run 5, Dec 2026: numbers, broader data), from the model-hearsay-qwen3-0.6b-cleanup-v4 prerelease.
                // v3 (run 4) is in SUPERSEDED: deleted on start and replaced by this one.
                Asset(
                    "hearsay-qwen3-0.6b-cleanup-v4-Q8_0.gguf",
                    "https://github.com/kushagrakshatri/hearsay/releases/download/model-hearsay-qwen3-0.6b-cleanup-v4/hearsay-qwen3-0.6b-cleanup-v4-Q8_0.gguf",
                    639_446_880, "6f173e32c7fd2abb28a973c04312783017133769c4ab4e2685d76ac297690af5",
                ),
            ),
        ),
        /**
         * Streaming (Nemotron, beta), test-104: NVIDIA nemotron-speech-streaming-en-0.6b (NVIDIA Open Model License),
         * cache-aware FastConformer RNN-T, sherpa-onnx int8 export with a 560 ms chunk (one ONNX per chunk size). Pinned
         * to the HF commit; sizes and SHA-256 from that commit's LFS pointers (tokens.txt hashed after download).
         */
        NEMOTRON_STREAM_560(
            "Nemotron Speech Streaming 0.6B, 560 ms (NVIDIA) · streaming", Kind.STREAMING, Engine.NEMOTRON,
            "nemotron-speech-streaming-en-0.6b-560ms-int8",
            nemotron(NEMOTRON_560_REPO, "7d932213491ad355c6e5576705dc3494731a52af87d7a1b954559340147909d8"),
        ),
        /** The same model exported with a 160 ms chunk (lower look-ahead while talking, ~0.6 WER points worse on the card). */
        NEMOTRON_STREAM_160(
            "Nemotron Speech Streaming 0.6B, 160 ms (NVIDIA) · streaming", Kind.STREAMING, Engine.NEMOTRON,
            "nemotron-speech-streaming-en-0.6b-160ms-int8",
            nemotron(NEMOTRON_160_REPO, "71111f61b18e1e65e01e369434a5c0434868d2f44892742ae54240600c681209"),
        ),
        QWEN35_0_8B(
            "Qwen3.5 0.8B (Alibaba) · CPU", Kind.CLEANUP, Engine.LLAMA, "llm",
            listOf(
                Asset(
                    "Qwen3.5-0.8B-Q4_K_M.gguf",
                    "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
                    532_517_120, "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
                ),
            ),
        );

        val approxMb: Int get() = (assets.sumOf { it.bytes } / 1_000_000).toInt()
        val shortName: String get() = label.substringBefore(" (")

        /** What people see: a plain tier name, a one-line promise, and the size. Specs stay in [label]. */
        val tier: String get() = when (this) {
            PARAKEET_V2 -> "Accurate"
            WHISPER_BASE_EN -> "Light"
            LFM3_AUDIO_2B -> "LFM3-Audio (beta)"
            QWEN35_0_8B -> "Light"
            EMBERON2 -> "Fast"
            HEARSAY_CLEAN -> "Hearsay Clean (beta)"
            HEARSAY_CLEAN_NAMES -> "Hearsay Clean + names (beta)"
            QWEN35_2B -> "Balanced"
            GEMMA4_E2B_GPU -> "Best"
            GEMMA4_E2B -> "Best (no GPU)"
            NEMOTRON_STREAM_560 -> "Streaming (Nemotron, beta) 560 ms"
            NEMOTRON_STREAM_160 -> "Streaming (Nemotron, beta) 160 ms"
        }
        val blurb: String get() = when (this) {
            PARAKEET_V2 -> "Catches more words, names and accents. Best on newer phones."
            WHISPER_BASE_EN -> "Small and quick. Works well on any phone."
            LFM3_AUDIO_2B -> "Single-model speech and cleanup in one pass. Built on Liquid AI's LFM3-Audio-2B under the LFM Open License v1.0."
            QWEN35_0_8B -> "Quick touch-ups on the processor. Easy on battery and space."
            HEARSAY_CLEAN -> "Hearsay's own cleanup model, trained on dictations like yours. Testing. Doesn't do voice edits. Built on Alibaba's Qwen3 0.6B (Apache 2.0)."
            HEARSAY_CLEAN_NAMES -> "Hearsay Clean, newest: better with numbers, and trained to spell your names: words in your dictionary, ones it learned from your fixes, and names on screen. Testing. Doesn't do voice edits. Built on Alibaba's Qwen3 0.6B (Apache 2.0)."
            EMBERON2 -> "Tiny and quick, made only for dictation. Doesn't do voice edits or lists. Emberon-2 by Promethic Labs, built on Liquid AI's LFM2.5 under the LFM Open License v1.0."
            QWEN35_2B -> "Smarter rewrites on the processor. Fine on most newer phones."
            GEMMA4_E2B_GPU -> "The most natural writing, on your phone's graphics chip, so it's quick too. Uses the processor if the graphics chip can't run it."
            GEMMA4_E2B -> "Same Gemma 4 on the processor only. Slower; for phones where Best won't start."
            NEMOTRON_STREAM_560, NEMOTRON_STREAM_160 -> "Transcribes while you talk, so little is left at release. Testing. " +
                "NVIDIA Nemotron Speech Streaming 0.6B (NVIDIA Open Model License)."
        }
        /** Streaming models: the encoder's chunk (= hop) in ms; 0 for every other model. */
        val chunkMs: Int get() = when (this) {
            NEMOTRON_STREAM_560 -> 560
            NEMOTRON_STREAM_160 -> 160
            else -> 0
        }
        /**
         * Dictation fine-tunes that run on the one-line prompt they were trained on (LlmCleaner zero-shot
         * path): no notes or examples, no voice edits, cleaned live while the user talks.
         */
        val zeroShot: Boolean get() = this == EMBERON2 || this == HEARSAY_CLEAN || this == HEARSAY_CLEAN_NAMES

        /**
         * Trained with a "Relevant vocabulary:" line of the user's names picked by the names retriever (Hearsay Clean + names):
         * the app shows it those instead of respelling sound-alikes after it.
         */
        val usesNames: Boolean get() = this == HEARSAY_CLEAN_NAMES

        /** Single-model speech engines that clean directly from audio in one pass (skip separate cleanup LLM). */
        val singlePassCleanup: Boolean get() = engine == Engine.LFM3_AUDIO

        val size: String get() = if (approxMb >= 1000) "%.1f GB".format(approxMb / 1000f) else "$approxMb MB"
    }

    /** The one voice model: LFM3-Audio goes from audio to clean text in a single pass. */
    val recommended: Model
        get() = Model.LFM3_AUDIO_2B

    /** Run Parakeet on sherpa-onnx's recognizer instead of Hearsay's own engine (Settings switch, kept for one release as an A/B). */
    var speechOnSherpa: Boolean
        get() = prefs.getBoolean(KEY_SHERPA, false)
        set(value) { prefs.edit().putBoolean(KEY_SHERPA, value).apply() }

    /**
     * Settings → Testing → Speech engine (test-104): the streaming model to dictate with, or null for Parakeet (the
     * default; the dictation path is then exactly as before). Testing builds only: always null where telemetry is
     * compiled out. Used only once downloaded ([isReady]); Parakeet stays the fallback.
     */
    var streaming: Model?
        get() = if (!dev.offlineflow.telemetry.Telemetry.available) null
            else prefs.getString(KEY_STREAMING, null)?.let { n -> Model.entries.firstOrNull { it.name == n && it.kind == Kind.STREAMING } }
        set(value) {
            require(value == null || value.kind == Kind.STREAMING)
            prefs.edit().apply { if (value == null) remove(KEY_STREAMING) else putString(KEY_STREAMING, value.name) }.apply()
        }

    /**
     * The speech model in use: [recommended], unless another was picked in Settings → Diagnostics & Labs.
     * Picks made with the old public model list (the "model" preference) are ignored, so everyone is on the
     * one engine.
     */
    var selected: Model
        get() = prefs.getString(KEY_MODEL, null)
            ?.let { name -> Model.entries.firstOrNull { it.name == name && it.kind == Kind.SPEECH } } ?: recommended
        set(value) {
            require(value.kind == Kind.SPEECH)
            prefs.edit().apply { if (value == recommended) remove(KEY_MODEL) else putString(KEY_MODEL, value.name) }.apply()
        }

    /**
     * Cleanup LLM default: Gemma 4 E2B on LiteRT-LM (GPU, CPU fallback) on ~8 GB+ phones (it
     * shares RAM with the speech model; on the GPU it needs well under 1 GB of CPU memory),
     * Emberon-2 on every phone (Nov 2026): 200 MB, matched Qwen3.5 2B on the cleanup eval and
     * cleaned a 16 s dictation in 1.3 s on a phone where Qwen3.5 2B took 9.1 s.
     */
    val recommendedCleanup: Model
        get() = Model.EMBERON2

    /** null = LLM cleanup off (rules only). */
    var selectedCleanup: Model?
        get() = when (val v = prefs.getString(KEY_CLEANUP, null)) {
            null -> defaultCleanup()
            OFF -> null
            else -> Model.entries.firstOrNull { it.name == v && it.kind == Kind.CLEANUP } ?: defaultCleanup()
        }
        set(value) {
            require(value == null || value.kind == Kind.CLEANUP)
            prefs.edit().putString(KEY_CLEANUP, value?.name ?: OFF).apply()
        }

    /**
     * Someone who never picked keeps the default they already downloaded (Qwen3.5 2B was the
     * default before the GPU model) rather than suddenly needing a new 2.6 GB download.
     */
    private fun defaultCleanup(): Model {
        val rec = recommendedCleanup
        if (isReady(rec)) return rec
        return listOf(Model.QWEN35_2B, Model.GEMMA4_E2B_GPU, Model.GEMMA4_E2B, Model.QWEN35_0_8B).firstOrNull { isReady(it) } ?: rec
    }

    /** A downloaded llama.cpp cleanup model to use when a LiteRT-LM one can't start on this phone. */
    fun fallbackCleanup(): Model? =
        listOf(Model.GEMMA4_E2B, Model.QWEN35_2B, Model.QWEN35_0_8B).firstOrNull { isReady(it) }

    /** A downloaded model that can do voice edits, for when a zero-shot model (Emberon-2, Hearsay Clean) is picked. */
    fun editFallback(): Model? =
        listOf(Model.QWEN35_2B, Model.QWEN35_0_8B, Model.GEMMA4_E2B, Model.GEMMA4_E2B_GPU).firstOrNull { isReady(it) }

    /**
     * The names retriever for a model trained with it ([Model.usesNames]); null for other models, or when the bundled asset
     * can't be read (the model then runs with no names line, which it was also trained on).
     */
    fun retrieverFor(m: Model): dev.offlineflow.cleanup.NameRetriever? = if (!m.usesNames) null else runCatching { nameRetriever(appContext) }
        .onFailure { dev.offlineflow.telemetry.Telemetry.problem("names retriever failed to load", it, mapOf("model" to m.name)) }.getOrNull()

    fun dir(m: Model): File = if (m.subdir.isEmpty()) root else File(root, m.subdir)
    /** Where [asset]'s current version lives (and downloads to). To load a model, use [usableFile]. */
    fun file(m: Model, asset: Asset = m.assets.first()) = File(dir(m), asset.name)

    /** Kept older versions of [m]'s first asset, newest first (only fully downloaded, verified files are ever named this way). */
    fun previousFiles(m: Model): List<File> = supersededNames(m).map { File(dir(m), it) }.filter { it.exists() }

    /**
     * The file to load for [asset]: its current version when SHA-256 verified, else (first asset only) the newest kept
     * older version, so the model keeps working while its upgrade downloads. Callers check [isReady] first.
     * Hashing happens only when the stored marker is missing or stale (see [verified]).
     */
    fun usableFile(m: Model, asset: Asset = m.assets.first()): File =
        pickUsable(asset, file(m, asset), if (asset == m.assets.first()) previousFiles(m) else emptyList())

    /** True when every file is on the phone: the current version, or for the first asset a kept older one. Size only. */
    fun isReady(m: Model) = m.assets.all { a ->
        a.complete(file(m, a)) || (a == m.assets.first() && previousFiles(m).isNotEmpty())
    }

    /** True while [m] runs on a kept older version because its upgrade hasn't finished or isn't verified yet. */
    fun onPreviousVersion(m: Model) = previousFiles(m).isNotEmpty() && !markerValid(m.assets.first(), file(m))

    /** Bytes this model takes on disk, including partial downloads and a kept older version. */
    fun bytesOnDisk(m: Model): Long = m.assets.sumOf { a ->
        file(m, a).length() + File(file(m, a).path + ".part").length()
    } + previousFiles(m).sumOf { it.length() }

    /** Deletes this model's files (partial downloads and kept older versions too) to free space. */
    fun delete(m: Model) {
        for (a in m.assets) {
            val dest = file(m, a)
            dest.delete(); File(dest.path + ".part").delete(); forgetVerified(dest)
            File(dest.path + EncoderPatch.TMP_SUFFIX).delete(); File(dest.path + EncoderPatch.FAILED_SUFFIX).delete()
        }
        previousFiles(m).forEach { it.delete(); forgetVerified(it) }
        prefs.edit().remove(KEY_UPGRADE + m.name).apply()
    }

    /** Deletes [m]'s kept older versions; only call once its current files are all SHA-256 verified. */
    private fun dropSuperseded(m: Model) {
        if (!m.assets.all { verified(it, file(m, it)) }) return
        for (f in previousFiles(m)) {
            if (f.delete()) {
                forgetVerified(f)
                dev.offlineflow.telemetry.Telemetry.step("model", "old version removed", mapOf("model" to m.name, "file" to f.name))
            }
        }
    }

    /**
     * Fetches the new version of each model whose older file was deleted at start (it had been
     * downloaded), so a phone that had it keeps it without tapping download again. Blocking; call
     * off the main thread. The mark stays until it succeeds, so a failed try runs again next start.
     */
    fun downloadUpgrades() {
        for (m in Model.entries) {
            if (!prefs.getBoolean(KEY_UPGRADE + m.name, false)) continue
            // The old version stays until the new one is verified, so this needs room for both. Not enough room: keep
            // the old version working and try again next start, rather than fail halfway through a ~1 GB download.
            val need = m.assets.filter { !it.complete(file(m, it)) }.sumOf { it.bytes - File(file(m, it).path + ".part").length() }
            val free = dir(m).apply { mkdirs() }.usableSpace
            if (!hasRoomFor(need, free)) {
                dev.offlineflow.telemetry.Telemetry.step("model", "upgrade skipped, low storage",
                    mapOf("model" to m.name, "need_mb" to "${need / 1_000_000}", "free_mb" to "${free / 1_000_000}"))
                continue
            }
            runCatching { download(m) {} }
                .onSuccess { prefs.edit().remove(KEY_UPGRADE + m.name).apply() }
                .onFailure { dev.offlineflow.telemetry.Telemetry.problem("model upgrade download failed", it, mapOf("model" to m.name)) }
        }
    }

    /** Blocking; call off the main thread. Resumes partial downloads; verifies each file. */
    fun download(m: Model, onProgress: (Int) -> Unit) = synchronized(lockFor(m)) {
        dir(m).mkdirs()
        val total = m.assets.sumOf { it.bytes }
        var before = 0L
        for (a in m.assets) {
            val dest = file(m, a)
            if (!verified(a, dest)) {
                // Same-size corrupt leftovers must not skip the download: drop them and fetch again.
                if (dest.exists()) { dest.delete(); forgetVerified(dest) }
                withRetry(a) { fetch(a, dest) { got -> onProgress(((before + got) * 100 / total).toInt()) } }
            }
            before += a.bytes
            onProgress((before * 100 / total).toInt())
        }
        // Every current file is here and SHA-256 verified: now (and only now) the old version can go.
        dropSuperseded(m)
        prefs.edit().remove(KEY_UPGRADE + m.name).apply()
    }

    /**
     * Retries a failed file download (a dropped connection, a Hugging Face 5xx): [DOWNLOAD_TRIES] tries in all, a few
     * seconds apart; each try resumes the partial file (a failed verification has deleted it, so that try starts over).
     */
    private fun withRetry(a: Asset, block: () -> Unit) {
        var last: Throwable? = null
        for (attempt in 1..DOWNLOAD_TRIES) {
            try { block(); return } catch (t: Throwable) {
                if (t is InterruptedException) throw t
                last = t
                if (attempt < DOWNLOAD_TRIES) {
                    dev.offlineflow.telemetry.Telemetry.step("model", "download retry", mapOf("file" to a.name, "attempt" to "$attempt"))
                    Thread.sleep(retryDelayMs(attempt))
                }
            }
        }
        throw last!!
    }

    private fun fetch(a: Asset, dest: File, onBytes: (Long) -> Unit) {
        val part = File(dest.path + ".part")
        var done = if (part.exists()) part.length() else 0L
        if (done > a.bytes) { part.delete(); done = 0 }
        if (done < a.bytes) {
            val conn = (URL(a.url).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = true
                if (done > 0) setRequestProperty("Range", "bytes=$done-")
                connectTimeout = 15_000; readTimeout = 30_000
            }
            if (done > 0 && conn.responseCode != HttpURLConnection.HTTP_PARTIAL) { part.delete(); done = 0 }
            conn.inputStream.use { input ->
                FileOutputStream(part, done > 0).use { out ->
                    val buf = ByteArray(256 * 1024)
                    var lastReport = 0L
                    while (true) {
                        val n = input.read(buf); if (n < 0) break
                        out.write(buf, 0, n); done += n
                        if (done - lastReport > 1_000_000) { onBytes(done); lastReport = done }
                    }
                }
            }
        }
        if (part.length() != a.bytes || sha256(part) != a.sha256) {
            dev.offlineflow.telemetry.Telemetry.problem("model download failed verification", IllegalStateException("${a.name} size/SHA mismatch"),
                mapOf("file" to a.name, "bytes" to "${part.length()}", "expected_bytes" to "${a.bytes}"))
            part.delete()
            error("${a.name} failed verification, please download again")
        }
        check(part.renameTo(dest)) { "Could not save ${a.name}" }
        rememberVerified(a, dest)
    }

    companion object {
        /** Retired picks (untuned LFM2.5 1.2B and MiniCPM5 1B, Nov 2026), deleted on start. */
        private val RETIRED = listOf("LFM2.5-1.2B-Instruct-Q4_K_M.gguf", "MiniCPM5-1B-Q4_K_M.gguf")
        /** Old files of models still offered (old file name to model), replaced by the model's current asset. */
        // Lazy: [Model]'s constants call into this companion, so if Model is touched first, an eager map here would
        // be built while Model's entries are still null (seen in unit tests) and silently match nothing.
        private val SUPERSEDED by lazy { mapOf(
            "hearsay-qwen3-0.6b-cleanup-Q8_0.gguf" to Model.HEARSAY_CLEAN,
            "hearsay-qwen3-0.6b-cleanup-v3-Q8_0.gguf" to Model.HEARSAY_CLEAN_NAMES,
            "LFM3-Audio-2B-Q4_0.gguf" to Model.LFM3_AUDIO_2B,
            "hearsay-lfm3-audio-2b-cleanup-v1-Q4_0.gguf" to Model.LFM3_AUDIO_2B,
            "hearsay-lfm3-audio-2b-cleanup-v2-Q4_0.gguf" to Model.LFM3_AUDIO_2B,
        ) }
        private const val KEY_UPGRADE = "upgrade_"
        /** Free space kept beyond an upgrade's own bytes, so the phone isn't left full. */
        const val UPGRADE_MARGIN_BYTES = 300_000_000L

        /** Old file names of [m]'s first asset, newest first (SUPERSEDED lists them oldest first). */
        fun supersededNames(m: Model): List<String> = SUPERSEDED.filterValues { it == m }.keys.toList().asReversed()

        /** Sidecar written after a successful SHA-256 check. Invalidated when the file's size or mtime changes. */
        const val VERIFY_SUFFIX = ".sha256"

        fun verifyMarkerFile(f: File) = File(f.path + VERIFY_SUFFIX)

        /**
         * True when [f] is size-complete and a stored marker matches its size, mtime and expected hash.
         * Does not hash. Used on startup and other hot paths.
         */
        fun markerValid(asset: Asset, f: File): Boolean {
            if (!asset.complete(f)) return false
            val marker = verifyMarkerFile(f)
            if (!marker.isFile) return false
            val fields = marker.readLines().mapNotNull { line ->
                val i = line.indexOf('=')
                if (i <= 0) null else line.substring(0, i) to line.substring(i + 1)
            }.toMap()
            return fields["sha256"] == asset.expectedSha256(f) &&
                fields["bytes"] == f.length().toString() &&
                fields["mtime"] == f.lastModified().toString()
        }

        /**
         * Record that [f] passed SHA-256 against [asset]'s expected hash. Best-effort: a full disk must not
         * make an otherwise verified model unloadable. The next load hashes again if the marker is missing.
         */
        fun rememberVerified(asset: Asset, f: File) {
            runCatching {
                verifyMarkerFile(f).writeText(
                    "sha256=${asset.expectedSha256(f)}\nbytes=${f.length()}\nmtime=${f.lastModified()}\n",
                )
            }
        }

        fun forgetVerified(f: File) {
            verifyMarkerFile(f).delete()
        }

        /**
         * True when [f] is the pinned asset. A valid marker skips hashing. A missing or stale marker hashes once
         * (existing installs have no marker yet) and stores the result. A mismatch forgets the marker and returns false.
         */
        fun verified(asset: Asset, f: File, hasher: (File) -> String = { sha256(it) }): Boolean {
            if (!asset.complete(f)) {
                forgetVerified(f)
                return false
            }
            if (markerValid(asset, f)) return true
            val got = hasher(f)
            if (got != asset.expectedSha256(f)) {
                forgetVerified(f)
                return false
            }
            rememberVerified(asset, f)
            return true
        }

        /**
         * [current] when SHA-256 verified, else the first existing kept older version, else [current] (not ready).
         * A same-size file that fails the hash is not trusted over a kept older version.
         */
        fun pickUsable(asset: Asset, current: File, previous: List<File>): File =
            if (verified(asset, current)) current else previous.firstOrNull { it.exists() } ?: current

        /** Whether [free] bytes leave room to download [need] more and still keep [UPGRADE_MARGIN_BYTES] spare. */
        fun hasRoomFor(need: Long, free: Long): Boolean = need <= 0 || free - need >= UPGRADE_MARGIN_BYTES
        /** One download per model at a time across the app (background upgrade and the download buttons). */
        private val locks = java.util.concurrent.ConcurrentHashMap<Model, Any>()
        private fun lockFor(m: Model): Any = locks.getOrPut(m) { Any() }
        private const val KEY_MODEL = "lab_model"
        private const val KEY_CLEANUP = "cleanup"
        private const val KEY_SHERPA = "speech_sherpa"
        private const val KEY_STREAMING = "speech_streaming"
        /** Tries per file before a download fails (see [withRetry]). */
        const val DOWNLOAD_TRIES = 3
        /** Wait before try [attempt] + 1: 2 s, then 6 s. */
        fun retryDelayMs(attempt: Int): Long = if (attempt <= 1) 2_000L else 6_000L
        /** sherpa-onnx's Nemotron streaming exports (k2-fsa), pinned to their Apr 25, 2026 commits. */
        private const val NEMOTRON_560_REPO =
            "https://huggingface.co/csukuangfj2/sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25/resolve/52056fdc070914a48dcd68b31b44d6a6f5b85902"
        private const val NEMOTRON_160_REPO =
            "https://huggingface.co/csukuangfj2/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25/resolve/237e551abd7a411ef92d3595454d9f6ab5fe7d6c"

        /** One chunk size's files: its own encoder; decoder, joiner and tokens are the same bytes in every export. */
        private fun nemotron(repo: String, encoderSha: String) = listOf(
            Asset("encoder.int8.onnx", "$repo/encoder.int8.onnx", 652_916_849, encoderSha),
            Asset("decoder.int8.onnx", "$repo/decoder.int8.onnx", 7_257_753, "0be9702c2f427a2b6bb241d298e0d3836a558de1f5b9fd3018f1cce6e2b3fa98"),
            Asset("joiner.int8.onnx", "$repo/joiner.int8.onnx", 1_735_862, "a35eac38a22ebceb04d230ed7afe0d68f446ba6914a036b97f14fece95967e23"),
            Asset("tokens.txt", "$repo/tokens.txt", 8_952, "dc0b4584ab2e4ddbf888425c076c61b736e7356a015250db7d307e6f1a8188ff"),
        )
        private const val OFF = "OFF"
        /** Pinned to a commit: the repo's main was re-uploaded on Nov 6, 2026 with different files, which broke the sizes and hashes below. */
        private const val PARAKEET_REPO =
            "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/1ab9323565ddb038682214b292f588070a538ce2"
        private const val LFM3_AUDIO_REPO =
            "https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/main"

        private fun hf(name: String, bytes: Long, sha: String, patchedBytes: Long = -1) =
            Asset(name, "$PARAKEET_REPO/$name", bytes, sha, patchedBytes)

        @Volatile private var retriever: dev.offlineflow.cleanup.NameRetriever? = null

        /** The bundled names retriever (assets/retriever), loaded once per process; throws when the asset can't be read. */
        fun nameRetriever(context: Context): dev.offlineflow.cleanup.NameRetriever = retriever ?: synchronized(this) {
            retriever ?: context.applicationContext.assets.open(dev.offlineflow.cleanup.NameRetriever.ASSET)
                .use { dev.offlineflow.cleanup.NameRetriever.load(it) }.also { retriever = it }
        }

        fun sha256(f: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            f.inputStream().use { input ->
                val buf = ByteArray(1 shl 20)
                while (true) { val n = input.read(buf); if (n < 0) break; md.update(buf, 0, n) }
            }
            return md.digest().joinToString("") { "%02x".format(it) }
        }
    }
}
