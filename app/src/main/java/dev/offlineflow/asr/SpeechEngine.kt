package dev.offlineflow.asr

/** Pluggable speech-to-text engine. Input is 16 kHz mono float PCM in [-1, 1]. */
interface SpeechEngine : AutoCloseable {
    fun transcribe(samples: FloatArray, prompt: String? = null): String

    /**
     * The text plus what the recognizer saw: tokens with their encoder frames, words with frame spans, and the
     * encoder's layer-11 states when [layer11] asks for them and the model has them. Null when the engine can't
     * say more than the text (Whisper, Parakeet on sherpa-onnx); then use [transcribe].
     */
    fun transcribeDetailed(samples: FloatArray, layer11: Layer11Request? = null): SpeechResult? = null

    /**
     * Runs a short silent clip through the model when it has been idle, so the first real run doesn't pay for
     * memory the phone packed away or a cold CPU. Called at mic press, on the speech thread. Default: nothing.
     */
    fun warmUp() {}

    /** Where the last transcription's time went, and the last warm-up; null when the engine can't say. */
    val lastSplit: SpeechSplit? get() = null
    fun takeWarm(): SpeechWarm? = null

    /** Which runtime ran the last transcription, in plain words for Settings ("own engine", "sherpa ..."); null = n/a. */
    val backend: String? get() = null

    /** Threads, pinned cores and encoder execution provider, for testing telemetry; null when the engine can't say. */
    val setup: SpeechSetup? get() = null
}

/** How the speech engine was set up: threads, cores it is pinned to (empty: none), whether pinning took, encoder EP. */
data class SpeechSetup(val threads: Int, val cores: List<Int>, val pinned: Boolean?, val ep: String)

/** Which layer-11 rows to hand back: the last [tailFrames] frames, and/or each word's frames plus 2 after. */
data class Layer11Request(val tailFrames: Int = 0, val wordSpans: Boolean = false)

/** One word and the encoder frames (80 ms each) of its first and last token. */
data class WordSpan(val word: String, val firstFrame: Int, val lastFrame: Int)

class SpeechResult(
    val text: String,
    /** Token ids (blank excluded), the encoder frame each was emitted at, and its TDT duration index. */
    val tokens: IntArray,
    val tokenFrames: IntArray,
    val durations: IntArray,
    val words: List<WordSpan>,
    /** Encoder frames in the piece (80 ms each). */
    val frames: Int,
    /** Layer-11 rows for the last frames, row-major × [LAYER11_DIM], starting at frame [layer11TailFrom]; null if not asked or not available. */
    val layer11Tail: FloatArray? = null,
    val layer11TailFrom: Int = 0,
    /** Per word in [words]: rows [firstFrame, lastFrame + 2] × [LAYER11_DIM] (clipped to the piece); null if not asked or not available. */
    val layer11Words: List<FloatArray>? = null,
    /** Where the time went, in ms: features, encoder, decoder loop. */
    val fbankMs: Float = 0f,
    val encoderMs: Float = 0f,
    val decodeMs: Float = 0f,
) {
    companion object { const val LAYER11_DIM = 1024 }
}

/** One transcription's time in ms (features, encoder, decoder loop) and how long the engine sat idle before it. */
data class SpeechSplit(val fbankMs: Long, val encoderMs: Long, val decodeMs: Long, val idleMs: Long, val audioMs: Long)

/** A warm-up at mic press: how long it took and how long the engine had been idle before it. */
data class SpeechWarm(val ms: Long, val idleMs: Long)
