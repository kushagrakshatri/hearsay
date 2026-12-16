package dev.offlineflow.asr

import android.util.Log
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineRecognizer
import com.k2fsa.sherpa.onnx.OnlineRecognizerConfig
import com.k2fsa.sherpa.onnx.OnlineStream
import com.k2fsa.sherpa.onnx.OnlineTransducerModelConfig
import dev.offlineflow.core.StreamDecoder
import dev.offlineflow.llm.EngineOverlap
import java.io.File

/**
 * NVIDIA Nemotron Speech Streaming 0.6B (int8), cache-aware FastConformer RNN-T, on sherpa-onnx's streaming recognizer
 * from the same AAR (test-104, Settings → Testing → Speech engine). sherpa-onnx detects the NeMo cache-aware export from
 * its metadata and keeps the encoder caches (cache_last_channel / cache_last_time / their lengths, the pre-encode mel
 * cache) and the RNN-T decoder state in each [OnlineStream], so one stream per dictation carries them across chunks.
 * Each `decode` runs one encoder chunk ([chunkMs] of new audio) plus greedy RNN-T on its frames. The model emits
 * punctuation and capitals itself; the text goes to cleanup as it is.
 *
 * Not pinned to cores (sherpa's thread pool can't be pinned from here): the test logs say so (speech_pinned false).
 */
class NemotronStreaming private constructor(
    private val recognizer: OnlineRecognizer,
    val chunkMs: Int,
    val threads: Int,
    private val hotwordsEncoder: BpeHotwords,
    private val beamHotwords: Boolean,
) : AutoCloseable {

    /** For the "Last dictation" line and the test logs. */
    val label: String get() = "nemotron streaming $chunkMs ms"
    val setup: SpeechSetup get() = SpeechSetup(
        threads, emptyList(), false,
        if (beamHotwords) "cpu (sherpa streaming + hotwords)" else "cpu (sherpa streaming)",
    )

    /** Elapsed ms when a stream last ran; 0 = never. */
    @Volatile private var lastRunEnd = 0L

    /**
     * A new stream for one dictation, optionally biased toward [hotwords] (dictionary + on-screen names).
     * Speech thread only (as are all its calls).
     */
    fun begin(hotwords: List<String> = emptyList()): StreamDecoder {
        val hw = if (beamHotwords && hotwords.isNotEmpty()) hotwordsEncoder.format(hotwords) else ""
        val stream = if (hw.isNotEmpty()) {
            runCatching { recognizer.createStream(hw) }.getOrElse {
                Log.w(TAG, "per-stream hotwords failed; using plain stream", it)
                recognizer.createStream()
            }
        } else {
            recognizer.createStream()
        }
        return Session(stream)
    }

    /** Runs a short silent clip through a throwaway stream when idle, so the first real chunk doesn't run cold. */
    fun warmUp(): Long {
        val began = android.os.SystemClock.elapsedRealtime()
        if (lastRunEnd != 0L && began - lastRunEnd < WARM_AFTER_IDLE_MS) return 0
        val s = recognizer.createStream()
        try {
            EngineOverlap.run(EngineOverlap.Engine.SPEECH, record = false) {
                s.acceptWaveform(FloatArray(SAMPLE_RATE * (chunkMs + 400) / 1000), SAMPLE_RATE)
                while (recognizer.isReady(s)) recognizer.decode(s)
            }
        } finally { s.release() }
        lastRunEnd = android.os.SystemClock.elapsedRealtime()
        return lastRunEnd - began
    }

    private inner class Session(private val stream: OnlineStream) : StreamDecoder {
        override fun accept(samples: FloatArray) = stream.acceptWaveform(samples, SAMPLE_RATE)

        override fun decodeReady(): LongArray {
            var out = LongArray(0)
            while (recognizer.isReady(stream)) {
                val t0 = System.nanoTime()
                EngineOverlap.run(EngineOverlap.Engine.SPEECH, chunkMs.toLong()) { recognizer.decode(stream) }
                out += (System.nanoTime() - t0) / 1_000_000
            }
            if (out.isNotEmpty()) lastRunEnd = android.os.SystemClock.elapsedRealtime()
            return out
        }

        override fun finishInput() {
            // Silence after the last word so its chunk (and the encoder's look-ahead) has audio to run on.
            stream.acceptWaveform(FloatArray(SAMPLE_RATE * tailPadMs(chunkMs) / 1000), SAMPLE_RATE)
            stream.inputFinished()
        }

        override fun text(): String = recognizer.getResult(stream).text.trim()

        override fun close() = stream.release()
    }

    override fun close() = recognizer.release()

    companion object {
        private const val TAG = "HearsayNemotron"
        private const val SAMPLE_RATE = 16_000
        private const val WARM_AFTER_IDLE_MS = 20_000L

        /** Silence appended at release: one chunk plus 300 ms, so the last partial chunk and its right context run. */
        fun tailPadMs(chunkMs: Int): Int = chunkMs + 300

        /** Loads the export in [dir] (encoder/decoder/joiner int8 + tokens). Slow (seconds); speech thread. */
        fun load(dir: File, chunkMs: Int): NemotronStreaming {
            fun path(name: String) = File(dir, name).also { require(it.exists()) { "Model file missing: ${it.name}" } }.absolutePath
            val cores = dev.offlineflow.llm.CpuCores.current()?.speech
            val threads = cores?.size?.takeIf { it > 0 } ?: dev.offlineflow.llm.CpuCores.defaultThreads()
            val tokensFile = File(dir, "tokens.txt").also { require(it.exists()) { "Model file missing: ${it.name}" } }
            val hotwordsEncoder = BpeHotwords.fromTokensFile(tokensFile)
            val modelConfig = OnlineModelConfig(
                transducer = OnlineTransducerModelConfig(
                    encoder = path("encoder.int8.onnx"),
                    decoder = path("decoder.int8.onnx"),
                    joiner = path("joiner.int8.onnx"),
                ),
                tokens = tokensFile.absolutePath,
                numThreads = threads,
            )
            fun makeConfig(beam: Boolean) = OnlineRecognizerConfig(
                // Feature size and normalisation come from the model's metadata; sherpa overrides what is set here.
                featConfig = FeatureConfig(sampleRate = SAMPLE_RATE),
                modelConfig = modelConfig,
                // One dictation is one utterance: no endpointing (it would reset the stream mid-dictation).
                enableEndpoint = false,
                decodingMethod = if (beam) "modified_beam_search" else "greedy_search",
                maxActivePaths = if (beam) 4 else 1,
                hotwordsScore = BpeHotwords.DEFAULT_SCORE,
            )
            val t0 = android.os.SystemClock.elapsedRealtime()
            var beam = true
            val rec = try {
                OnlineRecognizer(assetManager = null, config = makeConfig(beam = true))
            } catch (t: Throwable) {
                Log.w(TAG, "modified_beam_search init failed; falling back to greedy_search", t)
                beam = false
                OnlineRecognizer(assetManager = null, config = makeConfig(beam = false))
            }
            Log.i(TAG, "loaded $chunkMs ms export on $threads threads (beam=$beam) in ${android.os.SystemClock.elapsedRealtime() - t0} ms")
            return NemotronStreaming(rec, chunkMs, threads, hotwordsEncoder, beam)
        }
    }
}
