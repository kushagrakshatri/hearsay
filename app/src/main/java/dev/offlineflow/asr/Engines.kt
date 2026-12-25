package dev.offlineflow.asr

import dev.offlineflow.model.ModelManager

object Engines {
    /** Loads the engine for [model]. Slow (seconds); call off the main thread. */
    fun load(models: ModelManager, model: ModelManager.Model): SpeechEngine = when (model.engine) {
        ModelManager.Engine.WHISPER -> WhisperEngine.load(models.usableFile(model))
        ModelManager.Engine.PARAKEET -> ParakeetEngine.load(models.dir(model), useSherpa = models.speechOnSherpa)
        ModelManager.Engine.LFM3_AUDIO -> Lfm3SpeechEngine.load(
            models.usableFile(model, model.assets[0]), models.usableFile(model, model.assets[1]),
        )
        ModelManager.Engine.LLAMA, ModelManager.Engine.LITERT -> error("${model.name} is a cleanup model, not a speech model")
        // Streaming models load through NemotronStreaming (Brain.streamEngine), never as the dictation's whole-pass engine.
        ModelManager.Engine.NEMOTRON -> error("${model.name} is a streaming model; load it with NemotronStreaming")
    }
}
