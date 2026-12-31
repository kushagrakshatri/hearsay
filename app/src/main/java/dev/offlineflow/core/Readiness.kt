package dev.offlineflow.core

/** Home's status pill: whether something can dictate right now. */
enum class Readiness {
    /** The microphone, the voice model, or both a keyboard and the floating mic are missing. */
    SETUP,
    /** Set up, but nothing is active: another keyboard is selected and the floating mic is off. */
    PAUSED,
    READY;

    companion object {
        fun of(
            mic: Boolean, speech: Boolean, keyboardEnabled: Boolean, keyboardSelected: Boolean,
            floatingService: Boolean, floatingOn: Boolean,
        ): Readiness = when {
            !mic || !speech || !(keyboardEnabled || floatingService) -> SETUP
            keyboardSelected || floatingService && floatingOn -> READY
            else -> PAUSED
        }
    }
}
