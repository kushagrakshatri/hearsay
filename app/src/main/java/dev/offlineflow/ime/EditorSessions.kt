package dev.offlineflow.ime

/**
 * Which text box the keyboard is serving, so work started for one is never finished in another. A dictation
 * keeps the [Session] it started in, and reaches a box only through [Session.connection].
 *
 * [live] is the keyboard's current input connection.
 */
class EditorSessions<C : Any>(private val live: () -> C?) {
    inner class Session(
        /** Home's practice box: on-device only, and nothing is recorded, logged or learned. */
        val practice: Boolean,
        internal val box: Any?,
    ) {
        val here: Boolean get() = this === current

        /** The connection to this session's box, or null once the keyboard has moved on. */
        fun connection(): C? = if (here) live() else null
    }

    var current: Session = Session(false, null)
        private set

    /**
     * The keyboard started on a box described by [box]. An app restarting the same box (after changing its text,
     * say) keeps the session; anything else is a new one, returning true. Android also says "restarting" when
     * focus moves between two boxes, so that alone isn't enough.
     */
    fun start(box: Any?, practice: Boolean, restarting: Boolean): Boolean {
        if (restarting && box == current.box && practice == current.practice) return false
        current = Session(practice, box)
        return true
    }

    /** The keyboard stopped serving the box. */
    fun end() {
        current = Session(false, null)
    }
}
