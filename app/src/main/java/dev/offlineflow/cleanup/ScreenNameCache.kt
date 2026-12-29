package dev.offlineflow.cleanup

/**
 * In-memory last-known on-screen names for one focused field / window. Names never leave the
 * process and are dropped when the screen key changes, so a chat's names cannot leak into email
 * or into another chat in the same app window. Entries, including an empty read, expire after
 * [TTL_MS] so a stale fallback is not reused. There is no polling loop: an expired entry is
 * walked again only on the next ordinary check.
 */
class ScreenNameCache(
    private val ttlMs: Long = TTL_MS,
) {
    @Volatile private var key: String? = null
    @Volatile private var names: List<String> = emptyList()
    @Volatile private var storedAtMs: Long = 0L
    @Volatile private var hasEntry: Boolean = false
    @Volatile private var inFlightKey: String? = null

    @Synchronized fun put(screenKey: String, screenNames: List<String>, nowMs: Long) {
        key = screenKey
        names = screenNames.toList()
        storedAtMs = nowMs
        hasEntry = true
    }

    /**
     * Cached names for [screenKey] while the entry is still fresh. Empty when the key is missing,
     * belongs to another screen, or the entry has expired. An unexpired empty read also returns
     * empty, and [hasFresh] is what tells that case apart from a miss.
     */
    @Synchronized fun get(screenKey: String?, nowMs: Long): List<String> {
        if (!freshLocked(screenKey, nowMs)) return emptyList()
        return names
    }

    /** True when [screenKey] has an unexpired entry, including a remembered empty read. */
    @Synchronized fun hasFresh(screenKey: String?, nowMs: Long): Boolean = freshLocked(screenKey, nowMs)

    /**
     * Start a prefetch for [screenKey] unless that screen already has a fresh entry or a walk
     * for the same key is already running. A different screen may start; the older walk is ignored
     * when it finishes.
     */
    @Synchronized fun tryBeginPrefetch(screenKey: String, nowMs: Long): Boolean {
        if (screenKey.isEmpty()) return false
        if (inFlightKey == screenKey) return false
        if (freshLocked(screenKey, nowMs)) return false
        inFlightKey = screenKey
        return true
    }

    /** Store the walk result only if this key is still the in-flight prefetch. */
    @Synchronized fun finishPrefetch(screenKey: String, screenNames: List<String>, nowMs: Long) {
        if (inFlightKey != screenKey) return
        inFlightKey = null
        put(screenKey, screenNames, nowMs)
    }

    @Synchronized fun clear() {
        key = null
        names = emptyList()
        storedAtMs = 0L
        hasEntry = false
        inFlightKey = null
    }

    private fun freshLocked(screenKey: String?, nowMs: Long): Boolean {
        if (screenKey.isNullOrEmpty() || !hasEntry || screenKey != key) return false
        return nowMs - storedAtMs < ttlMs
    }

    companion object {
        /** How long a cached screen-name read, including an empty one, may be reused as a fallback. */
        const val TTL_MS = 3_000L

        /**
         * Cache key for one visible screen. [packageName] and [windowId] alone are not enough:
         * two chats in the same app window share those, so the window title, pane title, and a
         * short header sample are included. Blank parts are kept as empty slots so a missing
         * title cannot collapse two different headers into the same key.
         */
        fun screenKey(
            packageName: String?,
            windowId: Int,
            windowTitle: String? = null,
            paneTitle: String? = null,
            header: String? = null,
        ): String = listOf(
            packageName.orEmpty(),
            windowId.toString(),
            windowTitle.orEmpty().trim(),
            paneTitle.orEmpty().trim(),
            header.orEmpty().trim(),
        ).joinToString("|")
    }
}
