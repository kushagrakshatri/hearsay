package dev.offlineflow.cleanup

/**
 * In-memory last-known on-screen names for one focused field / window. Names never leave the
 * process and are dropped when the screen key changes, so a chat's names cannot leak into email
 * or into another chat in the same app window.
 */
class ScreenNameCache {
    @Volatile private var key: String? = null
    @Volatile private var names: List<String> = emptyList()

    @Synchronized fun put(screenKey: String, screenNames: List<String>) {
        key = screenKey
        names = screenNames.toList()
    }

    /** Cached names for [screenKey], or empty when the key is missing or belongs to another screen. */
    @Synchronized fun get(screenKey: String?): List<String> {
        if (screenKey.isNullOrEmpty() || screenKey != key) return emptyList()
        return names
    }

    @Synchronized fun clear() {
        key = null
        names = emptyList()
    }

    companion object {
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

        /**
         * Whether the floating mic should walk the screen again. An unchanged key is not enough:
         * a new message or a scroll can reveal names the header sample never saw.
         */
        fun shouldPrefetch(
            cachedKey: String?,
            currentKey: String,
            cachedNamesEmpty: Boolean,
            contentChanged: Boolean,
        ): Boolean = contentChanged || cachedKey != currentKey || cachedNamesEmpty
    }
}
