package dev.offlineflow.cleanup

/**
 * In-memory last-known on-screen names for one focused field / window. Names never leave the
 * process and are dropped when the screen key changes, so a chat's names cannot leak into email.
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
}
