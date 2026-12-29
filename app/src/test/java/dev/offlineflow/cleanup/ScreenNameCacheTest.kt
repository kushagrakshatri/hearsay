package dev.offlineflow.cleanup

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ScreenNameCacheTest {
    @Test fun returnsNamesOnlyForTheSameScreenKey() {
        val cache = ScreenNameCache()
        cache.put("chat|1", listOf("Hark", "Mugdha"))
        assertEquals(listOf("Hark", "Mugdha"), cache.get("chat|1"))
        assertTrue(cache.get("mail|1").isEmpty())
        assertTrue(cache.get("chat|2").isEmpty())
        assertTrue(cache.get(null).isEmpty())
    }

    @Test fun replacingTheScreenDropsThePreviousNames() {
        val cache = ScreenNameCache()
        cache.put("chat|1", listOf("Hark"))
        cache.put("mail|9", listOf("Priya"))
        assertTrue(cache.get("chat|1").isEmpty())
        assertEquals(listOf("Priya"), cache.get("mail|9"))
    }

    @Test fun sameAppWindowDoesNotReuseAnotherChatsNames() {
        val chatA = ScreenNameCache.screenKey("com.chat", 7, "Hark", "Hark", "Hark|Online")
        val chatB = ScreenNameCache.screenKey("com.chat", 7, "Mugdha", "Mugdha", "Mugdha|Online")
        val cache = ScreenNameCache()
        cache.put(chatA, listOf("Hark", "BotArk"))
        assertEquals(listOf("Hark", "BotArk"), cache.get(chatA))
        assertTrue(cache.get(chatB).isEmpty())
        cache.put(chatB, listOf("Mugdha"))
        assertEquals(listOf("Mugdha"), cache.get(chatB))
        assertTrue(cache.get(chatA).isEmpty())
    }

    @Test fun headerChangeInTheSameWindowIsADifferentScreen() {
        val before = ScreenNameCache.screenKey("com.chat", 7, "Chat", null, "Hark")
        val after = ScreenNameCache.screenKey("com.chat", 7, "Chat", null, "Mugdha")
        val cache = ScreenNameCache()
        cache.put(before, listOf("Hark"))
        assertTrue(cache.get(after).isEmpty())
    }

    @Test fun contentChangeRefreshesEvenWhenTheScreenKeyIsUnchanged() {
        val key = ScreenNameCache.screenKey("com.chat", 7, "Hark", "Hark", "Hark|Online")
        assertTrue(ScreenNameCache.shouldPrefetch(key, key, cachedNamesEmpty = false, contentChanged = true))
        assertTrue(!ScreenNameCache.shouldPrefetch(key, key, cachedNamesEmpty = false, contentChanged = false))
    }
}
