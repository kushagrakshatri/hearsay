package dev.offlineflow.cleanup

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ScreenNameCacheTest {
    @Test fun returnsNamesOnlyForTheSameScreenKey() {
        val cache = ScreenNameCache()
        cache.put("chat|1", listOf("Hark", "Mugdha"), nowMs = 1_000)
        assertEquals(listOf("Hark", "Mugdha"), cache.get("chat|1", nowMs = 1_000))
        assertTrue(cache.get("mail|1", nowMs = 1_000).isEmpty())
        assertTrue(cache.get("chat|2", nowMs = 1_000).isEmpty())
        assertTrue(cache.get(null, nowMs = 1_000).isEmpty())
    }

    @Test fun replacingTheScreenDropsThePreviousNames() {
        val cache = ScreenNameCache()
        cache.put("chat|1", listOf("Hark"), nowMs = 1_000)
        cache.put("mail|9", listOf("Priya"), nowMs = 1_100)
        assertTrue(cache.get("chat|1", nowMs = 1_100).isEmpty())
        assertEquals(listOf("Priya"), cache.get("mail|9", nowMs = 1_100))
    }

    @Test fun sameAppWindowDoesNotReuseAnotherChatsNames() {
        val chatA = ScreenNameCache.screenKey("com.chat", 7, "Hark", "Hark", "Hark|Online")
        val chatB = ScreenNameCache.screenKey("com.chat", 7, "Mugdha", "Mugdha", "Mugdha|Online")
        val cache = ScreenNameCache()
        cache.put(chatA, listOf("Hark", "BotArk"), nowMs = 1_000)
        assertEquals(listOf("Hark", "BotArk"), cache.get(chatA, nowMs = 1_000))
        assertTrue(cache.get(chatB, nowMs = 1_000).isEmpty())
        cache.put(chatB, listOf("Mugdha"), nowMs = 1_100)
        assertEquals(listOf("Mugdha"), cache.get(chatB, nowMs = 1_100))
        assertTrue(cache.get(chatA, nowMs = 1_100).isEmpty())
    }

    @Test fun headerChangeInTheSameWindowIsADifferentScreen() {
        val before = ScreenNameCache.screenKey("com.chat", 7, "Chat", null, "Hark")
        val after = ScreenNameCache.screenKey("com.chat", 7, "Chat", null, "Mugdha")
        val cache = ScreenNameCache()
        cache.put(before, listOf("Hark"), nowMs = 1_000)
        assertTrue(cache.get(after, nowMs = 1_000).isEmpty())
    }

    @Test fun expiredNamesAreNotUsedAsAFallback() {
        val cache = ScreenNameCache(ttlMs = 3_000)
        cache.put("chat|1", listOf("Hark"), nowMs = 1_000)
        assertEquals(listOf("Hark"), cache.get("chat|1", nowMs = 3_999))
        assertTrue(cache.get("chat|1", nowMs = 4_000).isEmpty())
        assertFalse(cache.hasFresh("chat|1", nowMs = 4_000))
    }

    @Test fun emptyReadIsRememberedUntilTheTtlExpires() {
        val cache = ScreenNameCache(ttlMs = 3_000)
        cache.put("chat|1", emptyList(), nowMs = 1_000)
        assertTrue(cache.hasFresh("chat|1", nowMs = 2_000))
        assertFalse(cache.tryBeginPrefetch("chat|1", nowMs = 2_000))
        assertTrue(cache.tryBeginPrefetch("chat|1", nowMs = 4_000))
    }

    @Test fun expiredEntryIsPrefetchedAgainAndADuplicateWalkIsSkipped() {
        val cache = ScreenNameCache(ttlMs = 3_000)
        cache.put("chat|1", listOf("Hark"), nowMs = 1_000)
        assertFalse(cache.tryBeginPrefetch("chat|1", nowMs = 2_000))
        assertTrue(cache.tryBeginPrefetch("chat|1", nowMs = 4_000))
        assertFalse(cache.tryBeginPrefetch("chat|1", nowMs = 4_100))
        cache.finishPrefetch("chat|1", listOf("Mugdha"), nowMs = 4_200)
        assertEquals(listOf("Mugdha"), cache.get("chat|1", nowMs = 4_200))
    }

    @Test fun aLateWalkForThePreviousScreenIsIgnored() {
        val cache = ScreenNameCache()
        assertTrue(cache.tryBeginPrefetch("chat|1", nowMs = 1_000))
        assertTrue(cache.tryBeginPrefetch("chat|2", nowMs = 1_050))
        cache.finishPrefetch("chat|1", listOf("Hark"), nowMs = 1_100)
        assertTrue(cache.get("chat|1", nowMs = 1_100).isEmpty())
        cache.finishPrefetch("chat|2", listOf("Mugdha"), nowMs = 1_200)
        assertEquals(listOf("Mugdha"), cache.get("chat|2", nowMs = 1_200))
    }
}
