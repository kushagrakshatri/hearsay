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
}
