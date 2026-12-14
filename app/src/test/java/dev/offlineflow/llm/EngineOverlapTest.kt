package dev.offlineflow.llm

import org.junit.Assert.assertEquals
import org.junit.Test
import java.util.concurrent.CountDownLatch
import kotlin.concurrent.thread

class EngineOverlapTest {
    @Test fun aloneAndConcurrentCallsAreTalliedApart() {
        EngineOverlap.reset()
        EngineOverlap.run(EngineOverlap.Engine.SPEECH, audioMs = 1000) { Thread.sleep(20) }
        val inside = CountDownLatch(1)
        val release = CountDownLatch(1)
        val t = thread { EngineOverlap.run(EngineOverlap.Engine.CLEANUP) { inside.countDown(); release.await() } }
        inside.await()
        EngineOverlap.run(EngineOverlap.Engine.SPEECH, audioMs = 500) { Thread.sleep(5) }
        release.countDown(); t.join()
        // Warm-ups only mark busy.
        EngineOverlap.run(EngineOverlap.Engine.SPEECH, record = false) {}
        val m = EngineOverlap.take()
        assertEquals(1, m["speech_alone_n"])
        assertEquals(1, m["speech_concurrent_n"])
        assertEquals(1, m["cleanup_concurrent_n"])
        assertEquals(0, m["cleanup_alone_n"])
        assertEquals(0, EngineOverlap.take()["speech_alone_n"])
    }
}
