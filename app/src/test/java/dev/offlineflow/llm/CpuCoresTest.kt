package dev.offlineflow.llm

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.File
import java.nio.file.Files

class CpuCoresTest {
    // Tensor G4 (Pixel 9 Pro XL): cpu0-3 A520 1.95 GHz, cpu4-6 A720 2.6 GHz, cpu7 X4 3.1 GHz.
    private val g4 = (0..3).associateWith { 1950000L } + (4..6).associateWith { 2600000L } + mapOf(7 to 3105600L)

    @Test fun tensorG4SplitsTheFourBigCoresDisjointly() {
        val p = CpuCores.split(g4)!!
        assertEquals(listOf(7, 6), p.speech)
        assertEquals(listOf(5, 4), p.cleanup)
    }

    @Test fun sixBigCoresGiveThreeEach() {
        val sd = (0..1).associateWith { 2270000L } + (2..4).associateWith { 3150000L } + (5..6).associateWith { 2960000L } + mapOf(7 to 3300000L)
        val p = CpuCores.split(sd)!!
        assertEquals(listOf(7, 4, 3), p.speech)
        assertEquals(listOf(2, 6, 5), p.cleanup)
    }

    @Test fun noSplitWhenAllCoresAreTheSameOrTooFew() {
        assertNull(CpuCores.split((0..7).associateWith { 2000000L }))
        assertNull(CpuCores.split(mapOf(0 to 1L, 1 to 2L)))
        assertNull(CpuCores.split((0..6).associateWith { 1000L } + mapOf(7 to 3000L)))
    }

    @Test fun readsSysfs() {
        val root = Files.createTempDirectory("cpu").toFile()
        g4.forEach { (cpu, khz) -> File(root, "cpu$cpu/cpufreq").apply { mkdirs() }.resolve("cpuinfo_max_freq").writeText("$khz\n") }
        File(root, "cpufreq").mkdirs() // not a core
        assertEquals(g4, CpuCores.maxFreqs(root))
    }

    @Test fun allBigReturnsAllFourBigCoresOnTensorG4() {
        assertEquals(listOf(7, 6, 5, 4), CpuCores.allBig(g4))
    }

    @Test fun allBigCapsAtTopFourOnSixBigCoreSnapdragon() {
        val sd = (0..1).associateWith { 2270000L } + (2..4).associateWith { 3150000L } + (5..6).associateWith { 2960000L } + mapOf(7 to 3300000L)
        assertEquals(listOf(7, 4, 3, 2), CpuCores.allBig(sd))
        assertEquals(listOf(7, 4, 3, 2, 6, 5), CpuCores.allBig(sd, maxCores = 6))
    }

    @Test fun allBigReturnsEmptyOnUniformEmulatorOrSmallCoreCounts() {
        assertEquals(emptyList<Int>(), CpuCores.allBig((0..7).associateWith { 2000000L }))
        assertEquals(emptyList<Int>(), CpuCores.allBig(emptyMap()))
        assertEquals(emptyList<Int>(), CpuCores.allBig(mapOf(0 to 2000000L)))
        assertEquals(listOf(1), CpuCores.allBig(mapOf(0 to 1000000L, 1 to 2000000L)))
        assertEquals(listOf(2, 1), CpuCores.allBig(mapOf(0 to 1000000L, 1 to 2000000L, 2 to 3000000L)))
        assertEquals(emptyList<Int>(), CpuCores.allBig(g4, maxCores = 0))
    }
}
