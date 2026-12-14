package dev.offlineflow.llm

import java.io.File

/**
 * Splits the phone's big cores between speech recognition and the cleanup LLM, so the two never fight over a core
 * (test-102). Before, both asked for 4 threads with no pinning on chips like Tensor G4 (1 X4 + 3 A720 + 4 A520), and
 * a straggler thread on a little core stalled every sync point of the other model (audit Dec 14, §3.1).
 *
 * Big cores are every core faster than the slowest cluster (sysfs `cpuinfo_max_freq`). The fastest half goes to
 * speech (it is on the critical path at release), the rest to cleanup. Each engine then runs one thread per core it
 * owns and pins its native calls to them (sched_setaffinity in JNI; the kernel may refuse when the app's cpuset is
 * the little cores, and the call then runs unpinned, as before). No split when the cores can't be read, are all the
 * same speed (emulators), or there are fewer than 2 big cores: the old 4-thread, unpinned setup.
 */
object CpuCores {
    /** One engine's cores, fastest first. */
    data class Plan(val speech: List<Int>, val cleanup: List<Int>) {
        override fun toString() = "speech=${speech.joinToString(",")} cleanup=${cleanup.joinToString(",")}"
    }

    /** Settings → Testing switch (applies when the models load next). Off by default: a measured A/B (EngineOverlap). */
    @Volatile var enabled = false

    /** Max frequency (kHz) of each core sysfs lists; empty when unreadable. */
    fun maxFreqs(root: File = File("/sys/devices/system/cpu")): Map<Int, Long> {
        val dirs = root.listFiles { f -> f.isDirectory && Regex("cpu\\d+").matches(f.name) } ?: return emptyMap()
        return dirs.mapNotNull { d ->
            val f = File(d, "cpufreq/cpuinfo_max_freq")
            val khz = runCatching { f.readText().trim().toLong() }.getOrNull() ?: return@mapNotNull null
            d.name.removePrefix("cpu").toInt() to khz
        }.toMap()
    }

    /** The split for [freqs] (core → max kHz), or null when there is nothing sensible to split. Pure, for tests. */
    fun split(freqs: Map<Int, Long>, maxPerEngine: Int = 4): Plan? {
        if (freqs.size < 4) return null
        val slowest = freqs.values.min()
        val big = freqs.filterValues { it > slowest }.entries
            .sortedWith(compareByDescending<Map.Entry<Int, Long>> { it.value }.thenByDescending { it.key })
            .map { it.key }
        if (big.size < 2) return null
        val speech = big.take((big.size + 1) / 2).take(maxPerEngine)
        val cleanup = big.drop((big.size + 1) / 2).take(maxPerEngine)
        if (cleanup.isEmpty()) return null
        return Plan(speech, cleanup)
    }

    /** This phone's split, read once. */
    val detected: Plan? by lazy { runCatching { split(maxFreqs()) }.getOrNull() }

    /** The split to use now: null when the switch is off or there is none. */
    fun current(): Plan? = if (enabled) detected else null

    /** Thread count without a split: the old setup. */
    fun defaultThreads(): Int = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
}
