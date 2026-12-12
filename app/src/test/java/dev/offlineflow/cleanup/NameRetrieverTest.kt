package dev.offlineflow.cleanup

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Parity with the trained retriever: retriever_parity.tsv holds retriever.py's (torch) score for every candidate of 21
 * transcripts (14 held-out names-test dictations with 40-entry pools, 7 hand-written edge cases) and the list it shows
 * (top 4, score >= 0.45). Written by tools/retriever/make_app_retriever.py, which also checked the same weights against the
 * ONNX export and run 4's evaluated lists.
 */
class NameRetrieverTest {
    private val retriever: NameRetriever by lazy {
        val f = listOf("src/main/assets", "app/src/main/assets").map { File(it, NameRetriever.ASSET) }.first { it.exists() }
        f.inputStream().use { NameRetriever.load(it) }
    }

    private data class Case(val transcript: String, val entries: List<String>, val scores: List<Double>, val shown: List<String>)

    private fun cases(): List<Case> {
        val lines = checkNotNull(javaClass.getResourceAsStream("/retriever_parity.tsv")).bufferedReader(Charsets.UTF_8).readLines()
        val out = ArrayList<Case>()
        var t: String? = null; val e = ArrayList<String>(); val s = ArrayList<Double>()
        for (l in lines) {
            if (l.startsWith("#") || l.isEmpty()) continue
            val p = l.split('\t')
            when (p[0]) {
                "T" -> { t = l.substring(2).replace("\\t", "\t").replace("\\n", "\n"); e.clear(); s.clear() }
                "E" -> { e += p[1]; s += p[2].toDouble() }
                "G" -> out += Case(t!!, e.toList(), s.toList(), p.getOrElse(1) { "" }.split(';').filter { it.isNotEmpty() })
            }
        }
        return out
    }

    @Test fun scoresMatchTorch() {
        val cs = cases()
        assertEquals(21, cs.size)
        var worst = 0.0
        for (c in cs) {
            val got = retriever.scores(c.transcript, c.entries)
            for (i in c.entries.indices) worst = maxOf(worst, Math.abs(got[i] - c.scores[i]))
        }
        assertTrue("max score difference $worst", worst < 2e-4)
    }

    @Test fun shownListsMatchTorch() {
        for (c in cases()) assertEquals(c.transcript, c.shown, retriever.pick(c.transcript, c.entries))
    }

    @Test fun featurizationMatchesRetrieverPy() {
        // norm_tokens: whitespace split (incl. no-break space), lowercase, ’ as ', a-z0-9 only.
        assertEquals(listOf("im", "at", "5th", "main", "zo"), NameRetriever.normTokens("I\u2019m  at 5th &\u00a0Main, Zoë"))
        assertEquals(emptyList<String>(), NameRetriever.normTokens(" , \t "))
        // enc_chars: 0 pad, 1 unknown, ' ' = 2, 'a' = 3, ''' = 39 (’ too), '+' = 43.
        assertEquals(listOf(3, 2, 39, 39, 43, 1), NameRetriever.encChars("A \u2019'+é").toList())
        assertEquals(listOf(1), NameRetriever.encChars("\uD83D\uDE00").toList()) // one code point, one id
    }

    @Test fun userTurnIsTheTrainedFormat() {
        // build_sft.py user_text: f"Relevant vocabulary: {'; '.join(vocab)}\n\n{inp}" if vocab else inp
        assertEquals("Relevant vocabulary: Kushagra; RunPod\n\nping cash agra", LlmCleaner.userTurn(listOf("Kushagra", "RunPod"), "ping cash agra"))
        assertEquals("ping cash agra", LlmCleaner.userTurn(emptyList(), "ping cash agra"))
    }
}
