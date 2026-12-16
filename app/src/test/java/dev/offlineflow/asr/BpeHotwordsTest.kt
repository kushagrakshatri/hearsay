package dev.offlineflow.asr

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.File

class BpeHotwordsTest {
    private val hw = BpeHotwords(
        setOf(
            "▁W", "is", "pr", "▁Flow", "▁Gemini", "▁4", "▁Ne", "on",
            "▁Her", "mes", "▁split", "wise", "▁h", "ak", "one",
        )
    )

    @Test
    fun tokenizesMultiWordPhrasesWithExactCaseAndLowercaseFallback() {
        assertEquals(listOf("▁W", "is", "pr", "▁Flow"), hw.tokenize("Wispr Flow"))
        assertEquals(listOf("▁Gemini", "▁4", "▁Ne", "on"), hw.tokenize("Gemini 4 Neon"))
        // "Splitwise" has no "▁Split" in vocab, so it falls back to lowercase "▁split" + "wise".
        assertEquals(listOf("▁split", "wise"), hw.tokenize("Splitwise"))
        // Unrepresentable characters return null cleanly.
        assertNull(hw.tokenize("Zyxwv"))
    }

    @Test
    fun formatsDeduplicatedHotwordsWithScoreAndFiltersShortNoise() {
        val out = hw.format(
            listOf("a", "to", "Wispr Flow", "wispr flow", "Gemini 4 Neon", "Unknown", "Splitwise"),
            score = 1.5f,
        )
        assertEquals(
            "▁W is pr ▁Flow :1.5\n▁Gemini ▁4 ▁Ne on :1.5\n▁split wise :1.5",
            out,
        )
    }

    @Test
    fun loadsFromTokensFileSkippingSpecials() {
        val tmp = File.createTempFile("tokens", ".txt")
        try {
            tmp.writeText("<blk> 0\n<unk> 1\n▁Her 2\nmes 3\n")
            val loaded = BpeHotwords.fromTokensFile(tmp)
            assertEquals(listOf("▁Her", "mes"), loaded.tokenize("Hermes"))
            assertNull(loaded.tokenize("<blk>"))
        } finally {
            tmp.delete()
        }
    }
}
