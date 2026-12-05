package dev.offlineflow.cleanup

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class OpenTailTest {
    @Test fun closedSentencesCommitAndTheLastStaysOpen() {
        val inputs = ArrayList<String>()
        val t = OpenTail { input, _ ->
            inputs += input
            when {
                input.endsWith("tomorrow") -> "We should meet at the cafe tomorrow"
                input.endsWith("and the") -> "We should meet at the cafe tomorrow morning. It opens at eight and the"
                input.endsWith("good") -> "It opens at eight, and the coffee is good"
                else -> null
            }
        }
        t.add(listOf("we should meet at the cafe tomorrow"))
        t.add(listOf("we should meet at the cafe tomorrow", "morning it opens at eight and the"))
        t.add(listOf("we should meet at the cafe tomorrow", "morning it opens at eight and the", "coffee is good"))
        // The committed sentence is never sent again; the open tail starts where the model's last sentence did.
        assertEquals("it opens at eight and the coffee is good", inputs.last())
        assertEquals("We should meet at the cafe tomorrow morning. It opens at eight, and the coffee is good.", t.text())
    }

    @Test fun wordsAgreedOnTwiceAreGivenToTheModel() {
        val starts = ArrayList<String>()
        val t = OpenTail { input, start ->
            starts += start
            when {
                input.endsWith("but") -> "I think the plan for the launch is solid, but"
                input.endsWith("time") -> "I think the plan for the launch is solid, but we need more time"
                input.endsWith("friday") -> "I think the plan for the launch is solid, but we need more time before Friday"
                else -> null
            }
        }
        val p = listOf("I think the plan for the launch is solid but", "we need more time", "before friday")
        for (n in 1..3) t.add(p.take(n))
        assertEquals(listOf("", "", "I think the plan for the launch is solid, but"), starts)
        assertEquals("I think the plan for the launch is solid, but we need more time before Friday.", t.text())
    }

    @Test fun aFailedCleanKeepsTheRulesText() {
        val t = OpenTail { _, _ -> null }
        t.add(listOf("um so the thing is"))
        assertEquals("so the thing is.", t.text())
    }

    @Test fun anotherDictationDoesNotContinue() {
        val t = OpenTail { input, _ -> input }
        t.add(listOf("one two three four"))
        assertTrue(t.continues(listOf("one two three four", "five")))
        assertTrue(!t.continues(listOf("something else entirely here")))
    }

    @Test fun rawStartFindsWhereTheSentenceBegins() {
        assertEquals(6, OpenTail.rawStart("It opens at eight and the", "we should meet tomorrow morning . it opens at eight and the"))
        assertEquals(4, OpenTail.rawStart("Let's get started on that.", "layer between the two let's get started on that"))
    }
}
