package com.oryon.ai.ui.components

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OryonMarkdownTest {

    @Test
    fun splitsMultiParagraphMarkdownAtLastBlankLineAndNeverInsideOpenFence() {
        val shortText = "Short one paragraph\n\nSecond paragraph."
        assertEquals("" to shortText, splitFinalizedMarkdownPrefix(shortText))

        val multiParagraph = buildString {
            appendLine("# Title")
            appendLine()
            appendLine("First completed paragraph with detailed explanation that exceeds the minimum incremental threshold easily.")
            appendLine()
            appendLine("Second completed paragraph explaining Hexagon HTP V79 execution and memory budgets.")
            appendLine()
            append("Trailing streaming paragraph still arriving")
        }
        val (prefix, tail) = splitFinalizedMarkdownPrefix(multiParagraph)
        assertTrue(prefix.endsWith("\n\n"))
        assertEquals("Trailing streaming paragraph still arriving", tail)
        assertEquals(
            parseMarkdownBlocks(multiParagraph),
            parseMarkdownBlocks(prefix) + parseMarkdownBlocks(tail),
        )

        val insideOpenFence = buildString {
            appendLine("Introductory overview sentence long enough to cross the incremental threshold comfortably before the code sample begins.")
            appendLine()
            appendLine("```kotlin")
            appendLine("fun firstHalf() = 1")
            appendLine()
            append("fun stillStreamingInFence() = 2")
        }
        val (fencePrefix, fenceTail) = splitFinalizedMarkdownPrefix(insideOpenFence)
        assertFalse("Must never split inside unclosed ```kotlin fence", fencePrefix.contains("```kotlin"))
        assertTrue(fencePrefix.endsWith("\n\n"))
        assertTrue(fenceTail.startsWith("```kotlin"))
        assertTrue(fenceTail.contains("\n\nfun stillStreamingInFence()"))
    }
}
