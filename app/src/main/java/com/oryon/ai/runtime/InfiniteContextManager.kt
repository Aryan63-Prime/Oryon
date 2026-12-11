package com.oryon.ai.runtime

import com.oryon.ai.ui.components.ChatMessage
import kotlin.math.max

data class ContextWindowPlan(
    val rollingSummary: String,
    val recentMessages: List<ChatMessage>,
    val estimatedTokens: Int,
    val maxContextTokens: Int,
    val usageRatio: Float,
    val wasCompressed: Boolean,
    val summarizedMessageCount: Int,
)

/**
 * Rolling chat history compressor that keeps recent turns verbatim while folding older turns
 * into a bounded deterministic digest once history crosses 80% of [maxContextTokens].
 */
object InfiniteContextManager {
    const val COMPRESSION_TRIGGER_RATIO = 0.80f
    const val KEEP_RECENT_MESSAGES = 6
    const val MAX_SUMMARY_CHARS = 1_400

    fun estimateTokens(text: String): Int {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return 0
        val byChars = (trimmed.length + 3) / 4
        val words = trimmed.split(WHITESPACE_REGEX).count { it.isNotEmpty() }
        val byWords = (words * 4 + 2) / 3
        return max(byChars, byWords)
    }

    fun estimateHistoryTokens(messages: List<ChatMessage>, existingSummary: String = ""): Int {
        var total = if (existingSummary.isNotBlank()) estimateTokens(existingSummary) + 24 else 0
        for (m in messages) {
            total += estimateTokens(m.text) + 8
        }
        return total
    }

    /**
     * Plans the context window for the next turn.
     * When estimated tokens reach >= 80% of [maxContextTokens] and message count exceeds
     * [KEEP_RECENT_MESSAGES], compresses older messages into a bounded rolling digest while
     * preserving the most recent turns verbatim.
     */
    fun planWindow(
        messages: List<ChatMessage>,
        existingSummary: String = "",
        previouslySummarizedCount: Int = 0,
        maxContextTokens: Int = 2048,
    ): ContextWindowPlan {
        val safeMax = maxContextTokens.coerceAtLeast(256)
        val nonEmpty = messages.filter { it.text.isNotBlank() }
        val currentEst = estimateHistoryTokens(nonEmpty, existingSummary)
        val ratio = (currentEst.toFloat() / safeMax.toFloat()).coerceIn(0f, 2f)

        if (ratio < COMPRESSION_TRIGGER_RATIO || nonEmpty.size <= KEEP_RECENT_MESSAGES) {
            return ContextWindowPlan(
                rollingSummary = existingSummary,
                recentMessages = nonEmpty,
                estimatedTokens = currentEst,
                maxContextTokens = safeMax,
                usageRatio = ratio,
                wasCompressed = false,
                summarizedMessageCount = previouslySummarizedCount,
            )
        }

        val splitIdx = (nonEmpty.size - KEEP_RECENT_MESSAGES).coerceAtLeast(1)
        val older = nonEmpty.subList(0, splitIdx)
        val recent = nonEmpty.subList(splitIdx, nonEmpty.size)
        val digest = buildDeterministicDigest(existingSummary, older)
        val postEst = estimateHistoryTokens(recent, digest)
        val postRatio = (postEst.toFloat() / safeMax.toFloat()).coerceIn(0f, 2f)

        return ContextWindowPlan(
            rollingSummary = digest,
            recentMessages = recent,
            estimatedTokens = postEst,
            maxContextTokens = safeMax,
            usageRatio = postRatio,
            wasCompressed = true,
            summarizedMessageCount = max(previouslySummarizedCount, splitIdx),
        )
    }

    internal fun buildDeterministicDigest(
        existingSummary: String,
        olderMessages: List<ChatMessage>,
    ): String {
        val bullets = LinkedHashSet<String>()
        if (existingSummary.isNotBlank()) {
            existingSummary.lines()
                .map { it.trim().removePrefix("- ").trim() }
                .filter { it.length >= 8 && !it.startsWith("Earlier conversation summary", ignoreCase = true) }
                .forEach { bullets.add(it) }
        }
        for (msg in olderMessages) {
            val role = if (msg.isUser) "User" else "Assistant"
            val firstLine = msg.text
                .replace(CODE_FENCE_REGEX, " [code] ")
                .replace(WHITESPACE_REGEX, " ")
                .trim()
            if (firstLine.length < 4) continue
            val clipped = if (firstLine.length > 140) firstLine.take(137).trimEnd() + "..." else firstLine
            bullets.add("$role: $clipped")
        }
        val sb = StringBuilder("Earlier conversation summary:\n")
        val selected = bullets.toList().takeLast(10)
        for (item in selected) {
            val line = "- $item\n"
            if (sb.length + line.length > MAX_SUMMARY_CHARS) break
            sb.append(line)
        }
        return sb.toString().trim()
    }

    private val WHITESPACE_REGEX = Regex("\\s+")
    private val CODE_FENCE_REGEX = Regex("```[\\s\\S]*?```")
}
