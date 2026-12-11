package com.oryon.ai.vision

import com.oryon.ai.agent.UntrustedObservationSanitizer
import com.oryon.ai.agent.UserLanguage
import java.util.Locale

enum class VisionCheckMode {
    RECEIPT,
    WHITEBOARD,
    GENERAL,
}

data class FrameBudgetDecision(
    val allowed: Boolean,
    val reason: String,
)

/**
 * Enforces thermal-aware frame-rate pacing and single-in-flight exclusivity
 * before triggering or dispatching local VLM camera inspections.
 */
class CameraFrameBudgetGuard(
    private val normalIntervalMs: Long = 1_500L,
    private val warmIntervalMs: Long = 3_000L,
    private val maxInFlight: Int = 1,
) {
    private var lastAcceptedMs: Long = Long.MIN_VALUE
    private var inFlight: Int = 0
    private var acceptedCount: Int = 0
    private var droppedCount: Int = 0
    private var lastDropReason: String? = null

    @Synchronized
    fun tryAcquire(
        nowMs: Long,
        isGenerating: Boolean,
        thermalThrottled: Boolean,
        isWarm: Boolean = false,
    ): FrameBudgetDecision {
        if (thermalThrottled) {
            return drop("Thermal guard active — vision frame paused")
        }
        if (isGenerating || inFlight >= maxInFlight) {
            return drop("Previous vision or inference turn still in flight")
        }
        val minGap = if (isWarm) warmIntervalMs else normalIntervalMs
        if (lastAcceptedMs != Long.MIN_VALUE && (nowMs - lastAcceptedMs) < minGap) {
            return drop("Frame-rate budget cooldown ($minGap ms)")
        }
        lastAcceptedMs = nowMs
        inFlight += 1
        acceptedCount += 1
        return FrameBudgetDecision(allowed = true, reason = "ok")
    }

    @Synchronized
    fun release() {
        inFlight = (inFlight - 1).coerceAtLeast(0)
    }

    @Synchronized
    fun stats(): Pair<Int, Int> = acceptedCount to droppedCount

    @Synchronized
    fun lastDropReason(): String? = lastDropReason

    private fun drop(reason: String): FrameBudgetDecision {
        droppedCount += 1
        lastDropReason = reason
        return FrameBudgetDecision(allowed = false, reason = reason)
    }
}

object VisionPromptBuilder {
    fun buildPrompt(
        mode: VisionCheckMode,
        language: UserLanguage,
        extraInstruction: String = "",
    ): String {
        val coreTask = when (mode) {
            VisionCheckMode.RECEIPT -> buildString {
                appendLine("Analyze this receipt or invoice image locally and output clean Markdown with:")
                appendLine("- **Merchant**")
                appendLine("- **Date**")
                appendLine("- **Itemized Lines** (item, qty if visible, price)")
                appendLine("- **Subtotal / Tax / Total**")
                appendLine("- **Currency**")
                append("Privacy rule: strictly mask or omit any visible card numbers, CVV codes, bank account numbers, or UPI IDs (replace digits with XXXX).")
            }

            VisionCheckMode.WHITEBOARD -> buildString {
                appendLine("Analyze this whiteboard, notes page, or diagram image locally and output clean Markdown with:")
                appendLine("- **Title / Topic**")
                appendLine("- **Key Bullet Points**")
                appendLine("- **Action Items** (Owner / Due Date if visible)")
                append("If boxes and arrows are visible, also include a compact ```mermaid flowchart TD block accurately capturing the diagram.")
            }

            VisionCheckMode.GENERAL ->
                "Inspect this camera image locally and describe key visible text, numbers, labels, and objects accurately without guessing illegible details."
        }

        val mirrorLine = when (language) {
            UserLanguage.ENGLISH -> "Respond strictly in clear English."
            UserLanguage.HINGLISH -> "Respond strictly in natural Hinglish (Roman script)."
            UserLanguage.HINDI_DEVANAGARI -> "केवल शुद्ध हिंदी देवनागरी लिपि में उत्तर दें।"
        }

        val cleanExtra = UntrustedObservationSanitizer.sanitizeText(
            extraInstruction.trim(),
            maxChars = 400,
        )

        return buildString {
            appendLine(coreTask)
            if (cleanExtra.isNotBlank()) {
                appendLine("Additional user focus: $cleanExtra")
            }
            append(mirrorLine)
        }
    }

    fun parseMode(rawArg: String): VisionCheckMode {
        val normalized = rawArg.trim().lowercase(Locale.ROOT)
        if (normalized.isEmpty()) return VisionCheckMode.GENERAL
        val firstToken = normalized.split(Regex("\\s+")).firstOrNull().orEmpty()
        return when {
            firstToken in setOf("receipt", "bill", "invoice") -> VisionCheckMode.RECEIPT
            firstToken in setOf("whiteboard", "board", "notes", "diagram") -> VisionCheckMode.WHITEBOARD
            normalized.contains("receipt") || normalized.contains("bill") || normalized.contains("invoice") ->
                VisionCheckMode.RECEIPT
            normalized.contains("whiteboard") || normalized.contains("board") || normalized.contains("diagram") ->
                VisionCheckMode.WHITEBOARD
            else -> VisionCheckMode.GENERAL
        }
    }
}
