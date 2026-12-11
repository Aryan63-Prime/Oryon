package com.oryon.ai.agent

data class UiVerificationResult(
    val verified: Boolean,
    val confidence: Float,
    val stateChanged: Boolean,
    val summary: String,
    val latencyMs: Long,
)

/**
 * Evaluates structural before/after Accessibility snapshot changes paired with a single-pass
 * Yes/No semantic check to confirm an automated UI action progressed safely without LLM tokens.
 */
class UiActionVerifier(
    private val decisionEngine: OryonDecisionEngine,
) {
    suspend fun verifyAction(
        actionDescription: String,
        before: ActiveScreenSnapshot,
        after: ActiveScreenSnapshot,
    ): UiVerificationResult {
        val startNs = System.nanoTime()
        if (!after.enabled) {
            return UiVerificationResult(
                verified = false,
                confidence = 0f,
                stateChanged = false,
                summary = "Accessibility service unavailable after action",
                latencyMs = 0L,
            )
        }
        val pkgChanged = before.packageName != after.packageName
        val beforeLabels = before.nodes.map { it.label.trim() }.filter { it.isNotEmpty() }.toSet()
        val afterLabels = after.nodes.map { it.label.trim() }.filter { it.isNotEmpty() }.toSet()
        val addedLabels = (afterLabels - beforeLabels).take(8)
        val removedLabels = (beforeLabels - afterLabels).take(6)
        val stateChanged = pkgChanged || addedLabels.isNotEmpty() || removedLabels.isNotEmpty() ||
            before.nodes.size != after.nodes.size

        if (!stateChanged) {
            val ms = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(0L)
            return UiVerificationResult(
                verified = false,
                confidence = 0.90f,
                stateChanged = false,
                summary = "Screen state did not change after '$actionDescription'",
                latencyMs = ms,
            )
        }

        val diffContext = buildString {
            append("Action: ").append(actionDescription).append(". ")
            if (pkgChanged) append("App switched from ${before.packageName} to ${after.packageName}. ")
            if (addedLabels.isNotEmpty()) append("New visible items: ${addedLabels.joinToString(", ")}. ")
            if (removedLabels.isNotEmpty()) append("Closed items: ${removedLabels.joinToString(", ")}.")
        }

        val check = decisionEngine.decideYesNo(
            contextText = diffContext,
            question = DecisionQuestion.YesNo(
                id = "ui_action_verified",
                prompt = "Did the UI state progress as expected?",
                positiveAnchors = listOf(
                    "app switched opened new screen confirmation sent saved updated $actionDescription",
                ),
                negativeAnchors = listOf(
                    "error failed invalid permission denied crash stopped working unable to complete",
                ),
                threshold = 0.50f,
            ),
        )
        val summary = buildString {
            append(if (check.value) "Verified UI change" else "Uncertain UI state")
            if (pkgChanged) {
                append(" (switched to ${after.packageName})")
            } else if (addedLabels.isNotEmpty()) {
                append(" (+${addedLabels.size} new elements)")
            }
        }
        return UiVerificationResult(
            verified = check.value,
            confidence = check.probability,
            stateChanged = true,
            summary = summary,
            latencyMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(0L),
        )
    }
}
