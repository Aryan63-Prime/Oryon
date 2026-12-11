package com.oryon.ai.agent

import org.json.JSONObject
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.Locale

data class PrunedUiNode(
    val index: Int,
    val viewId: String?,
    val label: String,
    val role: String,
    val clickable: Boolean,
    val editable: Boolean,
    val scrollable: Boolean,
    val boundsSummary: String,
)

/**
 * Compresses raw Android Accessibility trees into a bounded, prompt-injection-sanitized
 * interactive node list optimized for compact local context windows.
 */
object UiTreePruner {
    private val whitespaceRegex = Regex("\\s+")

    fun normalizeLabel(raw: String): String =
        UntrustedObservationSanitizer.sanitizeText(
            raw.replace('\n', ' ').replace(whitespaceRegex, " ").trim(),
            maxChars = 120,
        )

    fun prune(
        rawNodes: List<PrunedUiNode>,
        maxNodes: Int = 40,
    ): List<PrunedUiNode> {
        if (maxNodes <= 0 || rawNodes.isEmpty()) return emptyList()
        val seen = HashSet<Triple<String, String, String>>(rawNodes.size)
        val out = ArrayList<PrunedUiNode>(minOf(rawNodes.size, maxNodes))

        for (raw in rawNodes) {
            val cleanLabel = normalizeLabel(raw.label)
            val isInteractive = raw.clickable || raw.editable || raw.scrollable
            if (!isInteractive && cleanLabel.isBlank()) continue

            val cleanRole = raw.role.trim().ifBlank { "View" }
            val cleanViewId = raw.viewId?.trim()?.takeIf { it.isNotEmpty() }
            val dedupKey = Triple(cleanRole, cleanLabel, raw.boundsSummary)
            if (!seen.add(dedupKey)) continue

            out += PrunedUiNode(
                index = out.size + 1,
                viewId = cleanViewId,
                label = cleanLabel,
                role = cleanRole,
                clickable = raw.clickable,
                editable = raw.editable,
                scrollable = raw.scrollable,
                boundsSummary = raw.boundsSummary,
            )
            if (out.size >= maxNodes) break
        }
        return out
    }

    fun formatForPrompt(packageName: String, nodes: List<PrunedUiNode>): String {
        val safePkg = UntrustedObservationSanitizer.sanitizeText(packageName.trim(), maxChars = 100)
            .ifBlank { "unknown" }
        return buildString {
            appendLine("App: $safePkg")
            if (nodes.isEmpty()) {
                append("(no interactive elements visible)")
            } else {
                nodes.forEachIndexed { idx, node ->
                    val flags = buildList {
                        if (node.clickable) add("clickable")
                        if (node.editable) add("editable")
                        if (node.scrollable) add("scrollable")
                    }.joinToString(", ")
                    append('[').append(node.index).append("] ")
                    append(node.role.lowercase(Locale.ROOT))
                    if (node.label.isNotEmpty()) {
                        append(" \"").append(node.label).append('"')
                    }
                    if (flags.isNotEmpty()) {
                        append(" (").append(flags).append(')')
                    }
                    if (idx < nodes.lastIndex) append('\n')
                }
            }
        }
    }
}

enum class RiskGateAction {
    ALLOW,
    REQUIRE_CONFIRM,
    HARD_STOP_HANDOFF,
}

data class RiskGateDecision(
    val action: RiskGateAction,
    val reason: String,
)

/**
 * Deterministic pre-click safety gate ensuring autonomous UI execution never taps final
 * payment, UPI PIN, order placement, or account-destruction controls.
 */
object CheckoutPaymentGuard {
    private val HARD_STOP_REGEX = Regex(
        "(?:\\b(?:pay\\s*now|pay\\s*(?:₹|rs\\.?|inr|\\$)?\\s*\\d+|place\\s*order|confirm\\s*order|proceed\\s*to\\s*pay|complete\\s*payment|make\\s*payment|authorize\\s*payment|upi\\s*pin|enter\\s*(?:upi\\s*)?pin|buy\\s*now|transfer\\s*money|send\\s*money|delete\\s*account|factory\\s*reset)\\b|^pay$)",
        RegexOption.IGNORE_CASE,
    )

    private val CONFIRM_REGEX = Regex(
        "\\b(?:checkout|proceed\\s*to\\s*checkout|confirm|submit\\s*order|book\\s*now|uninstall|delete|remove\\s*account)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val AMBIGUOUS_ADVANCE_REGEX = Regex(
        "^(?:proceed|continue|confirm|next)$",
        RegexOption.IGNORE_CASE,
    )

    fun evaluateClick(
        targetLabel: String,
        screenContextSummary: String = "",
    ): RiskGateDecision {
        val trimmed = targetLabel.trim()
        val safeLabel = UntrustedObservationSanitizer.sanitizeText(trimmed, maxChars = 80)
            .ifBlank { "element" }

        if (HARD_STOP_REGEX.containsMatchIn(trimmed)) {
            return RiskGateDecision(
                action = RiskGateAction.HARD_STOP_HANDOFF,
                reason = "Payment or final order action detected ('$safeLabel') — handing over to you.",
            )
        }
        if (AMBIGUOUS_ADVANCE_REGEX.matches(trimmed) && HARD_STOP_REGEX.containsMatchIn(screenContextSummary)) {
            return RiskGateDecision(
                action = RiskGateAction.HARD_STOP_HANDOFF,
                reason = "Payment context detected for '$safeLabel' — handing over to you.",
            )
        }
        if (CONFIRM_REGEX.containsMatchIn(trimmed)) {
            return RiskGateDecision(
                action = RiskGateAction.REQUIRE_CONFIRM,
                reason = "High-impact action ('$safeLabel') requires your confirmation.",
            )
        }
        return RiskGateDecision(
            action = RiskGateAction.ALLOW,
            reason = "ok",
        )
    }
}

enum class LoopHealth {
    OK,
    RETRY_WITH_RECOVERY_HINT,
    STUCK_ABORT,
}

/**
 * Detects unchanged UI screens across consecutive non-wait steps so the agent can recover
 * (dismiss modal / scroll / back) on step 2 or abort cleanly on step 3.
 */
class StuckLoopDetector {
    private var lastFingerprint: String? = null
    private var lastActionSignature: String? = null
    private var consecutiveUnchanged: Int = 0

    fun screenFingerprint(packageName: String, nodes: List<PrunedUiNode>): String {
        val digest = MessageDigest.getInstance("SHA-256")
        digest.update(packageName.trim().lowercase(Locale.ROOT).toByteArray(StandardCharsets.UTF_8))
        digest.update(0)
        for (node in nodes.take(12)) {
            digest.update(node.role.lowercase(Locale.ROOT).toByteArray(StandardCharsets.UTF_8))
            digest.update(':'.code.toByte())
            digest.update(node.label.lowercase(Locale.ROOT).toByteArray(StandardCharsets.UTF_8))
            digest.update('|'.code.toByte())
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    fun recordStep(fingerprint: String, actionSignature: String): LoopHealth {
        val unchangedScreen = lastFingerprint != null && fingerprint == lastFingerprint
        val repeatedAction = unchangedScreen && actionSignature == lastActionSignature
        if (unchangedScreen || repeatedAction) {
            consecutiveUnchanged += 1
        } else {
            lastFingerprint = fingerprint
            consecutiveUnchanged = 1
        }
        lastActionSignature = actionSignature
        return when {
            consecutiveUnchanged >= 3 -> LoopHealth.STUCK_ABORT
            consecutiveUnchanged == 2 -> LoopHealth.RETRY_WITH_RECOVERY_HINT
            else -> LoopHealth.OK
        }
    }

    fun reset() {
        lastFingerprint = null
        lastActionSignature = null
        consecutiveUnchanged = 0
    }

    companion object {
        const val RECOVERY_HINT =
            "Screen did not change. Try dismissing a popup/close button, scrolling down, or pressing back."
    }
}

sealed class AutonomousAction {
    data class OpenApp(val appName: String) : AutonomousAction()
    data class ClickNode(val nodeIndex: Int, val labelHint: String = "") : AutonomousAction()
    data class TypeText(val nodeIndex: Int, val text: String) : AutonomousAction()
    data class Scroll(val direction: String = "down") : AutonomousAction()
    data object Back : AutonomousAction()
    data class Done(val summary: String) : AutonomousAction()
    data class Handoff(val reason: String) : AutonomousAction()
    data class Invalid(val raw: String) : AutonomousAction()
}

/**
 * Extracts a single balanced JSON action object from model output without throwing.
 */
object AutonomousStepParser {
    private val CODE_FENCE_REGEX = Regex("```(?:json)?\\s*([\\s\\S]*?)```", RegexOption.IGNORE_CASE)

    fun parse(rawModelOutput: String): AutonomousAction {
        val unfenced = CODE_FENCE_REGEX.find(rawModelOutput)?.groupValues?.getOrNull(1)
            ?: rawModelOutput
        val jsonSlice = extractFirstBalancedJsonObject(unfenced)
            ?: return AutonomousAction.Invalid(rawModelOutput)

        val obj = runCatching { JSONObject(jsonSlice) }.getOrNull()
            ?: return AutonomousAction.Invalid(rawModelOutput)

        val actionName = obj.optString("action", "")
            .ifBlank { obj.optString("tool", "") }
            .trim()
            .lowercase(Locale.ROOT)

        return when (actionName) {
            "open_app" -> {
                val app = listOf("app", "app_name", "name", "target")
                    .firstNotNullOfOrNull { key -> obj.optString(key, "").trim().ifEmpty { null } }
                if (app != null) AutonomousAction.OpenApp(app) else AutonomousAction.Invalid(rawModelOutput)
            }

            "click" -> {
                val idx = readPositiveNodeIndex(obj) ?: return AutonomousAction.Invalid(rawModelOutput)
                val hint = listOf("labelHint", "label_hint", "label", "target")
                    .firstNotNullOfOrNull { key -> obj.optString(key, "").trim().ifEmpty { null } }
                    .orEmpty()
                AutonomousAction.ClickNode(nodeIndex = idx, labelHint = hint)
            }

            "type" -> {
                val idx = readPositiveNodeIndex(obj) ?: return AutonomousAction.Invalid(rawModelOutput)
                val text = listOf("text", "value", "input")
                    .firstNotNullOfOrNull { key ->
                        if (obj.has(key) && !obj.isNull(key)) obj.optString(key, "") else null
                    }
                    ?.takeIf { it.isNotEmpty() }
                    ?: return AutonomousAction.Invalid(rawModelOutput)
                AutonomousAction.TypeText(nodeIndex = idx, text = text)
            }

            "scroll" -> {
                val dir = listOf("direction", "dir")
                    .firstNotNullOfOrNull { key -> obj.optString(key, "").trim().lowercase(Locale.ROOT).ifEmpty { null } }
                    ?: "down"
                AutonomousAction.Scroll(direction = dir)
            }

            "back" -> AutonomousAction.Back

            "done" -> {
                val summary = listOf("summary", "message", "result")
                    .firstNotNullOfOrNull { key -> obj.optString(key, "").trim().ifEmpty { null } }
                    ?: "Task completed."
                AutonomousAction.Done(summary)
            }

            "handoff" -> {
                val reason = listOf("reason", "message")
                    .firstNotNullOfOrNull { key -> obj.optString(key, "").trim().ifEmpty { null } }
                    ?: "Handing control over to you."
                AutonomousAction.Handoff(reason)
            }

            else -> AutonomousAction.Invalid(rawModelOutput)
        }
    }

    private fun readPositiveNodeIndex(obj: JSONObject): Int? {
        val keys = listOf("nodeIndex", "node_index", "index", "id")
        for (key in keys) {
            if (!obj.has(key) || obj.isNull(key)) continue
            val value = when (val raw = obj.opt(key)) {
                is Number -> raw.toInt()
                is String -> raw.trim().toIntOrNull()
                else -> null
            }
            if (value != null && value >= 1) return value
        }
        return null
    }

    private fun extractFirstBalancedJsonObject(text: String): String? {
        var startIdx = -1
        var depth = 0
        var inString = false
        var escaped = false

        for (i in text.indices) {
            val ch = text[i]
            if (escaped) {
                escaped = false
                continue
            }
            if (ch == '\\' && inString) {
                escaped = true
                continue
            }
            if (ch == '"') {
                inString = !inString
                continue
            }
            if (!inString) {
                if (ch == '{') {
                    if (depth == 0) startIdx = i
                    depth++
                } else if (ch == '}' && depth > 0) {
                    depth--
                    if (depth == 0 && startIdx >= 0) {
                        return text.substring(startIdx, i + 1)
                    }
                }
            }
        }
        return null
    }
}
