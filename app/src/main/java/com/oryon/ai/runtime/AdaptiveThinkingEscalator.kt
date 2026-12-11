package com.oryon.ai.runtime

import com.oryon.ai.agent.DecisionQuestion
import com.oryon.ai.agent.OryonDecisionEngine

enum class ThinkingPolicyMode {
    AUTO,
    ALWAYS_ON,
    ALWAYS_OFF,
}

data class ThinkingEscalationDecision(
    val enableThinking: Boolean,
    val complexityScore: Float,
    val rationale: String,
    val latencyMs: Long,
)

/**
 * Single-pass prompt complexity gate deciding when LiteRT-LM ThinkingConfig should activate.
 * [SiliconThermalBudget.allowThinkingMode] always overrides auto/manual requests.
 */
class AdaptiveThinkingEscalator(
    private val decisionEngine: OryonDecisionEngine,
) {
    suspend fun decide(
        prompt: String,
        thermalBudget: SiliconThermalBudget,
        policy: ThinkingPolicyMode = ThinkingPolicyMode.AUTO,
    ): ThinkingEscalationDecision {
        if (!thermalBudget.allowThinkingMode) {
            return ThinkingEscalationDecision(
                enableThinking = false,
                complexityScore = 0f,
                rationale = "Thermal Guard (${thermalBudget.tier.name}) paused thinking mode",
                latencyMs = 0L,
            )
        }
        when (policy) {
            ThinkingPolicyMode.ALWAYS_OFF -> return ThinkingEscalationDecision(
                enableThinking = false,
                complexityScore = 0f,
                rationale = "Thinking disabled by user",
                latencyMs = 0L,
            )
            ThinkingPolicyMode.ALWAYS_ON -> return ThinkingEscalationDecision(
                enableThinking = true,
                complexityScore = 10f,
                rationale = "Thinking forced on by user",
                latencyMs = 0L,
            )
            ThinkingPolicyMode.AUTO -> Unit
        }

        val clean = prompt.trim()
        val words = clean.split(WHITESPACE_REGEX).filter { it.isNotEmpty() }
        if (words.size <= 4 && !COMPLEX_FAST_REGEX.containsMatchIn(clean)) {
            return ThinkingEscalationDecision(
                enableThinking = false,
                complexityScore = 1.5f,
                rationale = "Short direct prompt — fast zero-thinking path",
                latencyMs = 0L,
            )
        }
        if (COMPLEX_FAST_REGEX.containsMatchIn(clean)) {
            return ThinkingEscalationDecision(
                enableThinking = true,
                complexityScore = 8.5f,
                rationale = "Detected math/code/architecture reasoning cue",
                latencyMs = 0L,
            )
        }

        val batch = decisionEngine.evaluateBatch(
            contextText = clean,
            questions = listOf(COMPLEXITY_QUESTION, NEEDS_REASONING_QUESTION),
        )
        val score = batch.score(COMPLEXITY_QUESTION.id)?.score ?: 4f
        val needsReasoning = batch.bool(NEEDS_REASONING_QUESTION.id)?.value ?: false
        val escalate = needsReasoning || score >= 6.2f
        return ThinkingEscalationDecision(
            enableThinking = escalate,
            complexityScore = score,
            rationale = if (escalate) {
                "Auto-escalated thinking (complexity ${"%.1f".format(score)}/10)"
            } else {
                "Fast non-thinking turn (complexity ${"%.1f".format(score)}/10)"
            },
            latencyMs = batch.totalLatencyMs,
        )
    }

    companion object {
        private val WHITESPACE_REGEX = Regex("\\s+")

        private val COMPLEX_FAST_REGEX = Regex(
            """(?i)\b(?:prove|derive|algorithm|time\s+complexity|big-o|debug|refactor|race\s+condition|deadlock|architecture|trade-?offs?|step[- ]by[- ]step|integral|differential|eigenvalue|sql\s+query|optimize)\b""",
        )

        private val COMPLEXITY_QUESTION = DecisionQuestion.NumericScore(
            id = "turn_complexity",
            prompt = "Rate prompt reasoning complexity 0 to 10",
            lowAnchors = listOf(
                "hi hello good morning thanks ok what is the capital of france translate this word",
                "namaste kaise ho aaj mausam kaisa hai",
            ),
            highAnchors = listOf(
                "debug this concurrency race condition prove theorem compare system architecture trade-offs step by step",
                "write a multi-step migration plan optimize database latency calculate compound interest breakdown",
            ),
            minScore = 0f,
            maxScore = 10f,
        )

        private val NEEDS_REASONING_QUESTION = DecisionQuestion.YesNo(
            id = "needs_thinking",
            prompt = "Does this prompt require multi-step reasoning?",
            positiveAnchors = listOf(
                "analyze compare debug solve math proof design architecture multi step plan",
            ),
            negativeAnchors = listOf(
                "hello thanks short factual lookup define word casual greeting simple rewrite",
            ),
            threshold = 0.60f,
        )
    }
}
