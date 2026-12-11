package com.oryon.ai.agent

enum class DecisionBackend {
    NEURAL_EMBEDDING,
    LEXICAL_EMBEDDING,
    EXTERNAL_DECISION_API,
}

data class DecisionOption(
    val key: String,
    val label: String,
    val anchors: List<String> = listOf(label),
)

sealed interface DecisionQuestion {
    val id: String
    val prompt: String

    data class YesNo(
        override val id: String,
        override val prompt: String,
        val positiveAnchors: List<String>,
        val negativeAnchors: List<String>,
        val threshold: Float = 0.58f,
    ) : DecisionQuestion

    data class MultiChoice(
        override val id: String,
        override val prompt: String,
        val options: List<DecisionOption>,
        val minConfidence: Float = 0.50f,
    ) : DecisionQuestion

    data class NumericScore(
        override val id: String,
        override val prompt: String,
        val lowAnchors: List<String>,
        val highAnchors: List<String>,
        val minScore: Float = 0f,
        val maxScore: Float = 10f,
    ) : DecisionQuestion
}

sealed interface DecisionAnswer {
    val id: String
    val backend: DecisionBackend
    val latencyMs: Long

    data class Bool(
        override val id: String,
        val value: Boolean,
        val probability: Float,
        val margin: Float,
        override val backend: DecisionBackend,
        override val latencyMs: Long,
    ) : DecisionAnswer

    data class Choice(
        override val id: String,
        val selectedKey: String?,
        val probabilities: Map<String, Float>,
        val confidence: Float,
        val margin: Float,
        override val backend: DecisionBackend,
        override val latencyMs: Long,
    ) : DecisionAnswer

    data class Score(
        override val id: String,
        val score: Float,
        val normalized: Float,
        override val backend: DecisionBackend,
        override val latencyMs: Long,
    ) : DecisionAnswer
}

data class DecisionBatchResult(
    val answers: Map<String, DecisionAnswer>,
    val totalLatencyMs: Long,
    val backend: DecisionBackend,
) {
    fun bool(id: String): DecisionAnswer.Bool? = answers[id] as? DecisionAnswer.Bool
    fun choice(id: String): DecisionAnswer.Choice? = answers[id] as? DecisionAnswer.Choice
    fun score(id: String): DecisionAnswer.Score? = answers[id] as? DecisionAnswer.Score
}

/**
 * Optional plug-in hook for on-device ML Kit GenAI Decisions API or MediaPipe Decision Maker
 * without adding a hard runtime dependency on AICore.
 */
interface ExternalNeuralDecisionBackend {
    val isAvailable: Boolean
    suspend fun evaluateBatch(
        contextText: String,
        questions: List<DecisionQuestion>,
    ): DecisionBatchResult?
}
