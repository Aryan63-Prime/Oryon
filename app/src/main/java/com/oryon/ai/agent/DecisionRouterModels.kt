package com.oryon.ai.agent

enum class UserLanguage {
    ENGLISH,
    HINGLISH,
    HINDI_DEVANAGARI,
}

enum class RouteIntent {
    CHAT_ONLY,
    DIRECT_TOOL,
    MULTI_STEP_AGENT,
}

enum class ActionRiskLevel {
    SAFE_READ_ONLY,
    SAFE_REVERSIBLE,
    EXTERNAL_CONFIRM,
    BLOCKED,
}

enum class RouterTier {
    SLASH_COMMAND,
    DETERMINISTIC_FAST_PATH,
    SINGLE_PASS_NEURAL,
    FALLBACK_LLM,
}

data class ToolDispatchSpec(
    val toolName: String,
    val args: Map<String, String> = emptyMap(),
)

data class DecisionRouteResult(
    val intent: RouteIntent,
    val riskLevel: ActionRiskLevel,
    val confidence: Float, // Calibrated 0.0f..1.0f
    val language: UserLanguage,
    val tier: RouterTier,
    val latencyMs: Long,
    val directTool: ToolDispatchSpec? = null,
    val matchedWorkflow: CompiledWorkflow? = null,
    val normalizedPrompt: String? = null,
    val rationale: String = "",
) {
    fun canAutoExecute(threshold: Float = DEFAULT_AUTO_EXEC_THRESHOLD): Boolean =
        intent == RouteIntent.DIRECT_TOOL &&
            (directTool != null || matchedWorkflow != null) &&
            confidence >= threshold &&
            (riskLevel == ActionRiskLevel.SAFE_READ_ONLY || riskLevel == ActionRiskLevel.SAFE_REVERSIBLE)

    companion object {
        const val DEFAULT_AUTO_EXEC_THRESHOLD = 0.85f
    }
}

data class SlashCommandSpec(
    val command: String,        // e.g., "/flash"
    val aliases: List<String>,  // e.g., listOf("/torch")
    val usage: String,          // e.g., "/flash on | off"
    val description: String,
    val riskLevel: ActionRiskLevel,
)
