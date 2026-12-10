package com.oryon.ai.agent

import org.json.JSONArray
import org.json.JSONObject

data class CompiledWorkflowStep(
    val toolName: String,
    val args: Map<String, String>,
    val riskLevel: ActionRiskLevel,
)

data class CompiledWorkflow(
    val id: String,
    val slashCommand: String, // Always starts with "/", e.g., "/night"
    val title: String,
    val originalGoalPrompt: String,
    val triggerPhrases: List<String> = emptyList(),
    val steps: List<CompiledWorkflowStep>,
    val requiresConfirmation: Boolean,
    val createdAtMs: Long,
    val runCount: Int = 0,
    val lastLatencyMs: Long = 0L,
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("id", id)
        put("slashCommand", slashCommand)
        put("title", title)
        put("originalGoalPrompt", originalGoalPrompt)
        put("triggerPhrases", JSONArray(triggerPhrases))
        put("requiresConfirmation", requiresConfirmation)
        put("createdAtMs", createdAtMs)
        put("runCount", runCount)
        put("lastLatencyMs", lastLatencyMs)
        put(
            "steps",
            JSONArray().apply {
                steps.forEach { step ->
                    put(
                        JSONObject().apply {
                            put("toolName", step.toolName)
                            put("riskLevel", step.riskLevel.name)
                            put("args", JSONObject(step.args))
                        }
                    )
                }
            },
        )
    }

    companion object {
        private val externalTools = setOf(
            "open_app",
            "click_element",
            "type_text",
            "prepare_sms_draft",
        )
        private val readOnlyTools = setOf(
            "get_device_status",
            "read_active_screen",
            "calculate_math",
        )

        fun normalizeSlashName(raw: String): String =
            "/" + raw
                .trim()
                .removePrefix("/")
                .lowercase()
                .replace(Regex("[^a-z0-9_-]"), "")
                .ifEmpty { "macro" }

        fun compileFromTrace(
            slashName: String,
            title: String,
            originalGoalPrompt: String,
            verifiedSteps: List<ToolDispatchSpec>,
            triggerPhrases: List<String> = emptyList(),
            nowMs: Long = System.currentTimeMillis(),
        ): CompiledWorkflow {
            val normalizedSlash = normalizeSlashName(slashName)

            val compiledSteps = verifiedSteps.map { spec ->
                val canonicalTool = PromptReActAgent.normalizeToolName(spec.toolName)?.first
                    ?: spec.toolName.trim().lowercase()
                val risk = when (canonicalTool) {
                    in externalTools -> ActionRiskLevel.EXTERNAL_CONFIRM
                    in readOnlyTools -> ActionRiskLevel.SAFE_READ_ONLY
                    else -> ActionRiskLevel.SAFE_REVERSIBLE
                }
                CompiledWorkflowStep(
                    toolName = canonicalTool,
                    args = spec.args,
                    riskLevel = risk,
                )
            }
            val needsConfirm = compiledSteps.any { it.riskLevel == ActionRiskLevel.EXTERNAL_CONFIRM }
            val normalizedTriggers = triggerPhrases
                .map { it.trim() }
                .filter { it.isNotBlank() }
                .distinct()

            return CompiledWorkflow(
                id = "wf_${nowMs}_${normalizedSlash.removePrefix("/")}",
                slashCommand = normalizedSlash,
                title = title.ifBlank { normalizedSlash },
                originalGoalPrompt = originalGoalPrompt,
                triggerPhrases = normalizedTriggers,
                steps = compiledSteps,
                requiresConfirmation = needsConfirm,
                createdAtMs = nowMs,
            )
        }

        fun fromJson(obj: JSONObject): CompiledWorkflow? {
            val id = obj.optString("id").takeIf { it.isNotBlank() } ?: return null
            val slash = obj.optString("slashCommand").takeIf { it.startsWith("/") } ?: return null
            val stepsArr = obj.optJSONArray("steps") ?: return null
            val steps = buildList {
                for (i in 0 until stepsArr.length()) {
                    val s = stepsArr.optJSONObject(i) ?: continue
                    val rawTool = s.optString("toolName").takeIf { it.isNotBlank() } ?: continue
                    val canonicalTool = PromptReActAgent.normalizeToolName(rawTool)?.first
                        ?: rawTool.trim().lowercase()
                    val parsedRisk = runCatching {
                        ActionRiskLevel.valueOf(s.optString("riskLevel"))
                    }.getOrDefault(ActionRiskLevel.EXTERNAL_CONFIRM)
                    val enforcedRisk = if (canonicalTool in externalTools) {
                        ActionRiskLevel.EXTERNAL_CONFIRM
                    } else {
                        parsedRisk
                    }
                    val argsObj = s.optJSONObject("args")
                    val args = buildMap {
                        if (argsObj != null) {
                            val keys = argsObj.keys()
                            while (keys.hasNext()) {
                                val k = keys.next()
                                put(k, argsObj.optString(k))
                            }
                        }
                    }
                    add(CompiledWorkflowStep(canonicalTool, args, enforcedRisk))
                }
            }
            if (steps.isEmpty()) return null
            val triggersArr = obj.optJSONArray("triggerPhrases")
            val triggers = buildList {
                if (triggersArr != null) {
                    for (i in 0 until triggersArr.length()) {
                        triggersArr.optString(i).takeIf { it.isNotBlank() }?.let { add(it) }
                    }
                }
            }
            val requiresConfirmation = obj.optBoolean("requiresConfirmation", true) ||
                steps.any { it.riskLevel == ActionRiskLevel.EXTERNAL_CONFIRM }

            return CompiledWorkflow(
                id = id,
                slashCommand = slash,
                title = obj.optString("title", slash),
                originalGoalPrompt = obj.optString("originalGoalPrompt", ""),
                triggerPhrases = triggers,
                steps = steps,
                requiresConfirmation = requiresConfirmation,
                createdAtMs = obj.optLong("createdAtMs", 0L),
                runCount = obj.optInt("runCount", 0).coerceAtLeast(0),
                lastLatencyMs = obj.optLong("lastLatencyMs", 0L).coerceAtLeast(0L),
            )
        }
    }
}

data class WorkflowExecutionOutcome(
    val workflow: CompiledWorkflow,
    val succeeded: Boolean,
    val completedSteps: Int,
    val totalSteps: Int,
    val totalLatencyMs: Long,
    val failedStepIndex: Int? = null,
    val failureMessage: String? = null,
    val stepSummaries: List<String> = emptyList(),
)
