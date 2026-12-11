package com.oryon.ai.agent

/**
 * Optional single-pass neural scorer hook.
 * Can be backed by ML Kit GenAI Decisions API (when AICore/Gemini Nano 4 is available)
 * or a local LiteRT single-prefill scorer without hard-requiring AICore.
 */
interface SinglePassDecisionScorer {
    suspend fun scoreIntent(
        prompt: String,
        language: UserLanguage,
    ): DecisionRouteResult?
}

class NeuralOsRouter(
    private val neuralScorer: SinglePassDecisionScorer? = null,
) {
    private val flashlightOnRegex = Regex(
        "\\b(turn\\s+on|switch\\s+on|enable|on\\s+karo|chalu\\s+karo|jalao)\\b.*\\b(flash\\s*light|torch)\\b" +
            "|\\b(flash\\s*light|torch)\\b.*\\b(on|on\\s+karo|chalu\\s+karo|jalao|enable)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val flashlightOffRegex = Regex(
        "\\b(turn\\s+off|switch\\s+off|disable|off\\s+karo|band\\s+karo|bujhao)\\b.*\\b(flash\\s*light|torch)\\b" +
            "|\\b(flash\\s*light|torch)\\b.*\\b(off|off\\s+karo|band\\s+karo|bujhao|disable)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val dndOnRegex = Regex(
        "\\b(turn\\s+on|enable|on\\s+karo|chalu\\s+karo)\\b.*\\b(dnd|do\\s+not\\s+disturb)\\b" +
            "|\\b(dnd|do\\s+not\\s+disturb)\\b.*\\b(on|on\\s+karo|chalu\\s+karo|enable)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val dndOffRegex = Regex(
        "\\b(turn\\s+off|disable|off\\s+karo|band\\s+karo)\\b.*\\b(dnd|do\\s+not\\s+disturb)\\b" +
            "|\\b(dnd|do\\s+not\\s+disturb)\\b.*\\b(off|off\\s+karo|band\\s+karo|disable)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val negationOrQuestionRegex = Regex(
        "\\b(mat|nahi|never|don't|didn't|won't|do\\s+not\\s+(?:turn|switch|enable|disable)|how\\s+(?:do|to|does)|why\\s+(?:is|did|does)|explain)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val multiStepConjunctionRegex = Regex(
        "(?:\\b(?:and|then|aur)\\b|,)\\s*.*\\b(open|set|alarm|dnd|send|sms|message|battery|status|screen|read|tap|click|check|kholo|bhejo|lagao|batao)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val externalRiskKeywords = Regex(
        "\\b(send\\s+sms|text\\s+to|message\\s+bhejo|transfer|pay|upi|delete\\s+all|uninstall)\\b",
        RegexOption.IGNORE_CASE,
    )

    suspend fun route(rawInput: String, agentModeEnabled: Boolean): DecisionRouteResult {
        val startNs = System.nanoTime()
        val input = rawInput.trim()
        val language = LanguageMirrorDetector.detect(input)

        // Tier 0a: Explicit slash commands & compiled workflow macros work even in Chat mode.
        SlashCommandRegistry.parse(input, language, startNs)?.let { return it }
        SlashCommandRegistry.findWorkflowBySlash(input)?.let { wf ->
            return workflowRoute(
                wf = wf,
                language = language,
                tier = RouterTier.SLASH_COMMAND,
                confidence = 1.0f,
                startNs = startNs,
                rationale = "Compiled workflow macro (${wf.steps.size} steps)",
            )
        }

        if (!agentModeEnabled) {
            return DecisionRouteResult(
                intent = RouteIntent.CHAT_ONLY,
                riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                confidence = 1.0f,
                language = language,
                tier = RouterTier.DETERMINISTIC_FAST_PATH,
                latencyMs = elapsedMs(startNs),
                rationale = "Chat mode active",
            )
        }

        val blockedByNegation = negationOrQuestionRegex.containsMatchIn(input)

        // Tier 0b (macros): Match saved workflow trigger phrases before falling back to LLM.
        if (!blockedByNegation) {
            SlashCommandRegistry.findWorkflowByTrigger(input)?.let { wf ->
                return workflowRoute(
                    wf = wf,
                    language = language,
                    tier = RouterTier.DETERMINISTIC_FAST_PATH,
                    confidence = 0.97f,
                    startNs = startNs,
                    rationale = "Compiled workflow trigger (${wf.steps.size} steps)",
                )
            }
        }

        // Tier 0b (single tool): High-precision, zero-token hardware fast-path (English + Hinglish + Hindi).
        // Only fires on short single-intent commands (<= 10 words) so multi-step prompts or negations fall through.
        val wordCount = input.split(Regex("\\s+")).filter { it.isNotEmpty() }.size
        if (wordCount in 1..10 &&
            !blockedByNegation &&
            !multiStepConjunctionRegex.containsMatchIn(input)
        ) {
            when {
                flashlightOnRegex.containsMatchIn(input) || matchesHindiFlashlightOn(input) ->
                    return directHardware("toggle_flashlight", mapOf("enabled" to "true"), language, startNs, 0.96f)
                flashlightOffRegex.containsMatchIn(input) || matchesHindiFlashlightOff(input) ->
                    return directHardware("toggle_flashlight", mapOf("enabled" to "false"), language, startNs, 0.96f)
                dndOnRegex.containsMatchIn(input) || matchesHindiDndOn(input) ->
                    return directHardware("set_do_not_disturb", mapOf("enabled" to "true"), language, startNs, 0.95f)
                dndOffRegex.containsMatchIn(input) || matchesHindiDndOff(input) ->
                    return directHardware("set_do_not_disturb", mapOf("enabled" to "false"), language, startNs, 0.95f)
            }
        }

        // Tier 1: Optional Single-Pass Neural Decision Scorer (Calibrated embedding / LiteRT prefill).
        if (!blockedByNegation && !multiStepConjunctionRegex.containsMatchIn(input)) {
            neuralScorer?.scoreIntent(input, language)?.let { scored ->
                return scored
            }
        }

        // Tier 2: Fall through to full NPU LiteRT-LM tool-calling conversation with risk tagging.
        val risk = if (externalRiskKeywords.containsMatchIn(input)) {
            ActionRiskLevel.EXTERNAL_CONFIRM
        } else {
            ActionRiskLevel.SAFE_REVERSIBLE
        }
        return DecisionRouteResult(
            intent = RouteIntent.MULTI_STEP_AGENT,
            riskLevel = risk,
            confidence = 0.60f,
            language = language,
            tier = RouterTier.FALLBACK_LLM,
            latencyMs = elapsedMs(startNs),
            normalizedPrompt = input,
            rationale = "Escalated to NPU LiteRT-LM agent loop",
        )
    }

    private fun matchesHindiFlashlightOn(input: String): Boolean {
        val hasTarget = input.contains("फ्लैशलाइट") || input.contains("टॉर्च")
        val hasAction = input.contains("ऑन") || input.contains("चालू") || input.contains("जलाओ") || input.contains("जला")
        return hasTarget && hasAction
    }

    private fun matchesHindiFlashlightOff(input: String): Boolean {
        val hasTarget = input.contains("फ्लैशलाइट") || input.contains("टॉर्च")
        val hasAction = input.contains("ऑफ") || input.contains("बंद") || input.contains("बुझाओ") || input.contains("बुझा")
        return hasTarget && hasAction
    }

    private fun matchesHindiDndOn(input: String): Boolean {
        val hasTarget = input.contains("डीएनडी") || input.contains("डू नॉट डिस्टर्ब")
        val hasAction = input.contains("ऑन") || input.contains("चालू")
        return hasTarget && hasAction
    }

    private fun matchesHindiDndOff(input: String): Boolean {
        val hasTarget = input.contains("डीएनडी") || input.contains("डू नॉट डिस्टर्ब")
        val hasAction = input.contains("ऑफ") || input.contains("बंद")
        return hasTarget && hasAction
    }

    private fun workflowRoute(
        wf: CompiledWorkflow,
        language: UserLanguage,
        tier: RouterTier,
        confidence: Float,
        startNs: Long,
        rationale: String,
    ): DecisionRouteResult = DecisionRouteResult(
        intent = RouteIntent.DIRECT_TOOL,
        riskLevel = if (wf.requiresConfirmation) {
            ActionRiskLevel.EXTERNAL_CONFIRM
        } else {
            ActionRiskLevel.SAFE_REVERSIBLE
        },
        confidence = confidence,
        language = language,
        tier = tier,
        latencyMs = elapsedMs(startNs),
        matchedWorkflow = wf,
        rationale = rationale,
    )

    private fun directHardware(
        toolName: String,
        args: Map<String, String>,
        language: UserLanguage,
        startNs: Long,
        confidence: Float,
    ): DecisionRouteResult = DecisionRouteResult(
        intent = RouteIntent.DIRECT_TOOL,
        riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
        confidence = confidence,
        language = language,
        tier = RouterTier.DETERMINISTIC_FAST_PATH,
        latencyMs = elapsedMs(startNs),
        directTool = ToolDispatchSpec(toolName, args),
        rationale = "Zero-token bilingual hardware fast-path",
    )

    private fun elapsedMs(startNs: Long): Long =
        ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(1L)
}
