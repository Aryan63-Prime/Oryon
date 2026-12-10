package com.oryon.ai.agent

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class NeuralOsRouterTest {

    @Test
    fun slashCommandsDispatchInBothChatAndAgentModes() = runBlocking {
        val router = NeuralOsRouter()
        val chatSlash = router.route("/flash on", agentModeEnabled = false)
        assertEquals(RouterTier.SLASH_COMMAND, chatSlash.tier)
        assertEquals(RouteIntent.DIRECT_TOOL, chatSlash.intent)
        assertTrue(chatSlash.canAutoExecute())

        val regularChat = router.route("Explain Hexagon NPU VTCM", agentModeEnabled = false)
        assertEquals(RouteIntent.CHAT_ONLY, regularChat.intent)
        assertEquals(UserLanguage.ENGLISH, regularChat.language)
        assertNull(regularChat.directTool)
    }

    @Test
    fun zeroTokenFastPathRoutesEnglishHinglishAndHindiCommands() = runBlocking {
        val router = NeuralOsRouter()

        val enFlash = router.route("turn on flashlight please", agentModeEnabled = true)
        assertEquals(RouteIntent.DIRECT_TOOL, enFlash.intent)
        assertEquals(RouterTier.DETERMINISTIC_FAST_PATH, enFlash.tier)
        assertEquals(UserLanguage.ENGLISH, enFlash.language)
        assertEquals("toggle_flashlight", enFlash.directTool?.toolName)
        assertEquals("true", enFlash.directTool?.args?.get("enabled"))
        assertTrue(enFlash.canAutoExecute())

        val hiFlash = router.route("flashlight on karo", agentModeEnabled = true)
        assertEquals(RouteIntent.DIRECT_TOOL, hiFlash.intent)
        assertEquals(UserLanguage.HINGLISH, hiFlash.language)
        assertEquals("toggle_flashlight", hiFlash.directTool?.toolName)
        assertEquals("true", hiFlash.directTool?.args?.get("enabled"))
        assertTrue(hiFlash.canAutoExecute())

        val devFlash = router.route("फ्लैशलाइट चालू करो", agentModeEnabled = true)
        assertEquals(RouteIntent.DIRECT_TOOL, devFlash.intent)
        assertEquals(UserLanguage.HINDI_DEVANAGARI, devFlash.language)
        assertEquals("toggle_flashlight", devFlash.directTool?.toolName)
        assertEquals("true", devFlash.directTool?.args?.get("enabled"))
        assertTrue(devFlash.canAutoExecute())

        val dndOff = router.route("dnd band karo", agentModeEnabled = true)
        assertEquals(RouteIntent.DIRECT_TOOL, dndOff.intent)
        assertEquals("set_do_not_disturb", dndOff.directTool?.toolName)
        assertEquals("false", dndOff.directTool?.args?.get("enabled"))
        assertTrue(dndOff.canAutoExecute())
    }

    @Test
    fun negationsMultiStepAndExternalActionsFallThroughOrGateProperly() = runBlocking {
        val router = NeuralOsRouter()

        val negated = router.route("don't turn on flashlight", agentModeEnabled = true)
        assertEquals(RouteIntent.MULTI_STEP_AGENT, negated.intent)
        assertEquals(RouterTier.FALLBACK_LLM, negated.tier)
        assertFalse(negated.canAutoExecute())

        val question = router.route("why did flashlight turn on", agentModeEnabled = true)
        assertEquals(RouteIntent.MULTI_STEP_AGENT, question.intent)
        assertFalse(question.canAutoExecute())

        val multiStep = router.route("turn on flashlight and open Camera", agentModeEnabled = true)
        assertEquals(RouteIntent.MULTI_STEP_AGENT, multiStep.intent)
        assertFalse(multiStep.canAutoExecute())

        val smsPrompt = router.route("send sms to Mom saying hi", agentModeEnabled = true)
        assertEquals(RouteIntent.MULTI_STEP_AGENT, smsPrompt.intent)
        assertEquals(ActionRiskLevel.EXTERNAL_CONFIRM, smsPrompt.riskLevel)
        assertFalse(smsPrompt.canAutoExecute())
    }

    @Test
    fun singlePassScorerEnforcesCalibratedConfidenceAndRiskThreshold() = runBlocking {
        val lowConfRouter = NeuralOsRouter(
            neuralScorer = object : SinglePassDecisionScorer {
                override suspend fun scoreIntent(prompt: String, language: UserLanguage) = DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                    confidence = 0.80f,
                    language = language,
                    tier = RouterTier.SINGLE_PASS_NEURAL,
                    latencyMs = 4L,
                    directTool = ToolDispatchSpec("toggle_flashlight", mapOf("enabled" to "true")),
                )
            },
        )
        val lowRes = lowConfRouter.route("make the room brighter", agentModeEnabled = true)
        assertEquals(RouterTier.SINGLE_PASS_NEURAL, lowRes.tier)
        assertFalse(lowRes.canAutoExecute())

        val highConfExternalRouter = NeuralOsRouter(
            neuralScorer = object : SinglePassDecisionScorer {
                override suspend fun scoreIntent(prompt: String, language: UserLanguage) = DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.EXTERNAL_CONFIRM,
                    confidence = 0.99f,
                    language = language,
                    tier = RouterTier.SINGLE_PASS_NEURAL,
                    latencyMs = 5L,
                    directTool = ToolDispatchSpec("prepare_sms_draft", mapOf("recipient" to "Mom", "message" to "Hi")),
                )
            },
        )
        val extRes = highConfExternalRouter.route("ping mom", agentModeEnabled = true)
        assertEquals(ActionRiskLevel.EXTERNAL_CONFIRM, extRes.riskLevel)
        assertFalse(extRes.canAutoExecute())

        val calibratedOkRouter = NeuralOsRouter(
            neuralScorer = object : SinglePassDecisionScorer {
                override suspend fun scoreIntent(prompt: String, language: UserLanguage) = DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                    confidence = 0.85f,
                    language = language,
                    tier = RouterTier.SINGLE_PASS_NEURAL,
                    latencyMs = 6L,
                    directTool = ToolDispatchSpec("set_do_not_disturb", mapOf("enabled" to "true")),
                )
            },
        )
        assertTrue(calibratedOkRouter.route("focus time", agentModeEnabled = true).canAutoExecute())
    }
}
