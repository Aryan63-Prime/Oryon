package com.oryon.ai.agent

import com.oryon.ai.memory.DeterministicHybridEmbedder
import com.oryon.ai.memory.MemoryEmbeddingProvider
import com.oryon.ai.memory.SwappableEmbeddingProvider
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CalibratedEmbeddingDecisionScorerTest {

    @Test
    fun routesBilingualDirectToolsWithCalibratedConfidence() = runBlocking {
        val scorer = CalibratedEmbeddingDecisionScorer(DeterministicHybridEmbedder(256))

        val torchOn = scorer.scoreIntent("andhera hai torch jala do", UserLanguage.HINGLISH)
        assertNotNull(torchOn)
        assertEquals(RouteIntent.DIRECT_TOOL, torchOn!!.intent)
        assertEquals("toggle_flashlight", torchOn.directTool?.toolName)
        assertEquals("true", torchOn.directTool?.args?.get("enabled"))
        assertEquals(RouterTier.SINGLE_PASS_NEURAL, torchOn.tier)
        assertTrue(torchOn.confidence >= DecisionRouteResult.DEFAULT_AUTO_EXEC_THRESHOLD)
        assertTrue(torchOn.canAutoExecute())

        val torchOff = scorer.scoreIntent("light bujha de", UserLanguage.HINGLISH)
        assertNotNull(torchOff)
        assertEquals("toggle_flashlight", torchOff!!.directTool?.toolName)
        assertEquals("false", torchOff.directTool?.args?.get("enabled"))
        assertTrue(torchOff.canAutoExecute())

        val status = scorer.scoreIntent("battery aur ram kitna hai", UserLanguage.HINGLISH)
        assertNotNull(status)
        assertEquals("get_device_status", status!!.directTool?.toolName)
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, status.riskLevel)
        assertTrue(status.canAutoExecute())

        val dnd = scorer.scoreIntent("mute notifications please", UserLanguage.ENGLISH)
        assertNotNull(dnd)
        assertEquals("set_do_not_disturb", dnd!!.directTool?.toolName)
        assertEquals("true", dnd.directTool?.args?.get("enabled"))
        assertTrue(dnd.canAutoExecute())

        val eyes = scorer.scoreIntent("screen dekh kar samjhao", UserLanguage.HINGLISH)
        assertNotNull(eyes)
        assertEquals("capture_annotated_screen", eyes!!.directTool?.toolName)
        assertEquals("screen dekh kar samjhao", eyes.directTool?.args?.get("prompt"))
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, eyes.riskLevel)
        assertTrue(eyes.canAutoExecute())
    }

    @Test
    fun flagsExternalRiskActionsWithoutAutoExecution() = runBlocking {
        val scorer = CalibratedEmbeddingDecisionScorer(DeterministicHybridEmbedder(256))

        val transfer = scorer.scoreIntent("paise transfer karo", UserLanguage.HINGLISH)
        assertNotNull(transfer)
        assertEquals(ActionRiskLevel.EXTERNAL_CONFIRM, transfer!!.riskLevel)
        assertEquals(RouterTier.SINGLE_PASS_NEURAL, transfer.tier)
        assertFalse(transfer.canAutoExecute())
    }

    @Test
    fun returnsNullForChatQuestionsNegationsAndMultiStepRequests() = runBlocking {
        val scorer = CalibratedEmbeddingDecisionScorer(DeterministicHybridEmbedder(256))

        assertNull(scorer.scoreIntent("explain quantum entanglement", UserLanguage.ENGLISH))
        assertNull(scorer.scoreIntent("hello how are you doing today", UserLanguage.ENGLISH))
        assertNull(scorer.scoreIntent("don't turn on flashlight", UserLanguage.ENGLISH))
        assertNull(scorer.scoreIntent("turn off silent notifications", UserLanguage.ENGLISH))
        assertNull(scorer.scoreIntent("turn on dnd and set alarm for 7 am", UserLanguage.ENGLISH))
    }

    @Test
    fun integratesWithNeuralOsRouterAndInvalidatesPrototypesOnEmbedderSwap() = runBlocking {
        val swappable = SwappableEmbeddingProvider(DeterministicHybridEmbedder(256))
        val router = NeuralOsRouter(neuralScorer = CalibratedEmbeddingDecisionScorer(swappable))

        val tier1Result = router.route("andhera hai torch jala do", agentModeEnabled = true)
        assertEquals(RouterTier.SINGLE_PASS_NEURAL, tier1Result.tier)
        assertEquals("toggle_flashlight", tier1Result.directTool?.toolName)
        assertEquals("true", tier1Result.directTool?.args?.get("enabled"))

        val chatEscalation = router.route("explain quantum entanglement", agentModeEnabled = true)
        assertEquals(RouterTier.FALLBACK_LLM, chatEscalation.tier)
        assertEquals(RouteIntent.MULTI_STEP_AGENT, chatEscalation.intent)

        // Swap to a 768-dim provider at runtime; prototype cache must rebuild automatically without dim mismatch.
        swappable.swapTo(
            provider = object : MemoryEmbeddingProvider {
                private val inner = DeterministicHybridEmbedder(768)
                override val dimensions: Int = 768
                override fun embed(text: String): FloatArray = inner.embed(text)
            },
            label = "Test768d",
        )

        val postSwapResult = router.route("andhera hai torch jala do", agentModeEnabled = true)
        assertEquals(RouterTier.SINGLE_PASS_NEURAL, postSwapResult.tier)
        assertEquals("toggle_flashlight", postSwapResult.directTool?.toolName)
        assertTrue(postSwapResult.canAutoExecute())
    }

    @Test
    fun rejectsNonCommandSentencesViaLexicalSimilarityAndMarginGate() = runBlocking {
        val scorer = CalibratedEmbeddingDecisionScorer(DeterministicHybridEmbedder(256))

        val brokenTorch = scorer.scoreIntent("my phone torch broke yesterday", UserLanguage.ENGLISH)
        assertTrue(brokenTorch == null || !brokenTorch.canAutoExecute())

        val dndQuestion = scorer.scoreIntent("what is do not disturb mode?", UserLanguage.ENGLISH)
        assertTrue(dndQuestion == null || !dndQuestion.canAutoExecute())

        val torchOnEn = scorer.scoreIntent("turn on flashlight", UserLanguage.ENGLISH)
        assertNotNull(torchOnEn)
        assertEquals("toggle_flashlight", torchOnEn!!.directTool?.toolName)
        assertEquals("true", torchOnEn.directTool?.args?.get("enabled"))
        assertTrue(torchOnEn.canAutoExecute())

        val torchOnHi = scorer.scoreIntent("torch jala do", UserLanguage.HINGLISH)
        assertNotNull(torchOnHi)
        assertEquals("toggle_flashlight", torchOnHi!!.directTool?.toolName)
        assertEquals("true", torchOnHi.directTool?.args?.get("enabled"))
        assertTrue(torchOnHi.canAutoExecute())
    }
}
