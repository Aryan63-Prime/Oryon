package com.oryon.ai.agent

import android.graphics.Rect
import android.os.PowerManager
import com.oryon.ai.memory.DeterministicHybridEmbedder
import com.oryon.ai.memory.MemoryEmbeddingProvider
import com.oryon.ai.memory.NotificationCategory
import com.oryon.ai.memory.SmartNotificationClassifier
import com.oryon.ai.memory.SwappableEmbeddingProvider
import com.oryon.ai.runtime.AdaptiveThinkingEscalator
import com.oryon.ai.runtime.SiliconThermalTier
import com.oryon.ai.runtime.ThermalSiliconConductor
import com.oryon.ai.runtime.ThinkingPolicyMode
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OryonDecisionEngineTest {

    private fun testRect(): Rect = runCatching { Rect(0, 0, 100, 40) }.getOrElse {
        val unsafeCls = Class.forName("sun.misc.Unsafe")
        val f = unsafeCls.getDeclaredField("theUnsafe").apply { isAccessible = true }
        val unsafe = f.get(null)
        val alloc = unsafeCls.getMethod("allocateInstance", Class::class.java)
        alloc.invoke(unsafe, Rect::class.java) as Rect
    }

    @Test
    fun evaluatesBatchBooleanChoiceAndScoreInSinglePassWithCalibratedBounds() = runBlocking {
        var contextEmbedCalls = 0
        val delegate = DeterministicHybridEmbedder(256)
        val countingEmbedder = object : MemoryEmbeddingProvider {
            override val dimensions: Int = delegate.dimensions
            override fun embed(text: String): FloatArray {
                if (text.startsWith("Deploy service")) contextEmbedCalls++
                return delegate.embed(text)
            }
        }
        val engine = OryonDecisionEngine(countingEmbedder)

        val boolQ = DecisionQuestion.YesNo(
            id = "should_deploy",
            prompt = "Should we deploy?",
            positiveAnchors = listOf("all tests passing production ready verified safe"),
            negativeAnchors = listOf("build failing broken crash blocked unsafe"),
            threshold = 0.58f,
        )
        val strictBoolQ = boolQ.copy(id = "should_deploy_strict", threshold = 0.99f)
        val choiceQ = DecisionQuestion.MultiChoice(
            id = "target_chip",
            prompt = "Choose accelerator",
            options = listOf(
                DecisionOption("npu", "Hexagon NPU", listOf("hexagon npu v79 quantized low power")),
                DecisionOption("gpu", "Adreno GPU", listOf("adreno gpu vulkan shader")),
                DecisionOption("cpu", "Oryon CPU", listOf("oryon arm64 cpu fallback")),
            ),
            minConfidence = 0.35f,
        )
        val scoreQ = DecisionQuestion.NumericScore(
            id = "readiness_score",
            prompt = "Rate readiness",
            lowAnchors = listOf("failing tests critical regression broken"),
            highAnchors = listOf("all tests passing production ready hexagon npu verified"),
            minScore = 0f,
            maxScore = 10f,
        )

        val batch = engine.evaluateBatch(
            contextText = "Deploy service on hexagon npu v79 with all tests passing and production ready",
            questions = listOf(boolQ, strictBoolQ, choiceQ, scoreQ),
        )

        assertEquals(1, contextEmbedCalls)

        val b1 = batch.bool("should_deploy")!!
        val b2 = batch.bool("should_deploy_strict")!!
        assertTrue(b1.value)
        assertTrue(b1.probability > 0.58f)
        assertFalse(b2.value)

        val ch = batch.choice("target_chip")!!
        assertEquals("npu", ch.selectedKey)
        val probSum = ch.probabilities.values.sum()
        assertEquals(1.0f, probSum, 0.01f)

        val sc = batch.score("readiness_score")!!
        assertTrue(sc.score in 0f..10f)
        assertTrue(sc.score > 5f)
    }

    @Test
    fun smartNotificationShieldDropsPromoAndPrivacySecretsBeforeIndexing() = runBlocking {
        val classifier = SmartNotificationClassifier(OryonDecisionEngine(DeterministicHybridEmbedder(256)))

        val promo = classifier.classify(
            text = "Flat 50% OFF mega sale! Use coupon code SAVE50",
            sourcePackage = "com.shop.app",
        )
        assertEquals(NotificationCategory.PROMO_SPAM, promo.category)
        assertFalse(promo.shouldIndex)

        val otp = classifier.classify(
            text = "482910 is your login code",
            sourcePackage = "com.example.auth",
        )
        assertFalse(otp.shouldIndex)

        val delivery = classifier.classify(
            text = "Amazon parcel out for delivery arriving today",
            sourcePackage = "in.amazon.mShop.android.shopping",
        )
        assertEquals(NotificationCategory.DELIVERY_TRAVEL, delivery.category)
        assertTrue(delivery.shouldIndex)
    }

    @Test
    fun adaptiveThinkingEscalatorEnforcesThermalSupremacyAndComplexityRouting() = runBlocking {
        val escalator = AdaptiveThinkingEscalator(OryonDecisionEngine(DeterministicHybridEmbedder(256)))
        val optimal = ThermalSiliconConductor.computeBudget(0.20f, PowerManager.THERMAL_STATUS_NONE)
        val throttled = ThermalSiliconConductor.computeBudget(0.90f, PowerManager.THERMAL_STATUS_SEVERE)

        assertEquals(SiliconThermalTier.OPTIMAL, optimal.tier)
        assertEquals(SiliconThermalTier.THROTTLED, throttled.tier)
        assertFalse(throttled.allowThinkingMode)

        val throttledAuto = escalator.decide(
            prompt = "Prove this deadlock algorithm step by step",
            thermalBudget = throttled,
            policy = ThinkingPolicyMode.AUTO,
        )
        assertFalse(throttledAuto.enableThinking)

        val throttledForced = escalator.decide(
            prompt = "Prove this deadlock algorithm step by step",
            thermalBudget = throttled,
            policy = ThinkingPolicyMode.ALWAYS_ON,
        )
        assertFalse(throttledForced.enableThinking)

        val casual = escalator.decide(
            prompt = "hi hello",
            thermalBudget = optimal,
            policy = ThinkingPolicyMode.AUTO,
        )
        assertFalse(casual.enableThinking)

        val complex = escalator.decide(
            prompt = "Debug this coroutine race condition step by step",
            thermalBudget = optimal,
            policy = ThinkingPolicyMode.AUTO,
        )
        assertTrue(complex.enableThinking)
    }

    @Test
    fun uiActionVerifierDetectsUnchangedStateVsVerifiedTransition() = runBlocking {
        val verifier = UiActionVerifier(OryonDecisionEngine(DeterministicHybridEmbedder(256)))
        val r = testRect()

        val snapBefore = ActiveScreenSnapshot(
            enabled = true,
            packageName = "com.whatsapp",
            nodes = listOf(
                IndexedScreenNode(0, "Input", "Type a message", r, clickable = true, scrollable = false, editable = true, packageName = "com.whatsapp"),
                IndexedScreenNode(1, "Button", "Send", r, clickable = true, scrollable = false, editable = false, packageName = "com.whatsapp"),
            ),
        )

        val noOp = verifier.verifyAction("Tap [1] Button \"Send\"", snapBefore, snapBefore)
        assertFalse(noOp.stateChanged)
        assertFalse(noOp.verified)

        val snapAfterSent = ActiveScreenSnapshot(
            enabled = true,
            packageName = "com.whatsapp",
            nodes = listOf(
                IndexedScreenNode(0, "Input", "Type a message", r, clickable = true, scrollable = false, editable = true, packageName = "com.whatsapp"),
                IndexedScreenNode(1, "Text", "Message sent", r, clickable = false, scrollable = false, editable = false, packageName = "com.whatsapp"),
            ),
        )
        val verifiedSent = verifier.verifyAction("Tap Send", snapBefore, snapAfterSent)
        assertTrue(verifiedSent.stateChanged)
        assertTrue(verifiedSent.verified)

        val snapSwitchedApp = ActiveScreenSnapshot(
            enabled = true,
            packageName = "com.android.settings",
            nodes = listOf(
                IndexedScreenNode(0, "Heading", "Network & internet", r, clickable = false, scrollable = false, editable = false, packageName = "com.android.settings"),
            ),
        )
        val verifiedSwitch = verifier.verifyAction("Open Settings", snapBefore, snapSwitchedApp)
        assertTrue(verifiedSwitch.stateChanged)
        assertTrue(verifiedSwitch.verified)
    }

    @Test
    fun slashRegistryParsesDecideYesNoChoiceAndScoreCommands() {
        val now = System.nanoTime()

        val yesNo = SlashCommandRegistry.parse("/decide Should I deploy now?", UserLanguage.ENGLISH, now)
        assertNotNull(yesNo)
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, yesNo!!.riskLevel)
        assertTrue(yesNo.canAutoExecute())
        assertEquals(RouterTier.SLASH_COMMAND, yesNo.tier)
        assertEquals("local_decide", yesNo.directTool?.toolName)
        assertEquals("yesno", yesNo.directTool?.args?.get("mode"))
        assertEquals("Should I deploy now?", yesNo.directTool?.args?.get("prompt"))

        val choice = SlashCommandRegistry.parse(
            "/decide Pick backend | Hexagon NPU, Adreno GPU, CPU",
            UserLanguage.ENGLISH,
            now,
        )
        assertNotNull(choice)
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, choice!!.riskLevel)
        assertTrue(choice.canAutoExecute())
        assertEquals("local_decide", choice.directTool?.toolName)
        assertEquals("choice", choice.directTool?.args?.get("mode"))
        assertEquals("Pick backend", choice.directTool?.args?.get("prompt"))
        assertEquals("Hexagon NPU,Adreno GPU,CPU", choice.directTool?.args?.get("options"))

        val score = SlashCommandRegistry.parse("/decide score Code quality of this PR", UserLanguage.ENGLISH, now)
        assertNotNull(score)
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, score!!.riskLevel)
        assertTrue(score.canAutoExecute())
        assertEquals("local_decide", score.directTool?.toolName)
        assertEquals("score", score.directTool?.args?.get("mode"))
        assertEquals("Code quality of this PR", score.directTool?.args?.get("prompt"))
    }

    @Test
    fun anchorCacheInvalidatesCleanlyWhenSwappableEmbedderChanges() = runBlocking {
        val swappable = SwappableEmbeddingProvider(DeterministicHybridEmbedder(256))
        val engine = OryonDecisionEngine(swappable)
        val q = DecisionQuestion.YesNo(
            id = "cache_check",
            prompt = "Proceed?",
            positiveAnchors = listOf("go ahead confirm proceed"),
            negativeAnchors = listOf("cancel abort stop"),
        )
        val first = engine.decideYesNo("go ahead confirm", q)
        assertEquals(DecisionBackend.LEXICAL_EMBEDDING, first.backend)

        swappable.swapTo(
            provider = object : MemoryEmbeddingProvider {
                private val inner = DeterministicHybridEmbedder(384)
                override val dimensions: Int = 384
                override fun embed(text: String): FloatArray = inner.embed(text)
            },
            label = "Test384d",
        )
        val second = engine.decideYesNo("go ahead confirm", q)
        assertEquals(DecisionBackend.NEURAL_EMBEDDING, second.backend)
        assertTrue(second.probability > 0.58f)
    }
}
