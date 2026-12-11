package com.oryon.ai

import com.oryon.ai.agent.SafeMathEvaluator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ProductionHardeningTest {

    @Test
    fun slidingWindowTrimmerEnforces70PercentTokenBudgetAndOrder() {
        val longTurns = (1..20).map { idx ->
            LiteRtHistoryTurn(
                userPrompt = "Question $idx " + "word ".repeat(60),
                assistantReply = "Answer $idx " + "reply ".repeat(60),
            )
        }
        val trimmed = NpuLiteRtEngine.trimHistoryToTokenBudget(
            history = longTurns,
            maxNumTokens = 2048,
            reservedPromptAndSystemTokens = 300,
        )
        assertTrue(trimmed.isNotEmpty())
        assertTrue(trimmed.size < longTurns.size)
        // Must preserve chronological suffix (newest turns kept last)
        assertTrue(trimmed.last().userPrompt.startsWith("Question 20"))

        val estimatedTotal = trimmed.sumOf {
            NpuLiteRtEngine.estimateTokenCount(it.userPrompt) +
                NpuLiteRtEngine.estimateTokenCount(it.assistantReply) + 8
        } + 300
        assertTrue(
            "Expected $estimatedTotal tokens <= 70% budget (~1433)",
            estimatedTotal <= (2048 * 0.70).toInt() + 16,
        )
    }

    @Test
    fun detectsContextOverflowErrorsAccurately() {
        assertTrue(NpuLiteRtEngine.isContextOverflowError(IllegalStateException("KV_CACHE overflow at max_num_tokens=4096")))
        assertTrue(NpuLiteRtEngine.isContextOverflowError(RuntimeException("wrapper", IllegalArgumentException("Context length exceeded"))))
        assertFalse(NpuLiteRtEngine.isContextOverflowError(IllegalStateException("Camera flash in use")))
    }

    @Test
    fun chatSessionStoreRecoversIntactSessionsAroundCorruptEntries() {
        val corruptPayload = """
            [
              {
                "id": "valid-1",
                "title": "First chat",
                "updatedAtMs": 1000,
                "messages": [
                  {"isUser": true, "text": "Hello"},
                  "corrupt_message_string",
                  {"isUser": false, "text": "Hi there!"}
                ]
              },
              "not_a_json_object",
              {"id": "", "title": "Broken empty id", "messages": []},
              {"id": "no-messages", "title": "Missing array"},
              {
                "id": "valid-2",
                "title": "Second chat",
                "updatedAtMs": 2000,
                "modelName": "gemma-4.litertlm",
                "acceleratorName": "Hexagon HTP V79",
                "status": "INVALID_ENUM_STATUS",
                "messages": [
                  {"isUser": true, "text": "Battery?"},
                  {"isUser": false, "text": "84%"}
                ]
              }
            ]
        """.trimIndent()

        val recovered = ChatSessionStore.parseSessionsFromJson(corruptPayload)
        assertEquals(2, recovered.size)
        assertEquals("valid-2", recovered[0].id)
        assertEquals(2, recovered[0].messages.size)
        assertEquals("valid-1", recovered[1].id)
        assertEquals(2, recovered[1].messages.size)
        assertTrue(ChatSessionStore.parseSessionsFromJson("<<<totally corrupt json>>>").isEmpty())
    }

    @Test
    fun safeMathEvaluatorHandlesEdgeCasesAndDivisionByZero() {
        assertEquals(441.0, SafeMathEvaluator.evaluate("18% of 2450"), 1e-6)
        assertEquals(21.0, SafeMathEvaluator.evaluate("sqrt(144) + 3^2"), 1e-6)
        assertEquals(400.0, SafeMathEvaluator.evaluate("1,200 ÷ 3"), 1e-6)

        val divZero = runCatching { SafeMathEvaluator.evaluate("10 / (5 - 5)") }
        assertTrue(divZero.isFailure)

        val modZero = runCatching { SafeMathEvaluator.evaluate("10 % 0") }
        assertTrue(modZero.isFailure)

        val negSqrt = runCatching { SafeMathEvaluator.evaluate("sqrt(-9)") }
        assertTrue(negSqrt.isFailure)

        val emptyExpr = runCatching { SafeMathEvaluator.evaluate("   ") }
        assertTrue(emptyExpr.isFailure)

        val badSyntax = runCatching { SafeMathEvaluator.evaluate("(2 + 3") }
        assertTrue(badSyntax.isFailure)

        val unknownIdent = runCatching { SafeMathEvaluator.evaluate("foo + 2") }
        assertTrue(unknownIdent.isFailure)
    }

    @Test
    fun safeMathEvaluatorSupportsScientificNotationUnaryPowerAndNegZeroFormat() {
        assertEquals(1e-5, SafeMathEvaluator.evaluate("1e-5"), 1e-12)
        assertEquals(5000.0, SafeMathEvaluator.evaluate("2.5E+3 * 2"), 1e-9)
        assertEquals(-4.0, SafeMathEvaluator.evaluate("-2^2"), 1e-9)
        assertEquals(4.0, SafeMathEvaluator.evaluate("(-2)^2"), 1e-9)
        assertEquals(0.25, SafeMathEvaluator.evaluate("2^-2"), 1e-9)
        assertEquals("0", SafeMathEvaluator.formatNumber(-0.0))
        assertEquals("0", SafeMathEvaluator.formatNumber(-1e-14))
        assertEquals("-1e-9", SafeMathEvaluator.formatNumber(-1e-9))
    }

    @Test
    fun cachedModelSpecRoundTripsCleanlyAndRejectsInvalidJson() {
        val original = CachedModelSpec(
            isLiteRt = true,
            modelPath = "/data/user/0/com.oryon.ai/files/imported_model.litertlm",
            tokenizerPath = "",
            displayTitle = "gemma-4-E2B-it qualcomm sm87",
            modelFileName = "gemma-4-E2B-it_qualcomm_sm8750.litertlm",
            sizeLabel = "2.81 GB",
            isGguf = false,
            maxCtx = 4096,
            cacheKey = "content://downloads/gemma|gemma-4-E2B-it_qualcomm_sm8750.litertlm|3016294400",
            preferredLiteRtMode = LiteRtBackendMode.NPU,
            preferredRustMode = 0,
        )
        val restored = parseModelSpecJson(serializeModelSpecJson(original))
        assertEquals(original, restored)
        assertNull(parseModelSpecJson("not-json"))
        assertNull(parseModelSpecJson("""{"isLiteRt":true}"""))
    }
}
