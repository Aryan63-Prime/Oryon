package com.oryon.ai.agent

import com.oryon.ai.memory.DeterministicHybridEmbedder
import com.oryon.ai.memory.LiteRtEmbeddingProvider
import com.oryon.ai.memory.MemoryEmbeddingProvider
import com.oryon.ai.memory.SwappableEmbeddingProvider
import kotlin.math.exp

/**
 * Calibrated Tier-1 single-pass neural decision scorer.
 *
 * Computes cosine similarities against bilingual (English / Hinglish / Devanagari Hindi) intent
 * prototypes using [embedder], applies temperature-scaled softmax calibration, and gates
 * execution on [autoExecThreshold] and risk level:
 * - Ambiguous, low-similarity, negated, multi-step, or [RouteIntent.CHAT_ONLY] prompts return
 *   `null` so [NeuralOsRouter] escalates cleanly to the NPU LLM / ReAct agent.
 * - High-confidence external-risk requests emit [ActionRiskLevel.EXTERNAL_CONFIRM] with
 *   `canAutoExecute() == false`.
 */
class CalibratedEmbeddingDecisionScorer(
    private val embedder: MemoryEmbeddingProvider = DeterministicHybridEmbedder(),
    private val temperature: Float = DEFAULT_TEMPERATURE,
    private val autoExecThreshold: Float = DecisionRouteResult.DEFAULT_AUTO_EXEC_THRESHOLD,
    private val minCosineSimilarity: Float = DEFAULT_MIN_COSINE_SIMILARITY,
) : SinglePassDecisionScorer {

    private data class IntentPrototype(
        val id: String,
        val intent: RouteIntent,
        val riskLevel: ActionRiskLevel,
        val directTool: ToolDispatchSpec?,
        val exemplars: List<String>,
    )

    private val protoLock = Any()

    @Volatile
    private var cachedStamp: String = ""

    @Volatile
    private var cachedExemplarVectors: List<List<FloatArray>> = emptyList()

    override suspend fun scoreIntent(
        prompt: String,
        language: UserLanguage,
    ): DecisionRouteResult? {
        val startNs = System.nanoTime()
        val input = prompt.trim()
        if (input.length < 3) return null

        val words = input.split(WHITESPACE_REGEX).filter { it.isNotEmpty() }
        if (words.isEmpty() || words.size > MAX_TIER1_WORDS) return null

        if (NEGATION_OR_QUESTION_REGEX.containsMatchIn(input) ||
            MULTI_STEP_CONJUNCTION_REGEX.containsMatchIn(input)
        ) {
            return null
        }

        val protoVectors = getOrBuildPrototypeVectors()
        if (protoVectors.size != PROTOTYPES.size) return null

        val queryVec = embedder.embed(input)
        if (queryVec.isEmpty()) return null

        val maxSims = FloatArray(PROTOTYPES.size)
        var globalMaxSim = Float.NEGATIVE_INFINITY
        for (i in PROTOTYPES.indices) {
            var bestClassSim = Float.NEGATIVE_INFINITY
            for (exVec in protoVectors[i]) {
                val sim = DeterministicHybridEmbedder.cosineSimilarity(queryVec, exVec)
                if (sim.isFinite() && sim > bestClassSim) {
                    bestClassSim = sim
                }
            }
            if (!bestClassSim.isFinite()) bestClassSim = 0.0f
            maxSims[i] = bestClassSim
            if (bestClassSim > globalMaxSim) {
                globalMaxSim = bestClassSim
            }
        }

        if (!globalMaxSim.isFinite() || globalMaxSim < minCosineSimilarity) {
            return null
        }

        var secondBestSim = Float.NEGATIVE_INFINITY
        var seenBest = false
        for (s in maxSims) {
            if (!seenBest && s == globalMaxSim) {
                seenBest = true
                continue
            }
            if (s > secondBestSim) {
                secondBestSim = s
            }
        }
        val isExternalNeural = (embedder as? SwappableEmbeddingProvider)?.isExternalActive == true ||
            embedder is LiteRtEmbeddingProvider
        if (!isExternalNeural) {
            val margin = if (secondBestSim.isFinite()) globalMaxSim - secondBestSim else globalMaxSim
            if (globalMaxSim < MIN_LEXICAL_TOP_SIMILARITY || margin < MIN_LEXICAL_TOP_MARGIN) {
                return null
            }
        }

        val invTemp = 1.0 / temperature.coerceAtLeast(0.05f).toDouble()
        val exps = DoubleArray(PROTOTYPES.size)
        var expSum = 0.0
        for (i in PROTOTYPES.indices) {
            val e = exp(((maxSims[i] - globalMaxSim).toDouble()) * invTemp)
            exps[i] = e
            expSum += e
        }
        if (expSum <= 0.0 || !expSum.isFinite()) return null

        var bestIdx = 0
        var bestProb = -1.0
        var secondProb = 0.0
        for (i in PROTOTYPES.indices) {
            val p = exps[i] / expSum
            if (p > bestProb) {
                secondProb = if (bestProb > secondProb) bestProb else secondProb
                bestProb = p
                bestIdx = i
            } else if (p > secondProb) {
                secondProb = p
            }
        }

        val decisive = if ((bestProb + secondProb) > 1e-9) {
            bestProb / (bestProb + secondProb)
        } else {
            bestProb
        }
        val calibratedConfidence = (0.60 * bestProb + 0.40 * decisive)
            .toFloat()
            .coerceIn(0.0f, 0.99f)

        val winner = PROTOTYPES[bestIdx]
        if (winner.intent == RouteIntent.CHAT_ONLY) {
            return null
        }
        if (calibratedConfidence < autoExecThreshold) {
            return null
        }

        val toolArgs = if (winner.directTool?.toolName == "capture_annotated_screen") {
            mapOf("prompt" to input)
        } else {
            winner.directTool?.args ?: emptyMap()
        }
        val dispatchSpec = winner.directTool?.copy(args = toolArgs)

        return DecisionRouteResult(
            intent = winner.intent,
            riskLevel = winner.riskLevel,
            confidence = calibratedConfidence,
            language = language,
            tier = RouterTier.SINGLE_PASS_NEURAL,
            latencyMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(0L),
            directTool = dispatchSpec,
            normalizedPrompt = input,
            rationale = "Calibrated Tier-1 match (${winner.id}, sim=${"%.2f".format(globalMaxSim)})",
        )
    }

    private fun getOrBuildPrototypeVectors(): List<List<FloatArray>> {
        val currentStamp = (embedder as? SwappableEmbeddingProvider)?.activeLabel
            ?: "static_${embedder.javaClass.name}_${embedder.dimensions}"
        val existing = cachedExemplarVectors
        if (cachedStamp == currentStamp && existing.size == PROTOTYPES.size) {
            return existing
        }
        return synchronized(protoLock) {
            val againStamp = (embedder as? SwappableEmbeddingProvider)?.activeLabel
                ?: "static_${embedder.javaClass.name}_${embedder.dimensions}"
            if (cachedStamp == againStamp && cachedExemplarVectors.size == PROTOTYPES.size) {
                return@synchronized cachedExemplarVectors
            }
            val built = PROTOTYPES.map { proto ->
                proto.exemplars.map { exemplar -> embedder.embed(exemplar) }
            }
            cachedExemplarVectors = built
            cachedStamp = againStamp
            built
        }
    }

    companion object {
        const val DEFAULT_TEMPERATURE = 0.12f
        const val DEFAULT_MIN_COSINE_SIMILARITY = 0.45f
        const val MIN_LEXICAL_TOP_SIMILARITY = 0.55f
        const val MIN_LEXICAL_TOP_MARGIN = 0.12f
        private const val MAX_TIER1_WORDS = 16
        private val WHITESPACE_REGEX = Regex("\\s+")

        private val NEGATION_OR_QUESTION_REGEX = Regex(
            "\\b(mat|nahi|never|don't|didn't|won't|do\\s+not\\s+(?:turn|switch|enable|disable|send)|how\\s+(?:do|to|does)|why\\s+(?:is|did|does)|explain)\\b" +
                "|(?:मत|नहीं|कैसे|क्यों)",
            RegexOption.IGNORE_CASE,
        )
        private val MULTI_STEP_CONJUNCTION_REGEX = Regex(
            "(?:\\b(?:and|then|aur)\\b|,)\\s*.*\\b(open|set|alarm|dnd|send|sms|message|battery|status|screen|read|tap|click|check|kholo|bhejo|lagao|batao)\\b",
            RegexOption.IGNORE_CASE,
        )

        private val PROTOTYPES: List<IntentPrototype> = listOf(
            IntentPrototype(
                id = "flash_on",
                intent = RouteIntent.DIRECT_TOOL,
                riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                directTool = ToolDispatchSpec("toggle_flashlight", mapOf("enabled" to "true")),
                exemplars = listOf(
                    "turn on flashlight",
                    "torch on",
                    "light jala do",
                    "torch jala do",
                    "andhera hai light jala do",
                    "टॉर्च जलाओ",
                    "फ्लैशलाइट चालू करो",
                ),
            ),
            IntentPrototype(
                id = "flash_off",
                intent = RouteIntent.DIRECT_TOOL,
                riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                directTool = ToolDispatchSpec("toggle_flashlight", mapOf("enabled" to "false")),
                exemplars = listOf(
                    "turn off flashlight",
                    "torch off",
                    "light band karo",
                    "light bujha do",
                    "torch band kar do",
                    "टॉर्च बंद करो",
                ),
            ),
            IntentPrototype(
                id = "dnd_on",
                intent = RouteIntent.DIRECT_TOOL,
                riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                directTool = ToolDispatchSpec("set_do_not_disturb", mapOf("enabled" to "true")),
                exemplars = listOf(
                    "enable do not disturb",
                    "mute notifications",
                    "silence phone notifications",
                    "dnd chalu karo",
                    "phone silent karo",
                    "साइलेंट मोड चालू करो",
                ),
            ),
            IntentPrototype(
                id = "dnd_off",
                intent = RouteIntent.DIRECT_TOOL,
                riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                directTool = ToolDispatchSpec("set_do_not_disturb", mapOf("enabled" to "false")),
                exemplars = listOf(
                    "disable do not disturb",
                    "unmute alert sounds",
                    "dnd band karo",
                    "साइलेंट मोड बंद करो",
                ),
            ),
            IntentPrototype(
                id = "device_status",
                intent = RouteIntent.DIRECT_TOOL,
                riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                directTool = ToolDispatchSpec("get_device_status"),
                exemplars = listOf(
                    "check battery and ram",
                    "device status",
                    "battery kitna percent hai",
                    "battery ram kitna bacha hai",
                    "बैटरी स्टेटस दिखाओ",
                ),
            ),
            IntentPrototype(
                id = "screen_read",
                intent = RouteIntent.DIRECT_TOOL,
                riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                directTool = ToolDispatchSpec("read_active_screen"),
                exemplars = listOf(
                    "read active screen",
                    "what is on my screen",
                    "screen par kya likha hai",
                    "read screen text",
                    "स्क्रीन पर क्या है",
                ),
            ),
            IntentPrototype(
                id = "eyes_capture",
                intent = RouteIntent.DIRECT_TOOL,
                riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                directTool = ToolDispatchSpec("capture_annotated_screen"),
                exemplars = listOf(
                    "look at my screen with vision",
                    "capture annotated screen",
                    "screen dekh kar batao",
                    "dual eyes screen vision",
                ),
            ),
            IntentPrototype(
                id = "external_risk",
                intent = RouteIntent.MULTI_STEP_AGENT,
                riskLevel = ActionRiskLevel.EXTERNAL_CONFIRM,
                directTool = null,
                exemplars = listOf(
                    "send sms message",
                    "transfer money via upi",
                    "paise transfer karo",
                    "delete all files",
                    "whatsapp par message bhejo",
                    "पैसे भेजो",
                ),
            ),
            IntentPrototype(
                id = "chat_general",
                intent = RouteIntent.CHAT_ONLY,
                riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                directTool = null,
                exemplars = listOf(
                    "explain quantum entanglement",
                    "write a python function",
                    "tell me a bedtime story",
                    "summarize the history of india",
                    "कविता सुनाओ",
                    "what is the capital of france",
                ),
            ),
        )
    }
}
