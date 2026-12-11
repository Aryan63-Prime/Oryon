package com.oryon.ai.agent

import com.oryon.ai.memory.DeterministicHybridEmbedder
import com.oryon.ai.memory.LiteRtEmbeddingProvider
import com.oryon.ai.memory.MemoryEmbeddingProvider
import com.oryon.ai.memory.SwappableEmbeddingProvider
import java.util.LinkedHashMap
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Unified single-pass offline decision engine supporting Boolean (Yes/No), Multi-Choice,
 * and Numeric Score primitives over one shared context embedding pass and an LRU anchor cache.
 */
class OryonDecisionEngine(
    private val embedder: MemoryEmbeddingProvider = DeterministicHybridEmbedder(256),
    private val externalBackend: ExternalNeuralDecisionBackend? = null,
) {
    private val cacheLock = Any()
    private val anchorCache = object : LinkedHashMap<String, FloatArray>(256, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, FloatArray>?): Boolean =
            size > MAX_CACHED_ANCHORS
    }

    @Volatile
    private var cachedEmbedderKey: String = ""

    private fun currentBackend(): DecisionBackend {
        val isNeural = (embedder as? SwappableEmbeddingProvider)?.isExternalActive == true ||
            embedder is LiteRtEmbeddingProvider
        return if (isNeural) DecisionBackend.NEURAL_EMBEDDING else DecisionBackend.LEXICAL_EMBEDDING
    }

    private fun currentEmbedderKey(): String {
        val label = (embedder as? SwappableEmbeddingProvider)?.activeLabel ?: embedder.javaClass.simpleName
        return "$label:${embedder.dimensions}"
    }

    private fun cachedUnitVector(text: String): FloatArray {
        val key = currentEmbedderKey()
        synchronized(cacheLock) {
            if (cachedEmbedderKey != key) {
                anchorCache.clear()
                cachedEmbedderKey = key
            }
            anchorCache[text]?.let { return it }
        }
        val vec = l2Normalize(embedder.embed(text))
        synchronized(cacheLock) {
            if (cachedEmbedderKey == key) {
                anchorCache[text] = vec
            }
        }
        return vec
    }

    suspend fun evaluateBatch(
        contextText: String,
        questions: List<DecisionQuestion>,
    ): DecisionBatchResult {
        val startNs = System.nanoTime()
        if (questions.isEmpty()) {
            return DecisionBatchResult(emptyMap(), 0L, currentBackend())
        }

        val extBackend = externalBackend
        if (extBackend != null && extBackend.isAvailable) {
            val ext = runCatching { extBackend.evaluateBatch(contextText, questions) }.getOrNull()
            if (ext != null) return ext
        }

        val backend = currentBackend()
        val temperature = if (backend == DecisionBackend.NEURAL_EMBEDDING) 0.14 else 0.18
        val cleanContext = contextText.trim()
        val contextVec = if (cleanContext.isEmpty()) {
            FloatArray(embedder.dimensions)
        } else {
            l2Normalize(embedder.embed(cleanContext))
        }

        val answers = LinkedHashMap<String, DecisionAnswer>(questions.size)
        for (q in questions) {
            val qStartNs = System.nanoTime()
            val ans: DecisionAnswer = when (q) {
                is DecisionQuestion.YesNo -> scoreYesNo(q, contextVec, temperature, backend, qStartNs)
                is DecisionQuestion.MultiChoice -> scoreMultiChoice(q, contextVec, temperature, backend, qStartNs)
                is DecisionQuestion.NumericScore -> scoreNumeric(q, contextVec, temperature, backend, qStartNs)
            }
            answers[q.id] = ans
        }

        val totalMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(0L)
        return DecisionBatchResult(answers = answers, totalLatencyMs = totalMs, backend = backend)
    }

    suspend fun decideYesNo(contextText: String, question: DecisionQuestion.YesNo): DecisionAnswer.Bool =
        evaluateBatch(contextText, listOf(question)).bool(question.id)!!

    suspend fun decideChoice(contextText: String, question: DecisionQuestion.MultiChoice): DecisionAnswer.Choice =
        evaluateBatch(contextText, listOf(question)).choice(question.id)!!

    suspend fun decideScore(contextText: String, question: DecisionQuestion.NumericScore): DecisionAnswer.Score =
        evaluateBatch(contextText, listOf(question)).score(question.id)!!

    private fun maxAnchorSim(contextVec: FloatArray, anchors: List<String>): Float {
        if (anchors.isEmpty()) return 0f
        var best = Float.NEGATIVE_INFINITY
        for (a in anchors) {
            val clean = a.trim()
            if (clean.isEmpty()) continue
            val sim = cosine(contextVec, cachedUnitVector(clean))
            if (sim > best) best = sim
        }
        return if (best.isFinite()) best else 0f
    }

    private fun scoreYesNo(
        q: DecisionQuestion.YesNo,
        contextVec: FloatArray,
        temperature: Double,
        backend: DecisionBackend,
        qStartNs: Long,
    ): DecisionAnswer.Bool {
        val posSim = maxAnchorSim(contextVec, q.positiveAnchors)
        val negSim = maxAnchorSim(contextVec, q.negativeAnchors)
        val margin = posSim - negSim
        val prob = (1.0 / (1.0 + exp(-margin.toDouble() / temperature))).toFloat().coerceIn(0f, 1f)
        val latencyMs = ((System.nanoTime() - qStartNs) / 1_000_000L).coerceAtLeast(0L)
        return DecisionAnswer.Bool(
            id = q.id,
            value = prob >= q.threshold,
            probability = prob,
            margin = margin,
            backend = backend,
            latencyMs = latencyMs,
        )
    }

    private fun scoreMultiChoice(
        q: DecisionQuestion.MultiChoice,
        contextVec: FloatArray,
        temperature: Double,
        backend: DecisionBackend,
        qStartNs: Long,
    ): DecisionAnswer.Choice {
        if (q.options.isEmpty()) {
            return DecisionAnswer.Choice(q.id, null, emptyMap(), 0f, 0f, backend, 0L)
        }
        val sims = FloatArray(q.options.size)
        var maxSim = Float.NEGATIVE_INFINITY
        for (i in q.options.indices) {
            val opt = q.options[i]
            val anchors = opt.anchors.ifEmpty { listOf(opt.label) }
            val s = maxAnchorSim(contextVec, anchors)
            sims[i] = s
            if (s > maxSim) maxSim = s
        }
        var secondSim = Float.NEGATIVE_INFINITY
        var skippedMax = false
        for (s in sims) {
            if (!skippedMax && s == maxSim) {
                skippedMax = true
                continue
            }
            if (s > secondSim) secondSim = s
        }

        val exps = DoubleArray(sims.size)
        var sumExp = 0.0
        for (i in sims.indices) {
            val e = exp(((sims[i] - maxSim).toDouble()) / temperature)
            exps[i] = e
            sumExp += e
        }
        val probs = LinkedHashMap<String, Float>(sims.size)
        var bestKey: String? = null
        var bestProb = -1f
        for (i in q.options.indices) {
            val p = (exps[i] / sumExp.coerceAtLeast(1e-12)).toFloat().coerceIn(0f, 1f)
            val key = q.options[i].key
            probs[key] = p
            if (p > bestProb) {
                bestProb = p
                bestKey = key
            }
        }
        val margin = if (secondSim.isFinite()) maxSim - secondSim else maxSim
        val selected = if (bestProb >= q.minConfidence) bestKey else null
        val latencyMs = ((System.nanoTime() - qStartNs) / 1_000_000L).coerceAtLeast(0L)
        return DecisionAnswer.Choice(
            id = q.id,
            selectedKey = selected,
            probabilities = probs,
            confidence = bestProb.coerceAtLeast(0f),
            margin = margin,
            backend = backend,
            latencyMs = latencyMs,
        )
    }

    private fun scoreNumeric(
        q: DecisionQuestion.NumericScore,
        contextVec: FloatArray,
        temperature: Double,
        backend: DecisionBackend,
        qStartNs: Long,
    ): DecisionAnswer.Score {
        val highSim = maxAnchorSim(contextVec, q.highAnchors)
        val lowSim = maxAnchorSim(contextVec, q.lowAnchors)
        val norm = (1.0 / (1.0 + exp(-((highSim - lowSim).toDouble()) / (temperature * 1.5))))
            .toFloat()
            .coerceIn(0f, 1f)
        val scaled = q.minScore + norm * (q.maxScore - q.minScore)
        val latencyMs = ((System.nanoTime() - qStartNs) / 1_000_000L).coerceAtLeast(0L)
        return DecisionAnswer.Score(
            id = q.id,
            score = scaled,
            normalized = norm,
            backend = backend,
            latencyMs = latencyMs,
        )
    }

    companion object {
        private const val MAX_CACHED_ANCHORS = 512

        internal fun l2Normalize(vec: FloatArray): FloatArray {
            var sumSq = 0.0
            for (v in vec) {
                if (v.isFinite()) sumSq += (v * v).toDouble()
            }
            val norm = sqrt(sumSq)
            if (norm <= 1e-12) return FloatArray(vec.size)
            val inv = (1.0 / norm).toFloat()
            return FloatArray(vec.size) { i ->
                val v = vec[i]
                if (v.isFinite()) v * inv else 0f
            }
        }

        internal fun cosine(a: FloatArray, b: FloatArray): Float {
            val n = minOf(a.size, b.size)
            var sum = 0f
            for (i in 0 until n) sum += a[i] * b[i]
            return if (sum.isFinite()) sum.coerceIn(-1f, 1f) else 0f
        }
    }
}
