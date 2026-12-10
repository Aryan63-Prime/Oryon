package com.oryon.ai.memory

import kotlin.math.sqrt

interface MemoryEmbeddingProvider {
    val dimensions: Int
    fun embed(text: String): FloatArray
}

/**
 * Deterministic 256-dim L2-normalized hybrid char-trigram + word-hash embedder.
 * Zero extra RAM, works offline across English, Hinglish, and Devanagari Hindi,
 * and can be swapped with EmbeddingGemma 2 via [MemoryEmbeddingProvider].
 */
class DeterministicHybridEmbedder(
    override val dimensions: Int = 256,
) : MemoryEmbeddingProvider {

    override fun embed(text: String): FloatArray {
        val vec = FloatArray(dimensions)
        val normalized = text.lowercase().trim()
        if (normalized.isEmpty()) return vec

        // Word-level features (higher weight)
        val words = normalized.split(WORD_SPLIT_REGEX).filter { it.length >= 2 }
        for (w in words) {
            addFeature(vec, "w:$w", 2.0f)
        }

        // Character 3-grams (handles Hinglish spelling variants & Hindi morphology)
        val compact = " $normalized "
        for (i in 0..(compact.length - 3)) {
            addFeature(vec, compact.substring(i, i + 3), 1.0f)
        }

        var sumSq = 0.0f
        for (v in vec) sumSq += v * v
        val norm = sqrt(sumSq)
        if (norm > 1e-9f) {
            val inv = 1.0f / norm
            for (i in vec.indices) vec[i] *= inv
        }
        return vec
    }

    private fun addFeature(vec: FloatArray, feature: String, weight: Float) {
        val h = feature.hashCode()
        val idx = (h and 0x7FFFFFFF) % dimensions
        val sign = if ((h ushr 31) == 0) 1.0f else -1.0f
        vec[idx] += sign * weight
    }

    companion object {
        private val WORD_SPLIT_REGEX = Regex("[^\\p{L}\\p{N}]+")

        fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
            if (a.isEmpty() || a.size != b.size) return 0.0f
            var dot = 0.0f
            for (i in a.indices) {
                val av = a[i]
                val bv = b[i]
                if (!av.isFinite() || !bv.isFinite()) return 0.0f
                dot += av * bv
            }
            return dot.coerceIn(-1.0f, 1.0f)
        }
    }
}
