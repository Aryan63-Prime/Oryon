package com.oryon.ai.memory

import com.oryon.ai.agent.UntrustedObservationSanitizer
import com.oryon.ai.crypto.VaultLoadResult
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.util.UUID
import kotlin.math.exp

/**
 * Thread-safe encrypted Second Brain repository unifying [MemoryPrivacyFilter],
 * [MemoryEmbeddingProvider], [EncryptedMemoryStore], hybrid semantic + lexical + temporal search,
 * and PR 0A [UntrustedObservationSanitizer] isolation for safe RAG context injection.
 */
class SecondBrainRepository(
    private val store: EncryptedMemoryStore,
    private val embedder: MemoryEmbeddingProvider = DeterministicHybridEmbedder(),
    private val maxEntries: Int = EncryptedMemoryStore.DEFAULT_MAX_ENTRIES,
) {
    private val repoMutex = Mutex()
    private var hydrated = false
    private val entries = mutableListOf<MemoryEntry>()

    @Volatile
    var isVaultLocked: Boolean = false
        private set

    @Volatile
    var lastVaultError: String? = null
        private set

    suspend fun count(): Int = repoMutex.withLock {
        ensureHydratedLocked()
        if (isVaultLocked) 0 else entries.size
    }

    suspend fun remember(
        text: String,
        source: MemorySource,
        sourceLabel: String = "",
        sourcePackage: String? = null,
        nowMs: Long = System.currentTimeMillis(),
        tags: List<String> = emptyList(),
    ): RememberOutcome {
        val cleanText = text.trim().take(MAX_ENTRY_CHARS)
        val rejection = MemoryPrivacyFilter.rejectionReason(cleanText, sourcePackage)
        if (rejection != null) {
            return if (cleanText.length < 4) {
                RememberOutcome.EmptyOrTooShort
            } else {
                RememberOutcome.RejectedPrivacy(rejection)
            }
        }

        val vec = embedder.embed(cleanText).toList()
        val cleanTags = tags.map { it.trim() }.filter { it.isNotEmpty() }.distinct()

        return repoMutex.withLock {
            ensureHydratedLocked()
            if (isVaultLocked) {
                return@withLock RememberOutcome.Rejected(
                    lastVaultError ?: "Second Brain vault is temporarily locked; existing memories were preserved.",
                )
            }
            val normalizedNew = normalizeForMatch(cleanText)
            val existingIdx = entries.indexOfFirst {
                it.source == source && normalizeForMatch(it.text) == normalizedNew
            }

            val resultEntry: MemoryEntry
            val outcome: RememberOutcome
            if (existingIdx >= 0) {
                val mergedTags = (entries[existingIdx].tags + cleanTags).distinct()
                val updated = entries[existingIdx].copy(
                    text = cleanText,
                    sourceLabel = sourceLabel.ifBlank { entries[existingIdx].sourceLabel },
                    timestampMs = nowMs,
                    embedding = vec,
                    tags = mergedTags,
                )
                entries.removeAt(existingIdx)
                entries.add(0, updated)
                resultEntry = updated
                outcome = RememberOutcome.UpdatedDuplicate(updated)
            } else {
                val created = MemoryEntry(
                    id = "mem_${nowMs}_${UUID.randomUUID().toString().take(8)}",
                    text = cleanText,
                    source = source,
                    sourceLabel = sourceLabel.take(80),
                    timestampMs = nowMs,
                    embedding = vec,
                    tags = cleanTags,
                )
                entries.add(0, created)
                resultEntry = created
                outcome = RememberOutcome.Saved(created)
            }

            entries.sortByDescending { it.timestampMs }
            while (entries.size > maxEntries) {
                entries.removeAt(entries.lastIndex)
            }
            store.saveEntries(entries.toList())
            outcome
        }
    }

    suspend fun recall(
        query: String,
        topK: Int = 5,
        sourceFilter: MemorySource? = null,
        minScore: Float = DEFAULT_MIN_SCORE,
        nowMs: Long = System.currentTimeMillis(),
        sourceFilters: Set<MemorySource>? = null,
    ): List<MemorySearchHit> {
        val cleanQuery = query.trim()
        if (cleanQuery.isEmpty() || topK <= 0) return emptyList()
        val qVec = embedder.embed(cleanQuery)
        val queryTokens = extractContentTokens(cleanQuery)

        return repoMutex.withLock {
            ensureHydratedLocked()
            if (isVaultLocked) return@withLock emptyList()
            val snapshot = entries.toList()
            val reEmbedded = mutableListOf<MemoryEntry>()
            val hits = snapshot
                .asSequence()
                .filter { sourceFilter == null || it.source == sourceFilter }
                .filter { sourceFilters == null || it.source in sourceFilters }
                .filter { MemoryPrivacyFilter.shouldAllowIndexing(it.text) }
                .map { entry ->
                    val entryVec = if (entry.embedding.size == embedder.dimensions) {
                        entry.embedding.toFloatArray()
                    } else {
                        val rebuilt = embedder.embed(entry.text)
                        reEmbedded.add(entry.copy(embedding = rebuilt.toList()))
                        rebuilt
                    }
                    val semantic = DeterministicHybridEmbedder.cosineSimilarity(qVec, entryVec).coerceIn(0f, 1f)
                    val lexical = computeLexicalOverlap(queryTokens, cleanQuery, entry.text)
                    val ageDays = ((nowMs - entry.timestampMs).coerceAtLeast(0L)).toDouble() / 86_400_000.0
                    val recencyBoost = (0.08 * exp(-ageDays / 7.0)).toFloat()
                    val combined = (0.65f * semantic + 0.35f * lexical + recencyBoost).coerceIn(0f, 1f)
                    MemorySearchHit(
                        entry = entry,
                        score = combined,
                        semanticScore = semantic,
                        lexicalScore = lexical,
                    )
                }
                .filter { it.score.isFinite() && it.score >= minScore }
                .sortedWith(
                    compareByDescending<MemorySearchHit> { it.score }
                        .thenByDescending { it.entry.timestampMs }
                )
                .take(topK)
                .toList()

            if (reEmbedded.isNotEmpty()) {
                val byId = reEmbedded.associateBy { it.id }
                for (i in entries.indices) {
                    byId[entries[i].id]?.let { entries[i] = it }
                }
            }
            hits
        }
    }

    suspend fun forget(query: String): Int {
        val cleanQuery = query.trim()
        if (cleanQuery.isEmpty()) return 0
        val normQuery = normalizeForMatch(cleanQuery)
        val queryTokens = extractContentTokens(cleanQuery)

        return repoMutex.withLock {
            ensureHydratedLocked()
            if (isVaultLocked) return@withLock 0
            val before = entries.size
            entries.removeAll { entry ->
                if (entry.id == cleanQuery) return@removeAll true
                val normEntry = normalizeForMatch(entry.text)
                if (normQuery.length >= 3 && normEntry.contains(normQuery)) return@removeAll true
                if (queryTokens.isNotEmpty()) {
                    val overlap = computeLexicalOverlap(queryTokens, cleanQuery, entry.text)
                    overlap >= 0.65f
                } else {
                    false
                }
            }
            val removed = before - entries.size
            if (removed > 0) {
                store.saveEntries(entries.toList())
            }
            removed
        }
    }

    suspend fun rememberImageNote(
        caption: String,
        imageTag: String = "",
        nowMs: Long = System.currentTimeMillis(),
    ): RememberOutcome {
        val cleanTag = imageTag.trim().take(80)
        if (cleanTag.isNotEmpty() && MemoryPrivacyFilter.isContentSensitive(cleanTag)) {
            return RememberOutcome.RejectedPrivacy(
                "Rejected sensitive OTP, PIN, CVV, card, or password content.",
            )
        }
        return remember(
            text = caption,
            source = MemorySource.SCREENSHOT_OCR,
            sourceLabel = cleanTag.ifBlank { "Visual Memory" },
            nowMs = nowMs,
        )
    }

    suspend fun rememberImageNote(
        caption: String,
        ocrOrSummary: String,
        imageUriOrTag: String,
        nowMs: Long = System.currentTimeMillis(),
    ): RememberOutcome {
        val merged = listOf(caption.trim(), ocrOrSummary.trim())
            .filter { it.isNotEmpty() }
            .distinct()
            .joinToString(" — ")
        return rememberImageNote(
            caption = merged,
            imageTag = imageUriOrTag,
            nowMs = nowMs,
        )
    }

    suspend fun reindexAll(): Int {
        return repoMutex.withLock {
            ensureHydratedLocked()
            if (isVaultLocked || entries.isEmpty()) return@withLock 0
            for (i in entries.indices) {
                val entry = entries[i]
                val rebuilt = embedder.embed(entry.text).toList()
                entries[i] = entry.copy(embedding = rebuilt)
            }
            store.saveEntries(entries.toList())
            entries.size
        }
    }

    suspend fun wipeAll() {
        repoMutex.withLock {
            entries.clear()
            hydrated = true
            isVaultLocked = false
            lastVaultError = null
            store.clearAll()
        }
    }

    /**
     * Builds an indirect-prompt-injection-isolated reference block via PR 0A's
     * [UntrustedObservationSanitizer] when matching memories meet [minScore].
     */
    suspend fun buildSafeRagContext(
        query: String,
        topK: Int = 3,
        minScore: Float = DEFAULT_MIN_SCORE,
        nowMs: Long = System.currentTimeMillis(),
    ): String? {
        val hits = recall(
            query = query,
            topK = topK,
            minScore = minScore,
            nowMs = nowMs,
        )
        if (hits.isEmpty()) return null

        val rawLines = hits.joinToString("\n") { hit ->
            val srcTag = hit.entry.sourceLabel.takeIf { it.isNotBlank() } ?: hit.entry.source.name
            val cleanText = UntrustedObservationSanitizer.sanitizeText(hit.entry.text, 500)
            "- [$srcTag] $cleanText"
        }
        return UntrustedObservationSanitizer.wrap(
            sourceLabel = "second_brain_memory",
            rawText = rawLines,
            maxChars = 2500,
        )
    }

    private suspend fun ensureHydratedLocked() {
        if (hydrated) return
        when (val result = store.loadEntriesResult()) {
            is VaultLoadResult.Success -> {
                val filtered = result.value
                    .filter { MemoryPrivacyFilter.shouldAllowIndexing(it.text) }
                entries.clear()
                entries.addAll(filtered)
                hydrated = true
                isVaultLocked = false
                lastVaultError = null
                if (result.migratedFromLegacy) {
                    store.saveEntries(entries.toList())
                }
            }
            VaultLoadResult.NotFound -> {
                entries.clear()
                hydrated = true
                isVaultLocked = false
                lastVaultError = null
            }
            is VaultLoadResult.CorruptOrLocked -> {
                hydrated = false
                isVaultLocked = true
                lastVaultError = result.reason
            }
        }
    }

    private fun extractContentTokens(text: String): List<String> =
        text.lowercase()
            .split(TOKEN_SPLIT_REGEX)
            .filter { it.length >= 2 && it !in STOPWORDS }
            .distinct()

    private fun computeLexicalOverlap(
        queryTokens: List<String>,
        rawQuery: String,
        entryText: String,
    ): Float {
        val normEntry = normalizeForMatch(entryText)
        val normQuery = normalizeForMatch(rawQuery)
        if (normQuery.length >= 3 && normEntry.contains(normQuery)) {
            return 1.0f
        }
        if (queryTokens.isEmpty()) return 0.0f
        val entryTokenSet = extractContentTokens(entryText).toSet()
        var matches = 0f
        for (qt in queryTokens) {
            when {
                qt in entryTokenSet -> matches += 1.0f
                qt.length >= 4 && entryTokenSet.any { it.contains(qt) || qt.contains(it) } -> matches += 0.6f
            }
        }
        return (matches / queryTokens.size.toFloat()).coerceIn(0f, 1f)
    }

    private fun normalizeForMatch(text: String): String =
        text.lowercase().trim().replace(WHITESPACE_REGEX, " ")

    companion object {
        const val DEFAULT_MIN_SCORE = 0.35f
        private const val MAX_ENTRY_CHARS = 2000
        private val TOKEN_SPLIT_REGEX = Regex("[^\\p{L}\\p{N}]+")
        private val WHITESPACE_REGEX = Regex("\\s+")
        private val STOPWORDS = setOf(
            "the", "is", "are", "was", "were", "what", "when", "where", "who", "how", "why",
            "for", "with", "about", "from", "this", "that", "have", "has", "did", "can", "you",
            "my", "me", "in", "on", "at", "to", "of", "and", "or", "a", "an",
            "mera", "meri", "mere", "kya", "kab", "kahan", "hai", "ke", "ka", "ki", "ko", "mein",
        )
    }
}
