package com.oryon.ai.memory

import com.oryon.ai.agent.UntrustedObservationSanitizer
import com.oryon.ai.crypto.OryonPqcFileStore
import com.oryon.ai.crypto.VaultLoadResult
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

/**
 * Fail-closed ML-KEM-768 PQC-encrypted store for offline Knowledge Packs (`document_packs.pq.enc`)
 * supporting privacy-filtered import, section-aware chunk retrieval, and isolated RAG formatting.
 */
class DocumentPackRepository(
    private val filesDir: File,
    private val pqcFileStore: OryonPqcFileStore,
    private val embedder: MemoryEmbeddingProvider = DeterministicHybridEmbedder(),
) {
    private val repoMutex = Mutex()
    private val storageFile = File(filesDir, FILE_NAME)
    private var hydrated = false
    private val packs = mutableListOf<DocumentPack>()
    private val chunks = mutableListOf<DocumentChunk>()

    @Volatile
    var isVaultLocked: Boolean = false
        private set

    @Volatile
    var lastVaultError: String? = null
        private set

    suspend fun count(): Int = repoMutex.withLock {
        ensureHydratedLocked()
        if (isVaultLocked) 0 else packs.size
    }

    suspend fun listPacks(): List<DocumentPack> = repoMutex.withLock {
        ensureHydratedLocked()
        if (isVaultLocked) emptyList() else packs.toList()
    }

    suspend fun importDocument(
        title: String,
        fileName: String,
        bytes: ByteArray,
        nowMs: Long = System.currentTimeMillis(),
    ): DocumentImportOutcome {
        val cleanTitle = title.trim().ifBlank { fileName.substringBeforeLast('.').ifBlank { "Knowledge Pack" } }
            .take(100)
        val cleanFileName = fileName.trim().ifBlank { "document.txt" }.take(120)
        val extracted = DocumentTextExtractor.extractText(cleanFileName, bytes)
        if (extracted.isBlank()) {
            return DocumentImportOutcome.Rejected("No readable text extracted from $cleanFileName.")
        }
        val rawChunks = DocumentTextExtractor.chunkText(extracted)
        if (rawChunks.isEmpty()) {
            return DocumentImportOutcome.Rejected("Document contained no extractable sections.")
        }

        val packId = "pack_${nowMs}_${UUID.randomUUID().toString().take(8)}"
        val builtChunks = ArrayList<DocumentChunk>(rawChunks.size)
        var skippedSensitive = 0
        for ((section, body) in rawChunks) {
            if (!MemoryPrivacyFilter.shouldAllowIndexing(body)) {
                skippedSensitive++
                continue
            }
            val emb = embedder.embed(body).toList()
            builtChunks.add(
                DocumentChunk(
                    id = "${packId}_c${builtChunks.size}",
                    packId = packId,
                    packTitle = cleanTitle,
                    sectionLabel = section,
                    chunkIndex = builtChunks.size,
                    text = body,
                    embedding = emb,
                ),
            )
        }
        if (builtChunks.isEmpty()) {
            return DocumentImportOutcome.Rejected(
                "All extracted chunks were rejected by privacy filter ($skippedSensitive blocked).",
            )
        }

        val newPack = DocumentPack(
            id = packId,
            title = cleanTitle,
            fileName = cleanFileName,
            chunkCount = builtChunks.size,
            createdAtMs = nowMs,
        )

        return repoMutex.withLock {
            ensureHydratedLocked()
            if (isVaultLocked) {
                return@withLock DocumentImportOutcome.Rejected(
                    lastVaultError ?: "Knowledge Pack vault is locked; existing packs were preserved.",
                )
            }
            val existingIds = packs.filter { it.title.equals(cleanTitle, ignoreCase = true) }.map { it.id }.toSet()
            if (existingIds.isNotEmpty()) {
                packs.removeAll { it.id in existingIds }
                chunks.removeAll { it.packId in existingIds }
            }
            packs.add(0, newPack)
            chunks.addAll(builtChunks)
            persistLocked()
            DocumentImportOutcome.Imported(pack = newPack, skippedSensitiveChunks = skippedSensitive)
        }
    }

    suspend fun search(
        query: String,
        topK: Int = 4,
        minScore: Float = DEFAULT_MIN_SCORE,
    ): List<DocumentSearchHit> {
        val cleanQuery = query.trim()
        if (cleanQuery.isEmpty() || topK <= 0) return emptyList()
        val qVec = embedder.embed(cleanQuery)
        val queryTokens = extractContentTokens(cleanQuery)

        return repoMutex.withLock {
            ensureHydratedLocked()
            if (isVaultLocked || chunks.isEmpty()) return@withLock emptyList()
            val reEmbedded = ArrayList<DocumentChunk>()
            val hits = chunks.asSequence()
                .filter { MemoryPrivacyFilter.shouldAllowIndexing(it.text) }
                .map { chunk ->
                    val chunkVec = if (chunk.embedding.size == embedder.dimensions) {
                        chunk.embedding.toFloatArray()
                    } else {
                        val rebuilt = embedder.embed(chunk.text)
                        reEmbedded.add(chunk.copy(embedding = rebuilt.toList()))
                        rebuilt
                    }
                    val semantic = DeterministicHybridEmbedder.cosineSimilarity(qVec, chunkVec).coerceIn(0f, 1f)
                    val lexical = computeLexicalOverlap(queryTokens, cleanQuery, "${chunk.sectionLabel} ${chunk.text}")
                    val combined = (0.65f * semantic + 0.35f * lexical).coerceIn(0f, 1f)
                    DocumentSearchHit(chunk = chunk, score = combined)
                }
                .filter { it.score.isFinite() && it.score >= minScore }
                .sortedWith(
                    compareByDescending<DocumentSearchHit> { it.score }
                        .thenBy { it.chunk.chunkIndex }
                )
                .take(topK)
                .toList()

            if (reEmbedded.isNotEmpty()) {
                val byId = reEmbedded.associateBy { it.id }
                for (i in chunks.indices) {
                    byId[chunks[i].id]?.let { chunks[i] = it }
                }
            }
            hits
        }
    }

    suspend fun buildSafeDocsRagContext(
        query: String,
        topK: Int = 4,
        minScore: Float = DEFAULT_MIN_SCORE,
    ): String? {
        val hits = search(query = query, topK = topK, minScore = minScore)
        if (hits.isEmpty()) return null
        val rawLines = hits.joinToString("\n\n") { hit ->
            val safeBody = UntrustedObservationSanitizer.sanitizeText(hit.chunk.text, 600)
            "[${hit.chunk.packTitle} · ${hit.chunk.sectionLabel}] $safeBody"
        }
        return UntrustedObservationSanitizer.wrap(
            sourceLabel = "document_pack",
            rawText = rawLines,
            maxChars = 2500,
        )
    }

    suspend fun removePack(titleOrId: String): Int {
        val needle = titleOrId.trim()
        if (needle.isEmpty()) return 0
        return repoMutex.withLock {
            ensureHydratedLocked()
            if (isVaultLocked) return@withLock 0
            val matchingIds = packs.filter { p ->
                p.id == needle ||
                    p.title.equals(needle, ignoreCase = true) ||
                    (needle.length >= 3 && p.title.contains(needle, ignoreCase = true))
            }.map { it.id }.toSet()
            if (matchingIds.isEmpty()) return@withLock 0
            val removedPacks = matchingIds.size
            packs.removeAll { it.id in matchingIds }
            chunks.removeAll { it.packId in matchingIds }
            persistLocked()
            removedPacks
        }
    }

    suspend fun wipeAll() {
        repoMutex.withLock {
            packs.clear()
            chunks.clear()
            hydrated = true
            isVaultLocked = false
            lastVaultError = null
            pqcFileStore.deleteBoth(storageFile)
        }
    }

    private suspend fun ensureHydratedLocked() {
        if (hydrated) return
        when (val res = pqcFileStore.readUtf8(storageFile, PQC_DOMAIN)) {
            is VaultLoadResult.Success -> {
                try {
                    val root = JSONObject(res.value)
                    val packsArr = root.optJSONArray("packs") ?: JSONArray()
                    val chunksArr = root.optJSONArray("chunks") ?: JSONArray()
                    val loadedPacks = ArrayList<DocumentPack>(packsArr.length())
                    for (i in 0 until packsArr.length()) {
                        packsArr.optJSONObject(i)?.let(DocumentPack::fromJson)?.let(loadedPacks::add)
                    }
                    val loadedChunks = ArrayList<DocumentChunk>(chunksArr.length())
                    for (i in 0 until chunksArr.length()) {
                        chunksArr.optJSONObject(i)?.let(DocumentChunk::fromJson)?.let { ch ->
                            if (MemoryPrivacyFilter.shouldAllowIndexing(ch.text)) {
                                loadedChunks.add(ch)
                            }
                        }
                    }
                    packs.clear()
                    packs.addAll(loadedPacks.sortedByDescending { it.createdAtMs })
                    chunks.clear()
                    chunks.addAll(loadedChunks)
                    hydrated = true
                    isVaultLocked = false
                    lastVaultError = null
                } catch (t: Throwable) {
                    hydrated = false
                    isVaultLocked = true
                    lastVaultError = "Corrupt encrypted Knowledge Pack store: ${t.message ?: t.javaClass.simpleName}"
                }
            }
            VaultLoadResult.NotFound -> {
                packs.clear()
                chunks.clear()
                hydrated = true
                isVaultLocked = false
                lastVaultError = null
            }
            is VaultLoadResult.CorruptOrLocked -> {
                hydrated = false
                isVaultLocked = true
                lastVaultError = res.reason
            }
        }
    }

    private suspend fun persistLocked() {
        if (packs.isEmpty() && chunks.isEmpty()) {
            pqcFileStore.deleteBoth(storageFile)
            return
        }
        val payload = JSONObject().apply {
            put("packs", JSONArray().apply { packs.forEach { put(it.toJson()) } })
            put("chunks", JSONArray().apply { chunks.forEach { put(it.toJson()) } })
        }.toString()
        pqcFileStore.writeUtf8(storageFile, payload, PQC_DOMAIN)
    }

    private fun extractContentTokens(text: String): List<String> =
        text.lowercase()
            .split(TOKEN_SPLIT_REGEX)
            .filter { it.length >= 2 && it !in STOPWORDS }
            .distinct()

    private fun computeLexicalOverlap(
        queryTokens: List<String>,
        rawQuery: String,
        bodyText: String,
    ): Float {
        val normBody = bodyText.lowercase().trim().replace(WHITESPACE_REGEX, " ")
        val normQuery = rawQuery.lowercase().trim().replace(WHITESPACE_REGEX, " ")
        if (normQuery.length >= 3 && normBody.contains(normQuery)) {
            return 1.0f
        }
        if (queryTokens.isEmpty()) return 0f
        val bodySet = extractContentTokens(bodyText).toSet()
        var matches = 0f
        for (qt in queryTokens) {
            when {
                qt in bodySet -> matches += 1.0f
                qt.length >= 4 && bodySet.any { it.contains(qt) || qt.contains(it) } -> matches += 0.6f
            }
        }
        return (matches / queryTokens.size.toFloat()).coerceIn(0f, 1f)
    }

    companion object {
        const val FILE_NAME = "document_packs.pq.enc"
        const val PQC_DOMAIN = "oryon:document_packs:v1"
        const val DEFAULT_MIN_SCORE = 0.20f

        private val TOKEN_SPLIT_REGEX = Regex("[^\\p{L}\\p{N}]+")
        private val WHITESPACE_REGEX = Regex("\\s+")
        private val STOPWORDS = setOf(
            "the", "is", "are", "was", "were", "what", "when", "where", "who", "how", "why",
            "for", "with", "about", "from", "this", "that", "have", "has", "did", "can", "you",
        )
    }
}
