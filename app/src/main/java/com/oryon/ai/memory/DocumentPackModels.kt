package com.oryon.ai.memory

import org.json.JSONArray
import org.json.JSONObject

data class DocumentPack(
    val id: String,
    val title: String,
    val fileName: String,
    val chunkCount: Int,
    val createdAtMs: Long,
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("id", id)
        put("title", title)
        put("fileName", fileName)
        put("chunkCount", chunkCount)
        put("createdAtMs", createdAtMs)
    }

    companion object {
        fun fromJson(obj: JSONObject): DocumentPack? {
            val id = obj.optString("id", "").trim()
            val title = obj.optString("title", "").trim()
            if (id.isEmpty() || title.isEmpty()) return null
            return DocumentPack(
                id = id,
                title = title,
                fileName = obj.optString("fileName", title),
                chunkCount = obj.optInt("chunkCount", 0).coerceAtLeast(0),
                createdAtMs = obj.optLong("createdAtMs", 0L).coerceAtLeast(0L),
            )
        }
    }
}

data class DocumentChunk(
    val id: String,
    val packId: String,
    val packTitle: String,
    val sectionLabel: String,
    val chunkIndex: Int,
    val text: String,
    val embedding: List<Float>,
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("id", id)
        put("packId", packId)
        put("packTitle", packTitle)
        put("sectionLabel", sectionLabel)
        put("chunkIndex", chunkIndex)
        put("text", text)
        put("embedding", JSONArray().apply { embedding.forEach { put(it.toDouble()) } })
    }

    companion object {
        fun fromJson(obj: JSONObject): DocumentChunk? {
            val id = obj.optString("id", "").trim()
            val packId = obj.optString("packId", "").trim()
            val text = obj.optString("text", "").trim()
            if (id.isEmpty() || packId.isEmpty() || text.isEmpty()) return null
            val embArr = obj.optJSONArray("embedding")
            val emb = buildList {
                if (embArr != null) {
                    for (i in 0 until embArr.length()) {
                        val v = embArr.optDouble(i, 0.0).toFloat()
                        add(if (v.isFinite()) v else 0f)
                    }
                }
            }
            return DocumentChunk(
                id = id,
                packId = packId,
                packTitle = obj.optString("packTitle", "Document"),
                sectionLabel = obj.optString("sectionLabel", "Section 1"),
                chunkIndex = obj.optInt("chunkIndex", 0).coerceAtLeast(0),
                text = text,
                embedding = emb,
            )
        }
    }
}

data class DocumentSearchHit(
    val chunk: DocumentChunk,
    val score: Float,
)

sealed interface DocumentImportOutcome {
    data class Imported(val pack: DocumentPack, val skippedSensitiveChunks: Int) : DocumentImportOutcome
    data class Rejected(val reason: String) : DocumentImportOutcome
}
