package com.oryon.ai.memory

import org.json.JSONArray
import org.json.JSONObject

enum class MemorySource {
    USER_NOTE,
    CHAT_HIGHLIGHT,
    VERIFIED_RECEIPT,
    NOTIFICATION,
    SCREENSHOT_OCR,
    IMAGE_NOTE,
}

data class MemoryEntry(
    val id: String,
    val text: String,
    val source: MemorySource,
    val sourceLabel: String = "",
    val timestampMs: Long,
    val embedding: List<Float>,
    val tags: List<String> = emptyList(),
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("id", id)
        put("text", text)
        put("source", source.name)
        put("sourceLabel", sourceLabel)
        put("timestampMs", timestampMs)
        put(
            "embedding",
            JSONArray().apply {
                embedding.forEach { put(it.toDouble()) }
            },
        )
        if (tags.isNotEmpty()) {
            put(
                "tags",
                JSONArray().apply {
                    tags.forEach { put(it) }
                },
            )
        }
    }

    companion object {
        fun fromJson(obj: JSONObject): MemoryEntry? {
            val id = obj.optString("id").takeIf { it.isNotBlank() } ?: return null
            val text = obj.optString("text").takeIf { it.isNotBlank() } ?: return null
            val source = runCatching {
                MemorySource.valueOf(obj.optString("source"))
            }.getOrDefault(MemorySource.USER_NOTE)
            val embArr = obj.optJSONArray("embedding")
            val embedding = buildList {
                if (embArr != null) {
                    for (i in 0 until embArr.length()) {
                        val v = embArr.optDouble(i, 0.0).toFloat()
                        add(if (v.isFinite()) v else 0.0f)
                    }
                }
            }
            val tagsArr = obj.optJSONArray("tags")
            val tags = buildList {
                if (tagsArr != null) {
                    for (i in 0 until tagsArr.length()) {
                        val tag = tagsArr.optString(i).trim()
                        if (tag.isNotEmpty()) add(tag)
                    }
                }
            }
            return MemoryEntry(
                id = id,
                text = text,
                source = source,
                sourceLabel = obj.optString("sourceLabel", ""),
                timestampMs = obj.optLong("timestampMs", 0L).coerceAtLeast(0L),
                embedding = embedding,
                tags = tags,
            )
        }
    }
}

data class MemorySearchHit(
    val entry: MemoryEntry,
    val score: Float,
    val semanticScore: Float,
    val lexicalScore: Float,
)

sealed interface RememberOutcome {
    data class Saved(val entry: MemoryEntry) : RememberOutcome
    data class UpdatedDuplicate(val entry: MemoryEntry) : RememberOutcome
    data class RejectedPrivacy(val reason: String) : RememberOutcome
    data class Rejected(val reason: String) : RememberOutcome
    data object EmptyOrTooShort : RememberOutcome
}
