package com.oryon.ai

import android.content.Context
import com.oryon.ai.agent.UndoableChangeKind
import com.oryon.ai.agent.VerifiedChangeRecord
import com.oryon.ai.ui.components.AttachmentKind
import com.oryon.ai.ui.components.ChatMessage
import com.oryon.ai.ui.components.ChatSession
import com.oryon.ai.ui.components.RuntimeStep
import com.oryon.ai.ui.components.SessionStatus
import com.oryon.ai.ui.components.StepStatus
import com.oryon.ai.ui.components.TurnBenchmarkMetrics
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * Atomic JSON store for grouped multi-turn [ChatSession] threads in `filesDir/chat_sessions.json`.
 */
internal object ChatSessionStore {

    private const val FILE_NAME = "chat_sessions.json"
    private const val TEMP_FILE_NAME = "chat_sessions.json.tmp"
    private const val MAX_SESSIONS = 40
    private const val MAX_MESSAGES_PER_SESSION = 120
    private val storeLock = Any()

    fun load(context: Context): List<ChatSession> = synchronized(storeLock) {
        val file = File(context.filesDir, FILE_NAME)
        if (!file.exists()) return emptyList()
        val raw = runCatching { file.readText() }.getOrNull().orEmpty()
        return parseSessionsFromJson(raw)
    }

    internal fun parseSessionsFromJson(raw: String): List<ChatSession> {
        if (raw.isBlank()) return emptyList()
        val arr = runCatching { JSONArray(raw) }.getOrNull() ?: return emptyList()
        return buildList(arr.length()) {
            for (i in 0 until arr.length()) {
                val itemObj = runCatching { arr.optJSONObject(i) }.getOrNull() ?: continue
                runCatching { parseSession(itemObj) }.getOrNull()?.let { add(it) }
            }
        }.sortedByDescending { it.updatedAtMs }
    }

    internal fun serializeSessionsToJson(sessions: List<ChatSession>): String {
        val arr = JSONArray()
        sessions
            .sortedByDescending { it.updatedAtMs }
            .take(MAX_SESSIONS)
            .forEach { session ->
                arr.put(serializeSession(session))
            }
        return arr.toString()
    }

    fun save(context: Context, sessions: List<ChatSession>) {
        synchronized(storeLock) {
            val file = File(context.filesDir, FILE_NAME)
            val tmpFile = File(context.filesDir, TEMP_FILE_NAME)
            if (sessions.isEmpty()) {
                tmpFile.delete()
                file.delete()
                return
            }
            val jsonBytes = serializeSessionsToJson(sessions).toByteArray(Charsets.UTF_8)
            try {
                FileOutputStream(tmpFile).use { fos ->
                    fos.write(jsonBytes)
                    fos.flush()
                    fos.fd.sync()
                }
                val moved = runCatching {
                    Files.move(
                        tmpFile.toPath(),
                        file.toPath(),
                        StandardCopyOption.REPLACE_EXISTING,
                        StandardCopyOption.ATOMIC_MOVE,
                    )
                    true
                }.recoverCatching {
                    Files.move(
                        tmpFile.toPath(),
                        file.toPath(),
                        StandardCopyOption.REPLACE_EXISTING,
                    )
                    true
                }.getOrDefault(false)
                if (!moved && !tmpFile.renameTo(file)) {
                    tmpFile.copyTo(file, overwrite = true)
                }
            } catch (_: Throwable) {
                // Keep previous valid history intact if atomic write fails
            } finally {
                if (tmpFile.exists()) {
                    tmpFile.delete()
                }
            }
        }
    }

    fun clearAll(context: Context) {
        synchronized(storeLock) {
            File(context.filesDir, TEMP_FILE_NAME).delete()
            File(context.filesDir, FILE_NAME).delete()
        }
    }

    private fun serializeSession(session: ChatSession): JSONObject =
        JSONObject().apply {
            put("id", session.id)
            put("title", session.title)
            put("updatedAtMs", session.updatedAtMs)
            put("modelName", session.modelName)
            put("acceleratorName", session.acceleratorName)
            put("status", session.status.name)
            val msgsArr = JSONArray()
            session.messages.takeLast(MAX_MESSAGES_PER_SESSION).forEach { msg ->
                msgsArr.put(serializeMessage(msg))
            }
            put("messages", msgsArr)
        }

    private fun parseSession(obj: JSONObject): ChatSession? {
        val id = obj.optString("id").takeIf { it.isNotBlank() } ?: return null
        val title = obj.optString("title", "Untitled chat").ifBlank { "Untitled chat" }
        val updatedAtMs = obj.optLong("updatedAtMs", 0L)
        val modelName = obj.optString("modelName", "")
        val acceleratorName = obj.optString("acceleratorName", "")
        val status = runCatching {
            SessionStatus.valueOf(obj.optString("status", SessionStatus.COMPLETED.name))
        }.getOrDefault(SessionStatus.COMPLETED)

        val msgsJson = obj.optJSONArray("messages") ?: JSONArray()
        val parsedMsgs = buildList(msgsJson.length()) {
            for (i in 0 until msgsJson.length()) {
                val msgObj = runCatching { msgsJson.optJSONObject(i) }.getOrNull() ?: continue
                runCatching { parseMessage(msgObj) }.getOrNull()?.let { add(it) }
            }
        }
        if (parsedMsgs.isEmpty()) return null
        return ChatSession(
            id = id,
            title = title,
            updatedAtMs = updatedAtMs,
            modelName = modelName,
            acceleratorName = acceleratorName,
            messages = parsedMsgs,
            status = status,
        )
    }

    private fun serializeMessage(msg: ChatMessage): JSONObject =
        JSONObject().apply {
            put("isUser", msg.isUser)
            put("text", msg.text)
            msg.thoughtText?.let { put("thoughtText", it) }
            msg.stats?.let { put("stats", it) }
            msg.modelName?.let { put("modelName", it) }
            msg.acceleratorName?.let { put("acceleratorName", it) }
            msg.attachmentLabel?.let { put("attachmentLabel", it) }
            msg.attachmentKind?.let { put("attachmentKind", it.name) }
            put("wasCancelled", msg.wasCancelled)
            msg.benchmark?.let { bm ->
                put(
                    "benchmark",
                    JSONObject().apply {
                        put("decodeTokPerSec", bm.decodeTokPerSec)
                        put("prefillTokPerSec", bm.prefillTokPerSec)
                        put("ttftMs", bm.ttftMs)
                        put("prefillTokens", bm.prefillTokens)
                        put("decodeTokens", bm.decodeTokens)
                        put("initTimeSec", bm.initTimeSec)
                    },
                )
            }
            if (msg.steps.isNotEmpty()) {
                val stepsArr = JSONArray()
                msg.steps.forEach { step ->
                    stepsArr.put(
                        JSONObject().apply {
                            put("id", step.id)
                            put("title", step.title)
                            put("detail", step.detail)
                            put("status", step.status.name)
                            put("isAgentStep", step.isAgentStep)
                        }
                    )
                }
                put("steps", stepsArr)
            }
            if (msg.verifiedChanges.isNotEmpty()) {
                val changesArr = JSONArray()
                msg.verifiedChanges.forEach { change ->
                    changesArr.put(
                        JSONObject().apply {
                            put("id", change.id)
                            put("kind", change.kind.name)
                            put("title", change.title)
                            put("detail", change.detail)
                            put("statusNote", change.statusNote)
                            put("canUndo", change.canUndo)
                            put("undone", change.undone)
                            change.undoneAtLabel?.let { put("undoneAtLabel", it) }
                            change.previousDndFilter?.let { put("previousDndFilter", it) }
                            change.alarmHour?.let { put("alarmHour", it) }
                            change.alarmMinute?.let { put("alarmMinute", it) }
                            change.alarmLabel?.let { put("alarmLabel", it) }
                            change.flashlightCameraId?.let { put("flashlightCameraId", it) }
                            change.previousTorchEnabled?.let { put("previousTorchEnabled", it) }
                            put("createdAtMs", change.createdAtMs)
                        }
                    )
                }
                put("verifiedChanges", changesArr)
            }
        }

    private fun parseMessage(obj: JSONObject): ChatMessage? {
        val isUser = obj.optBoolean("isUser", false)
        val text = obj.optString("text", "")
        val thoughtText = obj.optString("thoughtText").takeIf { it.isNotBlank() }
        val stats = obj.optString("stats").takeIf { it.isNotBlank() }
        val modelName = obj.optString("modelName").takeIf { it.isNotBlank() }
        val acceleratorName = obj.optString("acceleratorName").takeIf { it.isNotBlank() }
        val attachmentLabel = obj.optString("attachmentLabel").takeIf { it.isNotBlank() }
        val attachmentKind = obj.optString("attachmentKind")
            .takeIf { it.isNotBlank() }
            ?.let { runCatching { AttachmentKind.valueOf(it) }.getOrNull() }
        val wasCancelled = obj.optBoolean("wasCancelled", false)

        val bmObj = obj.optJSONObject("benchmark")
        val benchmark = if (bmObj != null) {
            TurnBenchmarkMetrics(
                decodeTokPerSec = bmObj.optDouble("decodeTokPerSec", 0.0),
                prefillTokPerSec = bmObj.optDouble("prefillTokPerSec", 0.0),
                ttftMs = bmObj.optInt("ttftMs", 0),
                prefillTokens = bmObj.optInt("prefillTokens", 0),
                decodeTokens = bmObj.optInt("decodeTokens", 0),
                initTimeSec = bmObj.optDouble("initTimeSec", 0.0),
            )
        } else {
            null
        }

        val stepsArr = obj.optJSONArray("steps")
        val steps = if (stepsArr != null) {
            buildList(stepsArr.length()) {
                for (i in 0 until stepsArr.length()) {
                    val s = runCatching { stepsArr.optJSONObject(i) }.getOrNull() ?: continue
                    val st = runCatching {
                        StepStatus.valueOf(s.optString("status", StepStatus.COMPLETED.name))
                    }.getOrDefault(StepStatus.COMPLETED)
                    add(
                        RuntimeStep(
                            id = s.optString("id", ""),
                            title = s.optString("title", ""),
                            detail = s.optString("detail", ""),
                            status = st,
                            isAgentStep = s.optBoolean("isAgentStep", false),
                        )
                    )
                }
            }
        } else {
            emptyList()
        }

        val changesArr = obj.optJSONArray("verifiedChanges")
        val verifiedChanges = if (changesArr != null) {
            buildList(changesArr.length()) {
                for (i in 0 until changesArr.length()) {
                    val c = runCatching { changesArr.optJSONObject(i) }.getOrNull() ?: continue
                    val id = c.optString("id").takeIf { it.isNotBlank() } ?: continue
                    val kind = runCatching {
                        UndoableChangeKind.valueOf(c.optString("kind", UndoableChangeKind.DND.name))
                    }.getOrNull() ?: continue
                    add(
                        VerifiedChangeRecord(
                            id = id,
                            kind = kind,
                            title = c.optString("title", ""),
                            detail = c.optString("detail", ""),
                            statusNote = c.optString("statusNote", ""),
                            canUndo = c.optBoolean("canUndo", false),
                            undone = c.optBoolean("undone", false),
                            undoneAtLabel = c.optString("undoneAtLabel").takeIf { it.isNotBlank() },
                            previousDndFilter = if (c.has("previousDndFilter")) c.optInt("previousDndFilter") else null,
                            alarmHour = if (c.has("alarmHour")) c.optInt("alarmHour") else null,
                            alarmMinute = if (c.has("alarmMinute")) c.optInt("alarmMinute") else null,
                            alarmLabel = c.optString("alarmLabel").takeIf { it.isNotBlank() },
                            flashlightCameraId = c.optString("flashlightCameraId").takeIf { it.isNotBlank() },
                            previousTorchEnabled = if (c.has("previousTorchEnabled")) c.optBoolean("previousTorchEnabled") else null,
                            createdAtMs = c.optLong("createdAtMs", 0L),
                        )
                    )
                }
            }
        } else {
            emptyList()
        }

        return ChatMessage(
            isUser = isUser,
            text = text,
            thoughtText = thoughtText,
            stats = stats,
            benchmark = benchmark,
            modelName = modelName,
            acceleratorName = acceleratorName,
            attachmentLabel = attachmentLabel,
            attachmentKind = attachmentKind,
            wasCancelled = wasCancelled,
            steps = steps,
            verifiedChanges = verifiedChanges,
        )
    }
}
