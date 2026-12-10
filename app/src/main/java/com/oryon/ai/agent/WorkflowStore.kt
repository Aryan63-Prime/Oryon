package com.oryon.ai.agent

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONArray
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * Coroutine-serialized atomic JSON store for user-compiled [CompiledWorkflow] macros
 * persisted in `filesDir/compiled_workflows.json`.
 */
object WorkflowStore {

    private const val FILE_NAME = "compiled_workflows.json"
    private const val TEMP_FILE_NAME = "compiled_workflows.json.tmp"
    private const val MAX_WORKFLOWS = 50
    private val storeMutex = Mutex()

    suspend fun loadAll(context: Context): List<CompiledWorkflow> = storeMutex.withLock {
        withContext(Dispatchers.IO) {
            readFromDiskLocked(context)
        }
    }

    suspend fun saveWorkflow(context: Context, workflow: CompiledWorkflow): List<CompiledWorkflow> =
        storeMutex.withLock {
            withContext(Dispatchers.IO) {
                val existing = readFromDiskLocked(context)
                val updated = buildList {
                    add(workflow)
                    existing.filterTo(this) {
                        it.id != workflow.id && !it.slashCommand.equals(workflow.slashCommand, ignoreCase = true)
                    }
                }.take(MAX_WORKFLOWS)
                writeToDiskLocked(context, updated)
                updated
            }
        }

    suspend fun recordExecution(
        context: Context,
        workflowId: String,
        latencyMs: Long,
    ): List<CompiledWorkflow> = storeMutex.withLock {
        withContext(Dispatchers.IO) {
            val existing = readFromDiskLocked(context)
            var changed = false
            val updated = existing.map { wf ->
                if (wf.id == workflowId) {
                    changed = true
                    wf.copy(
                        runCount = wf.runCount + 1,
                        lastLatencyMs = latencyMs.coerceAtLeast(1L),
                    )
                } else {
                    wf
                }
            }
            if (changed) {
                writeToDiskLocked(context, updated)
            }
            updated
        }
    }

    suspend fun deleteWorkflow(context: Context, workflowId: String): List<CompiledWorkflow> =
        storeMutex.withLock {
            withContext(Dispatchers.IO) {
                val updated = readFromDiskLocked(context).filterNot { it.id == workflowId }
                writeToDiskLocked(context, updated)
                updated
            }
        }

    internal fun parseWorkflowsFromJson(raw: String): List<CompiledWorkflow> {
        if (raw.isBlank()) return emptyList()
        val arr = runCatching { JSONArray(raw) }.getOrNull() ?: return emptyList()
        return buildList(arr.length()) {
            for (i in 0 until arr.length()) {
                val obj = runCatching { arr.optJSONObject(i) }.getOrNull() ?: continue
                runCatching { CompiledWorkflow.fromJson(obj) }.getOrNull()?.let { add(it) }
            }
        }.sortedByDescending { it.createdAtMs }
    }

    internal fun serializeWorkflowsToJson(workflows: List<CompiledWorkflow>): String {
        val arr = JSONArray()
        workflows
            .sortedByDescending { it.createdAtMs }
            .take(MAX_WORKFLOWS)
            .forEach { wf -> arr.put(wf.toJson()) }
        return arr.toString()
    }

    private fun readFromDiskLocked(context: Context): List<CompiledWorkflow> {
        val file = File(context.filesDir, FILE_NAME)
        if (!file.exists()) return emptyList()
        val raw = runCatching { file.readText() }.getOrNull().orEmpty()
        return parseWorkflowsFromJson(raw)
    }

    private fun writeToDiskLocked(context: Context, workflows: List<CompiledWorkflow>) {
        val file = File(context.filesDir, FILE_NAME)
        val tmpFile = File(context.filesDir, TEMP_FILE_NAME)
        if (workflows.isEmpty()) {
            tmpFile.delete()
            file.delete()
            return
        }
        val bytes = serializeWorkflowsToJson(workflows).toByteArray(Charsets.UTF_8)
        try {
            FileOutputStream(tmpFile).use { fos ->
                fos.write(bytes)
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
            // Preserve prior compiled workflows on disk if atomic write fails.
        } finally {
            if (tmpFile.exists()) {
                tmpFile.delete()
            }
        }
    }
}
