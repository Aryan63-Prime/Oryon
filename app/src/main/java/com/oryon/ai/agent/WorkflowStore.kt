package com.oryon.ai.agent

import android.content.Context
import com.oryon.ai.crypto.OryonPqcFileStore
import com.oryon.ai.crypto.VaultLoadResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONArray
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.Collections

/**
 * Coroutine-serialized atomic store for user-compiled [CompiledWorkflow] macros.
 * Encrypts payloads with [OryonPqcFileStore] (`compiled_workflows.pq.enc`, domain
 * `oryon:workflows:v1`) when configured and auto-migrates legacy plaintext
 * `compiled_workflows.json` safely without overwriting locked/corrupt PQC stores.
 */
object WorkflowStore {

    private const val FILE_NAME = "compiled_workflows.json"
    private const val PQC_FILE_NAME = "compiled_workflows.pq.enc"
    private const val TEMP_FILE_NAME = "compiled_workflows.json.tmp"
    const val PQC_DOMAIN = "oryon:workflows:v1"
    private const val MAX_WORKFLOWS = 50
    private val storeMutex = Mutex()
    private val lockedDirKeys = Collections.synchronizedSet(HashSet<String>())

    suspend fun loadAll(
        context: Context,
        pqcFileStore: OryonPqcFileStore? = null,
    ): List<CompiledWorkflow> = loadAll(context.applicationContext.filesDir, pqcFileStore)

    suspend fun loadAll(
        filesDir: File,
        pqcFileStore: OryonPqcFileStore? = null,
    ): List<CompiledWorkflow> = when (val res = loadResult(filesDir, pqcFileStore)) {
        is VaultLoadResult.Success -> res.value
        VaultLoadResult.NotFound, is VaultLoadResult.CorruptOrLocked -> emptyList()
    }

    suspend fun loadResult(
        filesDir: File,
        pqcFileStore: OryonPqcFileStore? = null,
    ): VaultLoadResult<List<CompiledWorkflow>> = storeMutex.withLock {
        withContext(Dispatchers.IO) {
            readResultLocked(filesDir, pqcFileStore)
        }
    }

    suspend fun saveWorkflow(
        context: Context,
        workflow: CompiledWorkflow,
        pqcFileStore: OryonPqcFileStore? = null,
    ): List<CompiledWorkflow> = saveWorkflow(context.applicationContext.filesDir, workflow, pqcFileStore)

    suspend fun saveWorkflow(
        filesDir: File,
        workflow: CompiledWorkflow,
        pqcFileStore: OryonPqcFileStore? = null,
    ): List<CompiledWorkflow> = storeMutex.withLock {
        withContext(Dispatchers.IO) {
            when (val existingRes = readResultLocked(filesDir, pqcFileStore)) {
                is VaultLoadResult.CorruptOrLocked -> return@withContext emptyList()
                is VaultLoadResult.Success, VaultLoadResult.NotFound -> {
                    val existing = (existingRes as? VaultLoadResult.Success)?.value.orEmpty()
                    val updated = buildList {
                        add(workflow)
                        existing.filterTo(this) {
                            it.id != workflow.id && !it.slashCommand.equals(workflow.slashCommand, ignoreCase = true)
                        }
                    }.take(MAX_WORKFLOWS)
                    writeLocked(filesDir, updated, pqcFileStore)
                    updated
                }
            }
        }
    }

    suspend fun recordExecution(
        context: Context,
        workflowId: String,
        latencyMs: Long,
        pqcFileStore: OryonPqcFileStore? = null,
    ): List<CompiledWorkflow> = recordExecution(context.applicationContext.filesDir, workflowId, latencyMs, pqcFileStore)

    suspend fun recordExecution(
        filesDir: File,
        workflowId: String,
        latencyMs: Long,
        pqcFileStore: OryonPqcFileStore? = null,
    ): List<CompiledWorkflow> = storeMutex.withLock {
        withContext(Dispatchers.IO) {
            val existingRes = readResultLocked(filesDir, pqcFileStore)
            if (existingRes is VaultLoadResult.CorruptOrLocked) return@withContext emptyList()
            val existing = (existingRes as? VaultLoadResult.Success)?.value.orEmpty()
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
                writeLocked(filesDir, updated, pqcFileStore)
            }
            updated
        }
    }

    suspend fun deleteWorkflow(
        context: Context,
        workflowId: String,
        pqcFileStore: OryonPqcFileStore? = null,
    ): List<CompiledWorkflow> = deleteWorkflow(context.applicationContext.filesDir, workflowId, pqcFileStore)

    suspend fun deleteWorkflow(
        filesDir: File,
        workflowId: String,
        pqcFileStore: OryonPqcFileStore? = null,
    ): List<CompiledWorkflow> = storeMutex.withLock {
        withContext(Dispatchers.IO) {
            val existingRes = readResultLocked(filesDir, pqcFileStore)
            if (existingRes is VaultLoadResult.CorruptOrLocked) return@withContext emptyList()
            val updated = (existingRes as? VaultLoadResult.Success)?.value.orEmpty()
                .filterNot { it.id == workflowId }
            writeLocked(filesDir, updated, pqcFileStore)
            updated
        }
    }

    fun isVaultLocked(filesDir: File): Boolean =
        lockedDirKeys.contains(filesDir.canonicalPath)

    internal fun parseWorkflowsFromJsonStrict(raw: String): List<CompiledWorkflow> {
        if (raw.isBlank()) return emptyList()
        val arr = JSONArray(raw)
        return buildList(arr.length()) {
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                runCatching { CompiledWorkflow.fromJson(obj) }.getOrNull()?.let { add(it) }
            }
        }.sortedByDescending { it.createdAtMs }
    }

    internal fun parseWorkflowsFromJson(raw: String): List<CompiledWorkflow> =
        runCatching { parseWorkflowsFromJsonStrict(raw) }.getOrDefault(emptyList())

    internal fun serializeWorkflowsToJson(workflows: List<CompiledWorkflow>): String {
        val arr = JSONArray()
        workflows
            .sortedByDescending { it.createdAtMs }
            .take(MAX_WORKFLOWS)
            .forEach { wf -> arr.put(wf.toJson()) }
        return arr.toString()
    }

    private suspend fun readResultLocked(
        filesDir: File,
        pqcFileStore: OryonPqcFileStore?,
    ): VaultLoadResult<List<CompiledWorkflow>> {
        val dirKey = filesDir.canonicalPath
        val legacyFile = File(filesDir, FILE_NAME)
        val pqcFile = File(filesDir, PQC_FILE_NAME)

        if (pqcFileStore != null) {
            return when (val res = pqcFileStore.readUtf8(pqcFile, PQC_DOMAIN, legacyPlaintextFile = legacyFile)) {
                is VaultLoadResult.Success -> {
                    try {
                        val parsed = parseWorkflowsFromJsonStrict(res.value)
                        lockedDirKeys.remove(dirKey)
                        if (res.migratedFromLegacy && pqcFile.exists()) {
                            runCatching {
                                pqcFileStore.writeUtf8(pqcFile, serializeWorkflowsToJson(parsed), PQC_DOMAIN)
                                legacyFile.delete()
                            }
                        }
                        VaultLoadResult.Success(parsed, migratedFromLegacy = res.migratedFromLegacy)
                    } catch (e: Throwable) {
                        lockedDirKeys.add(dirKey)
                        VaultLoadResult.CorruptOrLocked("Corrupt compiled workflows JSON payload", e)
                    }
                }
                VaultLoadResult.NotFound -> {
                    lockedDirKeys.remove(dirKey)
                    VaultLoadResult.NotFound
                }
                is VaultLoadResult.CorruptOrLocked -> {
                    lockedDirKeys.add(dirKey)
                    res
                }
            }
        }

        if (pqcFile.exists()) {
            lockedDirKeys.add(dirKey)
            return VaultLoadResult.CorruptOrLocked("PQC workflow store requires OryonPqcFileStore")
        }
        if (!legacyFile.exists()) {
            lockedDirKeys.remove(dirKey)
            return VaultLoadResult.NotFound
        }
        val raw = runCatching { legacyFile.readText() }.getOrElse { e ->
            return VaultLoadResult.CorruptOrLocked("Failed reading $FILE_NAME", e)
        }
        lockedDirKeys.remove(dirKey)
        return VaultLoadResult.Success(parseWorkflowsFromJson(raw), migratedFromLegacy = false)
    }

    private suspend fun writeLocked(
        filesDir: File,
        workflows: List<CompiledWorkflow>,
        pqcFileStore: OryonPqcFileStore?,
    ) {
        val dirKey = filesDir.canonicalPath
        if (lockedDirKeys.contains(dirKey)) return
        val legacyFile = File(filesDir, FILE_NAME)
        val pqcFile = File(filesDir, PQC_FILE_NAME)

        if (pqcFileStore != null) {
            if (workflows.isEmpty()) {
                pqcFileStore.deleteBoth(pqcFile, legacyFile)
                return
            }
            val payload = serializeWorkflowsToJson(workflows)
            runCatching {
                pqcFileStore.writeUtf8(pqcFile, payload, PQC_DOMAIN)
                legacyFile.delete()
            }
            return
        }

        val tmpFile = File(filesDir, TEMP_FILE_NAME)
        if (workflows.isEmpty()) {
            tmpFile.delete()
            legacyFile.delete()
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
                    legacyFile.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE,
                )
                true
            }.recoverCatching {
                Files.move(
                    tmpFile.toPath(),
                    legacyFile.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                )
                true
            }.getOrDefault(false)
            if (!moved && !tmpFile.renameTo(legacyFile)) {
                tmpFile.copyTo(legacyFile, overwrite = true)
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
