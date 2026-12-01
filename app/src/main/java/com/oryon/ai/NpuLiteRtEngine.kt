package com.oryon.ai

import android.content.Context
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.SamplerConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.ExecutorCoroutineDispatcher
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

/**
 * Manages LiteRT-LM [Engine] and [Conversation] lifecycles strictly on a single
 * dedicated single-thread executor for Qualcomm Hexagon V79 NPU inference.
 */
class NpuLiteRtEngine(private val context: Context) : AutoCloseable {

    companion object {
        const val BACKEND_LABEL = "NPU: Hexagon HTP (LiteRT-LM)"
        private const val NPU_CACHE_SUBDIR = "litert_npu_cache"
        private const val MAX_OUTPUT_TOKENS = 1024
        private const val MAX_OUTPUT_CHARS = 512 * 1024
    }

    private class StreamStoppedException : CancellationException("NPU stream stopped")

    private val executorThread = AtomicReference<Thread?>(null)
    private val executor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "oryon-litert-npu").apply {
            isDaemon = true
            executorThread.set(this)
        }
    }
    private val npuDispatcher: ExecutorCoroutineDispatcher = executor.asCoroutineDispatcher()
    private val opMutex = Mutex()

    private val closed = AtomicBoolean(false)
    private val loaded = AtomicBoolean(false)
    private val cancelRequested = AtomicBoolean(false)
    private val activeGenerateJob = AtomicReference<Job?>(null)
    private val activeConversationRef = AtomicReference<Conversation?>(null)

    // Owned and mutated solely on the dedicated NPU executor thread.
    private var engine: Engine? = null
    private var conversation: Conversation? = null
    private var activeConversationTemp: Double = 0.6
    private var hasConversationTurns: Boolean = false
    private var lastCacheKey: String? = null

    @Volatile
    private var targetTemperature: Double = 0.6

    val isLoaded: Boolean
        get() = loaded.get() && !closed.get()

    private fun sanitizeTemperature(temperature: Double): Double =
        if (!temperature.isFinite()) 0.6 else temperature.coerceIn(0.0, 2.0)

    fun setTemperature(temperature: Double) {
        targetTemperature = sanitizeTemperature(temperature)
    }

    suspend fun loadModel(
        modelPath: String,
        temperature: Double,
        cacheKey: String = modelPath,
    ): Result<String> {
        if (closed.get()) {
            return Result.failure(IllegalStateException("NPU engine has already been closed"))
        }
        val sanitizedTemp = sanitizeTemperature(temperature)
        targetTemperature = sanitizedTemp
        cancel()

        return opMutex.withLock {
            withContext(npuDispatcher) {
                if (closed.get()) {
                    return@withContext Result.failure(IllegalStateException("NPU engine has already been closed"))
                }
                releaseResourcesOnExecutor()

                val npuCacheDir = File(context.cacheDir, NPU_CACHE_SUBDIR)
                if (lastCacheKey != null && lastCacheKey != cacheKey && npuCacheDir.exists()) {
                    npuCacheDir.deleteRecursively()
                }
                npuCacheDir.mkdirs()
                lastCacheKey = cacheKey

                val config = EngineConfig(
                    modelPath = modelPath,
                    backend = Backend.NPU(nativeLibraryDir = context.applicationInfo.nativeLibraryDir),
                    cacheDir = npuCacheDir.absolutePath,
                )
                val newEngine = Engine(config)
                try {
                    newEngine.initialize()
                    if (closed.get()) {
                        if (newEngine.isInitialized()) {
                            runCatching { newEngine.close() }
                        }
                        return@withContext Result.failure(IllegalStateException("NPU engine closed during initialization"))
                    }
                    val newConversation = createConversationOnExecutor(newEngine, sanitizedTemp)
                    engine = newEngine
                    conversation = newConversation
                    activeConversationRef.set(newConversation)
                    activeConversationTemp = sanitizedTemp
                    hasConversationTurns = false
                    loaded.set(true)
                    Result.success(BACKEND_LABEL)
                } catch (t: Throwable) {
                    // Only close Engine if initialize() succeeded; Engine.close() throws otherwise.
                    if (newEngine.isInitialized()) {
                        runCatching { newEngine.close() }
                    }
                    if (t is CancellationException) {
                        throw t
                    }
                    Result.failure(t)
                }
            }
        }
    }

    suspend fun generate(prompt: String, onToken: (String) -> Unit): String {
        if (closed.get()) {
            return "0 tokens | 0.0 tok/s | $BACKEND_LABEL | closed"
        }

        return opMutex.withLock {
            withContext(npuDispatcher) {
                if (closed.get()) {
                    return@withContext "0 tokens | 0.0 tok/s | $BACKEND_LABEL | closed"
                }
                val eng = engine
                if (eng == null || !eng.isInitialized()) {
                    throw IllegalStateException("NPU model is not loaded")
                }

                cancelRequested.set(false)
                var conv = conversation
                val desiredTemp = targetTemperature
                if (conv == null || !conv.isAlive) {
                    conv = createConversationOnExecutor(eng, desiredTemp)
                    conversation = conv
                    activeConversationRef.set(conv)
                    activeConversationTemp = desiredTemp
                    hasConversationTurns = false
                } else if (!hasConversationTurns && abs(desiredTemp - activeConversationTemp) > 1e-4) {
                    closeConversationOnExecutor()
                    conv = createConversationOnExecutor(eng, desiredTemp)
                    conversation = conv
                    activeConversationRef.set(conv)
                    activeConversationTemp = desiredTemp
                }

                val startNs = System.nanoTime()
                var firstTokenNs = 0L
                var tokenCount = 0
                var emittedChars = 0
                var cancelled = false
                var truncated = false
                var errorMessage: String? = null

                activeGenerateJob.set(currentCoroutineContext()[Job])
                hasConversationTurns = true
                try {
                    conv.sendMessageAsync(
                        prompt,
                        emptyMap(),
                        null,
                        null,
                        null,
                        MAX_OUTPUT_TOKENS,
                        null,
                        null,
                    ).collect { message ->
                        if (closed.get() || cancelRequested.get()) {
                            cancelled = true
                            throw StreamStoppedException()
                        }
                        val piece = message.toString()
                        if (piece.isNotEmpty()) {
                            val remaining = MAX_OUTPUT_CHARS - emittedChars
                            if (remaining <= 0) {
                                truncated = true
                                runCatching { if (conv.isAlive) conv.cancelProcess() }
                                throw StreamStoppedException()
                            }
                            val clipped = if (piece.length > remaining) piece.substring(0, remaining) else piece
                            if (firstTokenNs == 0L) {
                                firstTokenNs = System.nanoTime()
                            }
                            tokenCount++
                            emittedChars += clipped.length
                            onToken(clipped)
                            if (clipped.length < piece.length || tokenCount >= MAX_OUTPUT_TOKENS) {
                                truncated = true
                                runCatching { if (conv.isAlive) conv.cancelProcess() }
                                throw StreamStoppedException()
                            }
                        }
                    }
                } catch (_: StreamStoppedException) {
                    if (!truncated) cancelled = true
                } catch (_: CancellationException) {
                    cancelled = true
                    runCatching { if (conv.isAlive) conv.cancelProcess() }
                } catch (t: Throwable) {
                    errorMessage = t.message ?: t.javaClass.simpleName
                } finally {
                    activeGenerateJob.set(null)
                    if (cancelled || errorMessage != null) {
                        // Replace potentially interrupted/poisoned Conversation cleanly while still holding opMutex.
                        closeConversationOnExecutor()
                        if (!closed.get() && eng.isInitialized()) {
                            runCatching {
                                val fresh = createConversationOnExecutor(eng, targetTemperature)
                                conversation = fresh
                                activeConversationRef.set(fresh)
                                activeConversationTemp = targetTemperature
                                hasConversationTurns = false
                            }
                        }
                    }
                }

                val endNs = System.nanoTime()
                val elapsedNs = if (firstTokenNs > 0L && tokenCount > 1) {
                    endNs - firstTokenNs
                } else {
                    endNs - startNs
                }
                val secs = (elapsedNs / 1_000_000_000.0).coerceAtLeast(1e-6)
                val tokPerSec = tokenCount / secs
                val statusSuffix = when {
                    cancelled -> " | cancelled"
                    truncated -> " | limit reached"
                    errorMessage != null -> " | error: $errorMessage"
                    else -> ""
                }
                "$tokenCount tokens | ${"%.1f".format(Locale.US, tokPerSec)} tok/s | $BACKEND_LABEL$statusSuffix"
            }
        }
    }

    fun cancel() {
        cancelRequested.set(true)
        if (closed.get()) return
        runCatching {
            executor.execute {
                val conv = activeConversationRef.get()
                if (conv != null && conv.isAlive) {
                    runCatching { conv.cancelProcess() }
                }
            }
        }
    }

    suspend fun resetConversation(): Result<Unit> {
        if (closed.get()) {
            return Result.failure(IllegalStateException("NPU engine has already been closed"))
        }
        cancel()
        return opMutex.withLock {
            withContext(npuDispatcher) {
                if (closed.get()) {
                    return@withContext Result.failure(IllegalStateException("NPU engine has already been closed"))
                }
                try {
                    closeConversationOnExecutor()
                    val eng = engine
                    if (eng != null && eng.isInitialized()) {
                        val desiredTemp = targetTemperature
                        val fresh = createConversationOnExecutor(eng, desiredTemp)
                        conversation = fresh
                        activeConversationRef.set(fresh)
                        activeConversationTemp = desiredTemp
                        hasConversationTurns = false
                    }
                    Result.success(Unit)
                } catch (t: Throwable) {
                    if (t is CancellationException) throw t
                    Result.failure(t)
                }
            }
        }
    }

    suspend fun unload() {
        cancel()
        if (closed.get()) return
        opMutex.withLock {
            withContext(npuDispatcher) {
                releaseResourcesOnExecutor()
                File(context.cacheDir, NPU_CACHE_SUBDIR).deleteRecursively()
                lastCacheKey = null
            }
        }
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) {
            return
        }
        cancelRequested.set(true)
        activeGenerateJob.getAndSet(null)?.cancel()
        if (Thread.currentThread() === executorThread.get()) {
            releaseResourcesOnExecutor()
            File(context.cacheDir, NPU_CACHE_SUBDIR).deleteRecursively()
            executor.shutdown()
            return
        }
        runCatching {
            executor.execute {
                val conv = activeConversationRef.get()
                if (conv != null && conv.isAlive) {
                    runCatching { conv.cancelProcess() }
                }
                releaseResourcesOnExecutor()
                File(context.cacheDir, NPU_CACHE_SUBDIR).deleteRecursively()
                executor.shutdown()
            }
        }.onFailure {
            executor.shutdown()
        }
    }

    private fun createConversationOnExecutor(eng: Engine, temperature: Double): Conversation {
        val sampler = SamplerConfig(
            topK = 40,
            topP = 0.95,
            temperature = sanitizeTemperature(temperature),
        )
        return eng.createConversation(ConversationConfig(samplerConfig = sampler))
    }

    private fun closeConversationOnExecutor() {
        val conv = conversation
        conversation = null
        activeConversationRef.set(null)
        if (conv != null && conv.isAlive) {
            runCatching { conv.close() }
        }
    }

    private fun releaseResourcesOnExecutor() {
        loaded.set(false)
        hasConversationTurns = false
        closeConversationOnExecutor()

        val eng = engine
        engine = null
        if (eng != null && eng.isInitialized()) {
            runCatching { eng.close() }
        }
    }
}
