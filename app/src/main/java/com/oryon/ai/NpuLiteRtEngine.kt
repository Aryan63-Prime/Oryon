package com.oryon.ai

import android.app.ActivityManager
import android.content.Context
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.BackendType
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ExperimentalFlags
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.Modality
import com.google.ai.edge.litertlm.ModelInfo
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import com.google.ai.edge.litertlm.ToolProvider
import com.google.ai.edge.litertlm.tool
import com.oryon.ai.agent.AgentExecutionListener
import com.oryon.ai.agent.OryonPhoneTools
import com.oryon.ai.agent.PromptReActAgent
import org.json.JSONObject
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.ExecutorCoroutineDispatcher
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.roundToInt

enum class LiteRtBackendMode(
    val uiCode: Int,
    val shortName: String,
    val badgeLabel: String,
    val chipTitle: String,
) {
    CPU(1, "CPU", "CPU: LiteRT-LM (XNNPACK)", "Oryon ARM64 CPU (LiteRT)"),
    GPU(2, "GPU", "GPU: Adreno 830 (LiteRT-LM)", "Adreno 830 OpenCL/GL"),
    NPU(3, "NPU", "NPU: Hexagon HTP (LiteRT-LM)", "Hexagon HTP V79"),
}

enum class EngineLifecycleState {
    IDLE,
    LOADING,
    READY,
    GENERATING,
    CANCELLING,
    UNLOADED,
}

data class LiteRtModelCapabilities(
    val supportsText: Boolean = true,
    val supportsVision: Boolean = false,
    val supportsAudio: Boolean = false,
    val supportsThinking: Boolean = false,
    val supportsSpeculativeDecoding: Boolean = false,
    val supportsFunctionCalling: Boolean = false,
    val supportedTextBackends: List<BackendType> = emptyList(),
    val supportedVisionBackends: List<BackendType> = emptyList(),
    val supportedAudioBackends: List<BackendType> = emptyList(),
    val maxContextTokens: Int = 8192,
    val socName: String = "",
)

data class LiteRtInferenceConfig(
    val temperature: Double = 0.6,
    val topK: Int = 40,
    val topP: Double = 0.95,
    val maxOutputTokens: Int = 1024,
    val systemPrompt: String = "",
    val turnLanguageDirective: String = "",
    val thinkingEnabled: Boolean = false,
    val thinkingBudgetTokens: Int = 512,
    val speculativeDecoding: Boolean = false,
    val toolsEnabled: Boolean = true,
)

data class LiteRtLoadResult(
    val activeBackend: LiteRtBackendMode,
    val backendBadge: String,
    val fallbackNote: String?,
    val capabilities: LiteRtModelCapabilities,
    val configuredMaxTokens: Int,
    val cacheFolderName: String,
    val warmUpMs: Long,
)

data class LiteRtHistoryTurn(
    val userPrompt: String,
    val assistantReply: String,
    val wasCancelled: Boolean = false,
)

data class LiteRtTurnResult(
    val summaryLine: String,
    val decodeTokPerSec: Double,
    val prefillTokPerSec: Double,
    val ttftMs: Int,
    val prefillTokens: Int,
    val decodeTokens: Int,
    val initTimeSec: Double,
    val activeBackendLabel: String,
    val thoughtText: String,
    val rawText: String = "",
    val cancelled: Boolean,
    val truncated: Boolean,
    val errorMessage: String?,
    val contextCompacted: Boolean = false,
    val recoveryNote: String? = null,
)

/**
 * Manages LiteRT-LM [Engine] and [Conversation] lifecycles strictly on a single
 * dedicated single-thread executor across NPU (Hexagon V79), GPU, and CPU backends.
 */
@OptIn(ExperimentalApi::class)
class NpuLiteRtEngine(private val context: Context) : AutoCloseable {

    companion object {
        const val NPU_CACHE_SUBDIR = "litert_npu_cache"
        private const val MAX_OUTPUT_CHARS = 512 * 1024
        private const val MIN_CONTEXT_TOKENS = 2048
        private const val MID_CONTEXT_TOKENS = 4096
        private const val MAX_CONTEXT_TOKENS = 8192
        private const val MAX_RESYNC_TURNS = 16
        private const val RECOVERY_COMPACT_TURNS = 4
        private const val HISTORY_TOKEN_BUDGET_RATIO = 0.70
        private const val PROACTIVE_COMPACT_RATIO = 0.85
        private const val ESTIMATED_VISION_TOKENS = 280
        private const val DEFAULT_ESTIMATED_AUDIO_TOKENS = 256

        internal fun estimateMediaTokens(imagePath: String?, audioPath: String?): Int {
            var total = 0
            if (!imagePath.isNullOrBlank()) {
                total += ESTIMATED_VISION_TOKENS
            }
            if (!audioPath.isNullOrBlank()) {
                val bytes = runCatching { File(audioPath).length() }.getOrDefault(0L)
                // 16 kHz mono 16-bit PCM WAV = 32,000 bytes/sec; ~25 tokens/sec bounded safely.
                val est = if (bytes > 44L) {
                    (((bytes - 44L) / 1280L).toInt()).coerceIn(64, 1024)
                } else {
                    DEFAULT_ESTIMATED_AUDIO_TOKENS
                }
                total += est
            }
            return total
        }

        internal fun estimateTokenCount(text: String): Int {
            val trimmed = text.trim()
            if (trimmed.isEmpty()) return 0
            return ((trimmed.length + 3) / 4).coerceAtLeast(1)
        }

        /**
         * Selects the most recent valid turns whose total estimated tokens (plus [reservedPromptAndSystemTokens])
         * remain within ~70% of [maxNumTokens] so long chats never exceed 4K/8K KV-cache.
         */
        internal fun trimHistoryToTokenBudget(
            history: List<LiteRtHistoryTurn>,
            maxNumTokens: Int,
            reservedPromptAndSystemTokens: Int = 0,
            maxTurnsCap: Int = MAX_RESYNC_TURNS,
        ): List<LiteRtHistoryTurn> {
            if (history.isEmpty() || maxTurnsCap <= 0) return emptyList()
            val windowCap = maxNumTokens.coerceAtLeast(512)
            val totalBudgetTokens = (windowCap * HISTORY_TOKEN_BUDGET_RATIO).toInt().coerceAtLeast(256)
            val availableTokens = (totalBudgetTokens - reservedPromptAndSystemTokens.coerceAtLeast(0))
                .coerceAtLeast(128)

            val selected = mutableListOf<LiteRtHistoryTurn>()
            var usedTokens = 0
            for (turn in history.asReversed()) {
                if (selected.size >= maxTurnsCap) break
                val u = turn.userPrompt.trim()
                val a = turn.assistantReply.trim()
                if (u.isEmpty() || a.isEmpty()) continue
                val turnTokens = estimateTokenCount(u) + estimateTokenCount(a) + 8
                if (usedTokens + turnTokens > availableTokens) {
                    if (selected.isEmpty()) {
                        val maxTotalChars = (availableTokens * 3).coerceAtLeast(96)
                        val clippedU = u.take(maxTotalChars / 2)
                        val clippedA = a.take(maxTotalChars - clippedU.length)
                        if (clippedU.isNotEmpty() && clippedA.isNotEmpty()) {
                            selected.add(LiteRtHistoryTurn(clippedU, clippedA, turn.wasCancelled))
                        }
                    }
                    break
                }
                selected.add(LiteRtHistoryTurn(u, a, turn.wasCancelled))
                usedTokens += turnTokens
            }
            selected.reverse()
            return selected
        }

        internal fun isContextOverflowError(t: Throwable): Boolean {
            var cur: Throwable? = t
            var depth = 0
            while (cur != null && depth < 6) {
                val msg = (cur.message ?: "").lowercase(Locale.US)
                if (msg.isNotEmpty() && listOf(
                        "context",
                        "kv_cache",
                        "kv cache",
                        "max_num_tokens",
                        "max_tokens",
                        "token limit",
                        "context length",
                        "sequence length",
                        "out of context",
                        "cache is full",
                        "exceeds max",
                        "out_of_range",
                    ).any { it in msg }
                ) {
                    return true
                }
                cur = cur.cause
                depth++
            }
            return false
        }
    }

    private class StreamStoppedException : CancellationException("LiteRT stream stopped")

    val phoneTools = OryonPhoneTools(context.applicationContext)
    private val toolProviders: List<ToolProvider> by lazy { listOf(tool(phoneTools)) }

    private val executorThread = AtomicReference<Thread?>(null)
    private val executor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "oryon-litert-npu").apply {
            isDaemon = true
            executorThread.set(this)
        }
    }
    private val cancelExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "oryon-litert-cancel").apply {
            isDaemon = true
        }
    }
    private val npuDispatcher: ExecutorCoroutineDispatcher = executor.asCoroutineDispatcher()
    private val opMutex = Mutex()

    private val closed = AtomicBoolean(false)
    private val loaded = AtomicBoolean(false)
    private val cancelRequested = AtomicBoolean(false)
    private val stateRef = AtomicReference(EngineLifecycleState.IDLE)
    private val activeGenerateJob = AtomicReference<Job?>(null)
    private val activeConversationRef = AtomicReference<Conversation?>(null)
    private val activeGeneratingConversationRef = AtomicReference<Conversation?>(null)
    private val nativeLifecycleLock = Any()

    // Owned and mutated solely on the dedicated executor thread.
    private var engine: Engine? = null
    private var conversation: Conversation? = null
    private var activeBackendMode: LiteRtBackendMode = LiteRtBackendMode.NPU
    private var activeCapabilities: LiteRtModelCapabilities = LiteRtModelCapabilities()
    private var activeConversationConfig: LiteRtInferenceConfig = LiteRtInferenceConfig()
    private var configuredMaxNumTokens: Int = MAX_CONTEXT_TOKENS
    private var cumulativeSessionTokens: Int = 0
    private var hasConversationTurns: Boolean = false
    private var needsHistoryResync: Boolean = false
    private var loadedModelPath: String? = null
    private var activeCacheKey: String? = null
    private var cachedInitTimeSec: Double = 0.0

    @Volatile
    private var targetConfig: LiteRtInferenceConfig = LiteRtInferenceConfig()

    val lifecycleState: EngineLifecycleState
        get() = stateRef.get()

    val isLoaded: Boolean
        get() = loaded.get() && !closed.get()

    val currentModelPath: String?
        get() = loadedModelPath

    val currentCapabilities: LiteRtModelCapabilities
        get() = activeCapabilities

    val currentBackendMode: LiteRtBackendMode
        get() = activeBackendMode

    fun setAgentListener(listener: AgentExecutionListener?) {
        phoneTools.setTurnListener(listener)
    }

    fun cancelPendingConfirmations() {
        phoneTools.cancelAllPendingConfirmations()
    }

    private fun sanitizeTemperature(temperature: Double): Double =
        if (!temperature.isFinite()) 0.6 else temperature.coerceIn(0.0, 2.0)

    private fun sanitizeConfig(config: LiteRtInferenceConfig): LiteRtInferenceConfig =
        config.copy(
            temperature = sanitizeTemperature(config.temperature),
            topK = config.topK.coerceIn(1, 200),
            topP = if (!config.topP.isFinite()) 0.95 else config.topP.coerceIn(0.05, 1.0),
            maxOutputTokens = config.maxOutputTokens.coerceIn(64, 4096),
            systemPrompt = config.systemPrompt.trim(),
            thinkingBudgetTokens = config.thinkingBudgetTokens.coerceIn(0, 2048),
        )

    fun updateInferenceConfig(config: LiteRtInferenceConfig) {
        targetConfig = sanitizeConfig(config)
    }

    suspend fun loadModel(
        modelPath: String,
        inferenceConfig: LiteRtInferenceConfig,
        preferredMode: LiteRtBackendMode? = null,
        cpuThreads: Int = 6,
        cacheKey: String = modelPath,
    ): Result<LiteRtLoadResult> {
        if (closed.get()) {
            return Result.failure(IllegalStateException("LiteRT engine has already been closed"))
        }
        val cleanConfig = sanitizeConfig(inferenceConfig)
        targetConfig = cleanConfig
        cancel()

        return opMutex.withLock {
            withContext(npuDispatcher) {
                if (closed.get()) {
                    stateRef.set(EngineLifecycleState.UNLOADED)
                    return@withContext Result.failure(IllegalStateException("LiteRT engine has already been closed"))
                }

                stateRef.set(EngineLifecycleState.LOADING)
                val initStartNs = System.nanoTime()
                releaseResourcesOnExecutor()

                val capabilities = inspectModelCapabilities(modelPath)
                val configuredMaxTokens = computeDynamicMaxNumTokens(capabilities.maxContextTokens)
                configuredMaxNumTokens = configuredMaxTokens
                val cacheDir = prepareNamespacedCacheDir(modelPath = modelPath, cacheKey = cacheKey)
                activeCacheKey = cacheKey
                loadedModelPath = modelPath

                ExperimentalFlags.enableBenchmark = true
                if (capabilities.supportsSpeculativeDecoding) {
                    ExperimentalFlags.enableSpeculativeDecoding = cleanConfig.speculativeDecoding
                } else {
                    ExperimentalFlags.enableSpeculativeDecoding = null
                }

                val candidates = buildCandidateBackends(preferredMode)
                val skippedNotes = mutableListOf<String>()
                var initializedEngine: Engine? = null
                var effectiveCapabilities: LiteRtModelCapabilities = capabilities
                var chosenMode: LiteRtBackendMode? = null

                for (candidate in candidates) {
                    if (closed.get()) {
                        return@withContext Result.failure(IllegalStateException("LiteRT engine closed during initialization"))
                    }
                    val reqType = candidate.toBackendType()
                    if (capabilities.supportedTextBackends.isNotEmpty() &&
                        reqType !in capabilities.supportedTextBackends
                    ) {
                        skippedNotes.add("${candidate.shortName} unsupported by model metadata")
                        continue
                    }

                    val attempt = tryInitializeEngine(
                        modelPath = modelPath,
                        backendMode = candidate,
                        capabilities = capabilities,
                        cpuThreads = cpuThreads.coerceIn(1, 8),
                        maxNumTokens = configuredMaxTokens,
                        cacheDirPath = cacheDir.absolutePath,
                    )
                    attempt.onSuccess { (eng, effCaps, note) ->
                        initializedEngine = eng
                        effectiveCapabilities = effCaps
                        chosenMode = candidate
                        if (note != null) skippedNotes.add(note)
                    }.onFailure { err ->
                        val reason = (err.message ?: err.javaClass.simpleName)
                            .lineSequence()
                            .firstOrNull()
                            .orEmpty()
                            .take(72)
                        skippedNotes.add("${candidate.shortName} failed ($reason)")
                    }
                    if (initializedEngine != null) break
                }

                val readyEngine = initializedEngine
                val readyBackend = chosenMode
                if (readyEngine == null || readyBackend == null) {
                    stateRef.set(EngineLifecycleState.UNLOADED)
                    val summary = if (skippedNotes.isEmpty()) {
                        "No compatible LiteRT-LM backend initialized"
                    } else {
                        skippedNotes.joinToString("; ")
                    }
                    return@withContext Result.failure(IllegalStateException(summary))
                }

                if (closed.get()) {
                    stateRef.set(EngineLifecycleState.UNLOADED)
                    if (readyEngine.isInitialized()) {
                        runCatching { readyEngine.close() }
                    }
                    return@withContext Result.failure(IllegalStateException("LiteRT engine closed during initialization"))
                }

                val warmUpStartNs = System.nanoTime()
                performOneTokenWarmUpOnExecutor(readyEngine, effectiveCapabilities, cleanConfig)
                val warmUpMs = ((System.nanoTime() - warmUpStartNs) / 1_000_000L).coerceAtLeast(1L)

                return@withContext try {
                    val freshConversation = createConversationOnExecutor(readyEngine, effectiveCapabilities, cleanConfig)
                    engine = readyEngine
                    conversation = freshConversation
                    activeConversationRef.set(freshConversation)
                    activeBackendMode = readyBackend
                    activeCapabilities = effectiveCapabilities
                    activeConversationConfig = cleanConfig
                    cumulativeSessionTokens = estimateTokenCount(resolveSystemPromptForConfig(effectiveCapabilities, cleanConfig))
                    hasConversationTurns = false
                    needsHistoryResync = false
                    cachedInitTimeSec = (System.nanoTime() - initStartNs) / 1_000_000_000.0
                    loaded.set(true)
                    stateRef.set(EngineLifecycleState.READY)

                    val fallbackNote = skippedNotes.takeIf { it.isNotEmpty() }?.joinToString(" · ")
                    Result.success(
                        LiteRtLoadResult(
                            activeBackend = readyBackend,
                            backendBadge = readyBackend.badgeLabel,
                            fallbackNote = fallbackNote,
                            capabilities = effectiveCapabilities,
                            configuredMaxTokens = configuredMaxTokens,
                            cacheFolderName = cacheDir.name,
                            warmUpMs = warmUpMs,
                        )
                    )
                } catch (t: Throwable) {
                    stateRef.set(EngineLifecycleState.UNLOADED)
                    if (readyEngine.isInitialized()) {
                        runCatching { readyEngine.close() }
                    }
                    if (t is CancellationException) throw t
                    Result.failure(t)
                }
            }
        }
    }

    suspend fun generate(
        prompt: String,
        imagePath: String? = null,
        audioPath: String? = null,
        recentHistory: List<LiteRtHistoryTurn> = emptyList(),
        forceHistoryResync: Boolean = false,
        inferenceConfig: LiteRtInferenceConfig = targetConfig,
        onThought: (String) -> Unit = {},
        onToken: (String) -> Unit,
    ): LiteRtTurnResult {
        val cleanConfig = sanitizeConfig(inferenceConfig)
        targetConfig = cleanConfig

        if (closed.get()) {
            return emptyErrorResult("Engine closed", cancelled = false)
        }

        return opMutex.withLock {
            withContext(npuDispatcher) {
                if (closed.get()) {
                    return@withContext emptyErrorResult("Engine closed", cancelled = false)
                }
                val eng = engine
                if (eng == null || !eng.isInitialized()) {
                    throw IllegalStateException("LiteRT model is not loaded")
                }

                if (!imagePath.isNullOrBlank() && !activeCapabilities.supportsVision) {
                    return@withContext emptyErrorResult(
                        "Loaded model does not include a vision encoder for images",
                        cancelled = false,
                    )
                }
                if (!audioPath.isNullOrBlank() && !activeCapabilities.supportsAudio) {
                    return@withContext emptyErrorResult(
                        "Loaded model does not include an audio encoder for voice",
                        cancelled = false,
                    )
                }

                cancelRequested.set(false)
                stateRef.set(EngineLifecycleState.GENERATING)
                try {
                    val maxOut = cleanConfig.maxOutputTokens.coerceIn(64, 4096)
                    val perTurnThinking = if (activeCapabilities.supportsThinking) {
                        ThinkingConfig(
                            enableThinking = cleanConfig.thinkingEnabled,
                            thinkingTokenBudget = if (cleanConfig.thinkingEnabled) cleanConfig.thinkingBudgetTokens else 0,
                        )
                    } else {
                        null
                    }

                    val sysText = resolveSystemPromptForConfig(activeCapabilities, cleanConfig)
                    val mediaTokens = estimateMediaTokens(imagePath, audioPath)
                    val toolsToggleChanged = cleanConfig.toolsEnabled != activeConversationConfig.toolsEnabled
                    val systemPromptChanged = cleanConfig.systemPrompt.trim() !=
                        activeConversationConfig.systemPrompt.trim()
                    val languageDirectiveChanged = cleanConfig.turnLanguageDirective.trim() !=
                        activeConversationConfig.turnLanguageDirective.trim()
                    val proactiveOverflow = cumulativeSessionTokens + estimateTokenCount(prompt) + mediaTokens + maxOut >
                        (configuredMaxNumTokens * PROACTIVE_COMPACT_RATIO).toInt()

                    var conv = conversation
                    var fallbackPromptPrefix = ""
                    var contextCompacted = false
                    var recoveryNote: String? = null

                    var mustReseed = conv == null ||
                        !conv.isAlive ||
                        needsHistoryResync ||
                        forceHistoryResync ||
                        toolsToggleChanged ||
                        systemPromptChanged ||
                        languageDirectiveChanged ||
                        proactiveOverflow ||
                        (!hasConversationTurns && recentHistory.isNotEmpty())

                    if (proactiveOverflow && !needsHistoryResync && conv != null) {
                        contextCompacted = true
                        recoveryNote = "Context auto-compacted to recent turns"
                    }

                    val startNs = System.nanoTime()
                    var firstTokenNs = 0L
                    var chunkCount = 0
                    var emittedChars = 0
                    var cancelled = false
                    var truncated = false
                    var earlyStoppedOnToolCall = false
                    var errorMessage: String? = null
                    var lastErrorThrowable: Throwable? = null
                    var benchmark: com.google.ai.edge.litertlm.BenchmarkInfo? = null
                    val thoughtBuf = StringBuilder()
                    val rawBuf = StringBuilder()

                    activeGenerateJob.set(currentCoroutineContext()[Job])
                    try {
                        for (attempt in 0..1) {
                            if (mustReseed || conv == null || !conv.isAlive) {
                                val seedHistory = if (attempt == 1 || proactiveOverflow) {
                                    recentHistory.takeLast(RECOVERY_COMPACT_TURNS)
                                } else {
                                    recentHistory
                                }
                                val seedCap = if (attempt == 1 || proactiveOverflow) RECOVERY_COMPACT_TURNS else MAX_RESYNC_TURNS
                                val seeded = seedConversationWithBudgetOnExecutor(
                                    eng = eng,
                                    capabilities = activeCapabilities,
                                    config = cleanConfig,
                                    history = seedHistory,
                                    sysText = sysText,
                                    promptText = prompt,
                                    mediaTokens = mediaTokens,
                                    maxTurnsCap = seedCap,
                                )
                                conv = seeded.first
                                fallbackPromptPrefix = seeded.second
                                mustReseed = false
                            } else if (!hasConversationTurns && cleanConfig != activeConversationConfig) {
                                closeConversationOnExecutor()
                                conv = createConversationOnExecutor(eng, activeCapabilities, cleanConfig)
                                conversation = conv
                                activeConversationRef.set(conv)
                                activeConversationConfig = cleanConfig
                                fallbackPromptPrefix = ""
                            }

                            val effectivePrompt = if (fallbackPromptPrefix.isNotEmpty()) {
                                fallbackPromptPrefix + prompt
                            } else {
                                prompt
                            }
                            val turnContents = buildTurnContents(
                                prompt = effectivePrompt,
                                imagePath = imagePath,
                                audioPath = audioPath,
                            )

                            firstTokenNs = 0L
                            chunkCount = 0
                            emittedChars = 0
                            cancelled = false
                            truncated = false
                            earlyStoppedOnToolCall = false
                            errorMessage = null
                            lastErrorThrowable = null
                            thoughtBuf.setLength(0)
                            rawBuf.setLength(0)

                            hasConversationTurns = true
                            val activeConv = conv
                            activeGeneratingConversationRef.set(activeConv)
                            try {
                                activeConv.sendMessageAsync(
                                    turnContents,
                                    emptyMap(),
                                    null,
                                    null,
                                    null,
                                    maxOut,
                                    perTurnThinking,
                                ).collect { message ->
                                    if (closed.get() || cancelRequested.get()) {
                                        cancelled = true
                                        throw StreamStoppedException()
                                    }

                                    val thoughtChunk = message.channels["thought"]
                                    if (!thoughtChunk.isNullOrEmpty()) {
                                        if (firstTokenNs == 0L) {
                                            firstTokenNs = System.nanoTime()
                                        }
                                        thoughtBuf.append(thoughtChunk)
                                        onThought(thoughtChunk)
                                    }

                                    val structuredToolText = if (!activeCapabilities.supportsFunctionCalling &&
                                        cleanConfig.toolsEnabled &&
                                        message.toolCalls.isNotEmpty()
                                    ) {
                                        val firstTc = message.toolCalls.first()
                                        val argsJson = JSONObject()
                                        firstTc.arguments.forEach { (k, v) -> argsJson.put(k, v ?: JSONObject.NULL) }
                                        val payload = JSONObject().apply {
                                            put("name", firstTc.name)
                                            put("args", argsJson)
                                        }
                                        "<tool_call>$payload</tool_call>"
                                    } else {
                                        ""
                                    }

                                    val contentText = message.toString()
                                    val piece = if (structuredToolText.isNotEmpty()) {
                                        if (contentText.isEmpty()) structuredToolText else "$contentText\n$structuredToolText"
                                    } else {
                                        contentText
                                    }
                                    if (piece.isNotEmpty()) {
                                        val remaining = MAX_OUTPUT_CHARS - emittedChars
                                        if (remaining <= 0) {
                                            truncated = true
                                            cancelConversationProcessSafely(activeConv)
                                            throw StreamStoppedException()
                                        }
                                        val clipped = if (piece.length > remaining) piece.substring(0, remaining) else piece
                                        if (firstTokenNs == 0L) {
                                            firstTokenNs = System.nanoTime()
                                        }
                                        chunkCount++
                                        emittedChars += clipped.length
                                        rawBuf.append(clipped)
                                        onToken(clipped)
                                        if (!activeCapabilities.supportsFunctionCalling &&
                                            cleanConfig.toolsEnabled &&
                                            (rawBuf.indexOf("</tool_call>", ignoreCase = true) >= 0 ||
                                                rawBuf.indexOf("|>", ignoreCase = true) >= 0) &&
                                            rawBuf.indexOf("<tool_result", ignoreCase = true) >= 0
                                        ) {
                                            earlyStoppedOnToolCall = true
                                            cancelConversationProcessSafely(activeConv)
                                            throw StreamStoppedException()
                                        }
                                        if (clipped.length < piece.length) {
                                            truncated = true
                                            cancelConversationProcessSafely(activeConv)
                                            throw StreamStoppedException()
                                        }
                                    }
                                }
                            } catch (_: StreamStoppedException) {
                                if (!truncated && !earlyStoppedOnToolCall) cancelled = true
                            } catch (_: CancellationException) {
                                cancelled = true
                                cancelConversationProcessSafely(activeConv)
                            } catch (t: Throwable) {
                                lastErrorThrowable = t
                                errorMessage = t.message ?: t.javaClass.simpleName
                            } finally {
                                activeGeneratingConversationRef.compareAndSet(activeConv, null)
                            }

                            val err = lastErrorThrowable
                            if (attempt == 0 &&
                                !cancelled &&
                                !closed.get() &&
                                err != null &&
                                isContextOverflowError(err)
                            ) {
                                closeConversationOnExecutor()
                                conv = null
                                hasConversationTurns = false
                                mustReseed = true
                                contextCompacted = true
                                recoveryNote = "Context full — auto-compacted to last $RECOVERY_COMPACT_TURNS turns"
                                continue
                            }
                            break
                        }
                    } finally {
                        activeGenerateJob.set(null)
                    }

                    val activeConvAfter = conversation
                    benchmark = if (!cancelled && !earlyStoppedOnToolCall && activeConvAfter != null && activeConvAfter.isAlive) {
                        runCatching { activeConvAfter.getBenchmarkInfo() }.getOrNull()
                    } else {
                        null
                    }

                    if (cancelled || earlyStoppedOnToolCall || errorMessage != null) {
                        // Discard interrupted/hallucinated native session and mark history resync required
                        // so the next turn re-hydrates clean turns / <tool_call> state cleanly.
                        closeConversationOnExecutor()
                        hasConversationTurns = false
                        needsHistoryResync = true
                        cumulativeSessionTokens = estimateTokenCount(sysText)
                    } else {
                        cumulativeSessionTokens += estimateTokenCount(prompt) +
                            mediaTokens +
                            estimateTokenCount(rawBuf.toString()) +
                            estimateTokenCount(thoughtBuf.toString()) + 8
                    }

                    val endNs = System.nanoTime()
                    val measuredTtftMs = if (firstTokenNs > 0L) {
                        ((firstTokenNs - startNs) / 1_000_000L).toInt().coerceAtLeast(1)
                    } else {
                        ((endNs - startNs) / 1_000_000L).toInt().coerceAtLeast(1)
                    }
                    val decodeWindowNs = if (firstTokenNs > 0L && chunkCount > 1) {
                        endNs - firstTokenNs
                    } else {
                        endNs - startNs
                    }
                    val measuredTokPerSec = chunkCount / (decodeWindowNs / 1_000_000_000.0).coerceAtLeast(1e-6)

                    val decodeTokPerSec = benchmark?.lastDecodeTokensPerSecond
                        ?.takeIf { it.isFinite() && it > 0.0 }
                        ?: measuredTokPerSec
                    val prefillTokPerSec = benchmark?.lastPrefillTokensPerSecond
                        ?.takeIf { it.isFinite() && it > 0.0 }
                        ?: 0.0
                    val ttftMs = benchmark?.timeToFirstTokenInSecond
                        ?.takeIf { it.isFinite() && it > 0.0 }
                        ?.let { (it * 1000.0).roundToInt() }
                        ?: measuredTtftMs
                    val decodeTokens = benchmark?.lastDecodeTokenCount?.takeIf { it > 0 } ?: chunkCount
                    val prefillTokens = benchmark?.lastPrefillTokenCount?.takeIf { it >= 0 } ?: 0
                    val initSec = benchmark?.initTimeInSecond
                        ?.takeIf { it.isFinite() && it > 0.0 }
                        ?: cachedInitTimeSec

                    val prefillPart = if (prefillTokPerSec > 0.0) {
                        "${"%.1f".format(Locale.US, prefillTokPerSec)} tok/s prefill"
                    } else {
                        "$decodeTokens tokens"
                    }
                    val statusSuffix = when {
                        cancelled -> " · cancelled"
                        truncated -> " · limit reached"
                        errorMessage != null -> " · error: $errorMessage"
                        contextCompacted -> " · context compacted"
                        else -> ""
                    }
                    val summary = "${"%.1f".format(Locale.US, decodeTokPerSec)} tok/s · $ttftMs ms TTFT · $prefillPart · ${activeBackendMode.badgeLabel}$statusSuffix"

                    LiteRtTurnResult(
                        summaryLine = summary,
                        decodeTokPerSec = decodeTokPerSec,
                        prefillTokPerSec = prefillTokPerSec,
                        ttftMs = ttftMs,
                        prefillTokens = prefillTokens,
                        decodeTokens = decodeTokens,
                        initTimeSec = initSec,
                        activeBackendLabel = activeBackendMode.badgeLabel,
                        thoughtText = thoughtBuf.toString().trim(),
                        rawText = rawBuf.toString(),
                        cancelled = cancelled,
                        truncated = truncated,
                        errorMessage = errorMessage,
                        contextCompacted = contextCompacted,
                        recoveryNote = recoveryNote,
                    )
                } finally {
                    stateRef.set(
                        if (!closed.get() && engine?.isInitialized() == true) {
                            EngineLifecycleState.READY
                        } else {
                            EngineLifecycleState.UNLOADED
                        }
                    )
                }
            }
        }
    }

    private fun cancelConversationProcessSafely(targetConv: Conversation?) {
        if (targetConv == null) return
        synchronized(nativeLifecycleLock) {
            if (activeGeneratingConversationRef.get() === targetConv && targetConv.isAlive) {
                runCatching { targetConv.cancelProcess() }
            }
        }
    }

    fun cancel() {
        cancelRequested.set(true)
        stateRef.compareAndSet(EngineLifecycleState.GENERATING, EngineLifecycleState.CANCELLING)
        phoneTools.cancelAllPendingConfirmations()
        if (closed.get()) return
        val conv = activeGeneratingConversationRef.get() ?: return
        runCatching {
            cancelExecutor.execute {
                cancelConversationProcessSafely(conv)
            }
        }
    }

    suspend fun resetConversation(): Result<Unit> {
        if (closed.get()) {
            return Result.failure(IllegalStateException("LiteRT engine has already been closed"))
        }
        cancel()
        return opMutex.withLock {
            withContext(npuDispatcher) {
                if (closed.get()) {
                    return@withContext Result.failure(IllegalStateException("LiteRT engine has already been closed"))
                }
                try {
                    closeConversationOnExecutor()
                    val eng = engine
                    if (eng != null && eng.isInitialized()) {
                        val cfg = targetConfig
                        val fresh = createConversationOnExecutor(eng, activeCapabilities, cfg)
                        conversation = fresh
                        activeConversationRef.set(fresh)
                        activeConversationConfig = cfg
                        cumulativeSessionTokens = estimateTokenCount(resolveSystemPromptForConfig(activeCapabilities, cfg))
                        hasConversationTurns = false
                        needsHistoryResync = false
                        stateRef.set(EngineLifecycleState.READY)
                    } else {
                        stateRef.set(EngineLifecycleState.UNLOADED)
                    }
                    Result.success(Unit)
                } catch (t: Throwable) {
                    if (t is CancellationException) throw t
                    Result.failure(t)
                }
            }
        }
    }

    /**
     * Best-effort predictive session pre-warming driven by [PredictivePrefillController]
     * when idle and within [SiliconThermalTier.OPTIMAL]. Never blocks active loads/generation.
     */
    suspend fun prewarmConversation(
        recentHistory: List<LiteRtHistoryTurn> = emptyList(),
        inferenceConfig: LiteRtInferenceConfig = targetConfig,
    ): Boolean {
        if (closed.get() || !isLoaded) return false
        if (!opMutex.tryLock()) return false
        return try {
            withContext(npuDispatcher) {
                if (closed.get() || !loaded.get()) return@withContext false
                val eng = engine ?: return@withContext false
                if (!eng.isInitialized()) return@withContext false

                val cleanConfig = sanitizeConfig(inferenceConfig)
                val alreadyWarm = conversation?.isAlive == true &&
                    !needsHistoryResync &&
                    cleanConfig.turnLanguageDirective == activeConversationConfig.turnLanguageDirective &&
                    cleanConfig.toolsEnabled == activeConversationConfig.toolsEnabled &&
                    cleanConfig.systemPrompt == activeConversationConfig.systemPrompt
                if (alreadyWarm) return@withContext true

                val sysText = resolveSystemPromptForConfig(activeCapabilities, cleanConfig)
                seedConversationWithBudgetOnExecutor(
                    eng = eng,
                    capabilities = activeCapabilities,
                    config = cleanConfig,
                    history = recentHistory,
                    sysText = sysText,
                    promptText = "",
                    mediaTokens = 0,
                    maxTurnsCap = MAX_RESYNC_TURNS,
                )
                targetConfig = cleanConfig
                stateRef.set(EngineLifecycleState.READY)
                true
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (_: Throwable) {
            false
        } finally {
            opMutex.unlock()
        }
    }

    /**
     * Invalidates active native conversation state so restoring a saved [ChatSession]
     * cleanly re-hydrates `initialMessages` on the very next turn.
     */
    suspend fun markNeedsHistoryResync() {
        if (closed.get()) return
        cancel()
        opMutex.withLock {
            withContext(npuDispatcher) {
                closeConversationOnExecutor()
                hasConversationTurns = false
                needsHistoryResync = true
            }
        }
    }

    /**
     * Releases active Conversation & Engine memory while intentionally preserving
     * namespaced compiled artifacts under `litert_npu_cache/` for fast cold restarts.
     */
    suspend fun unload() {
        cancel()
        if (closed.get()) return
        opMutex.withLock {
            withContext(npuDispatcher) {
                releaseResourcesOnExecutor()
            }
        }
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) {
            return
        }
        cancelRequested.set(true)
        stateRef.set(EngineLifecycleState.UNLOADED)
        phoneTools.cancelAllPendingConfirmations()
        activeGenerateJob.getAndSet(null)?.cancel()
        val activeConv = activeGeneratingConversationRef.get()
        if (activeConv != null) {
            runCatching {
                cancelExecutor.execute {
                    cancelConversationProcessSafely(activeConv)
                }
            }
        }
        if (Thread.currentThread() === executorThread.get()) {
            releaseResourcesOnExecutor()
            executor.shutdown()
            cancelExecutor.shutdown()
            return
        }
        runCatching {
            executor.execute {
                cancelConversationProcessSafely(activeGeneratingConversationRef.get())
                releaseResourcesOnExecutor()
                executor.shutdown()
                cancelExecutor.shutdown()
            }
        }.onFailure {
            executor.shutdown()
            cancelExecutor.shutdown()
        }
    }

    private fun inspectModelCapabilities(modelPath: String): LiteRtModelCapabilities =
        runCatching {
            ModelInfo.from(modelPath).use { info ->
                val modalities = info.inputModalities()
                val textBackends = runCatching { info.supportedBackends(Modality.TEXT) }.getOrDefault(emptyList())
                val visionBackends = if (modalities.vision) {
                    runCatching { info.supportedBackends(Modality.VISION) }.getOrDefault(emptyList())
                } else {
                    emptyList()
                }
                val audioBackends = if (modalities.audio) {
                    runCatching { info.supportedBackends(Modality.AUDIO) }.getOrDefault(emptyList())
                } else {
                    emptyList()
                }
                val llm = info as? ModelInfo.Llm
                LiteRtModelCapabilities(
                    supportsText = modalities.text,
                    supportsVision = modalities.vision,
                    supportsAudio = modalities.audio,
                    supportsThinking = llm?.supportsThinking() == true,
                    supportsSpeculativeDecoding = llm?.hasSpeculativeDecodingSupport() == true,
                    supportsFunctionCalling = llm?.supportsFunctionCalling() == true,
                    supportedTextBackends = textBackends,
                    supportedVisionBackends = visionBackends,
                    supportedAudioBackends = audioBackends,
                    maxContextTokens = runCatching { info.maxContextTokens() }.getOrDefault(8192),
                    socName = runCatching { info.socName(Modality.TEXT).orEmpty() }.getOrDefault(""),
                )
            }
        }.getOrDefault(LiteRtModelCapabilities())

    private fun computeDynamicMaxNumTokens(modelMaxTokens: Int): Int {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(memInfo)
        val availMb = memInfo.availMem / (1024L * 1024L)
        val ramCap = when {
            memInfo.lowMemory -> MIN_CONTEXT_TOKENS
            availMb >= 4600L -> MAX_CONTEXT_TOKENS
            availMb >= 2600L -> MID_CONTEXT_TOKENS
            else -> MIN_CONTEXT_TOKENS
        }
        return if (modelMaxTokens in 512..ramCap) modelMaxTokens else ramCap
    }

    private fun prepareNamespacedCacheDir(modelPath: String, cacheKey: String): File {
        val cacheRoot = File(context.cacheDir, NPU_CACHE_SUBDIR).apply { mkdirs() }
        val fileLen = runCatching { File(modelPath).length() }.getOrDefault(0L)
        val rawStem = cacheKey.substringAfter('|').substringBefore('|').ifBlank {
            File(modelPath).nameWithoutExtension
        }
        val cleanStem = rawStem.replace(Regex("[^A-Za-z0-9._-]"), "_")
            .trim('_')
            .take(28)
            .ifBlank { "model" }
        val hashSuffix = sha256Short("${cacheKey}|$fileLen")
        val folderName = "${cleanStem}_${fileLen}_${hashSuffix}"
        val targetDir = File(cacheRoot, folderName).apply {
            mkdirs()
            setLastModified(System.currentTimeMillis())
        }

        // Prune stale model cache subdirectories (including orphaned folders from prior app runs)
        // and clean any legacy flat cache files.
        cacheRoot.listFiles()?.forEach { entry ->
            if (entry.name != folderName) {
                if (entry.isDirectory) {
                    entry.deleteRecursively()
                } else {
                    entry.delete()
                }
            }
        }
        return targetDir
    }

    private fun sha256Short(input: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(input.toByteArray(Charsets.UTF_8))
        return digest.take(4).joinToString("") { "%02x".format(it) }
    }

    private fun buildCandidateBackends(preferredMode: LiteRtBackendMode?): List<LiteRtBackendMode> =
        when (preferredMode) {
            null, LiteRtBackendMode.NPU -> listOf(LiteRtBackendMode.NPU, LiteRtBackendMode.GPU, LiteRtBackendMode.CPU)
            LiteRtBackendMode.GPU -> listOf(LiteRtBackendMode.GPU, LiteRtBackendMode.CPU)
            LiteRtBackendMode.CPU -> listOf(LiteRtBackendMode.CPU)
        }

    private fun LiteRtBackendMode.toBackendType(): BackendType = when (this) {
        LiteRtBackendMode.CPU -> BackendType.CPU
        LiteRtBackendMode.GPU -> BackendType.GPU
        LiteRtBackendMode.NPU -> BackendType.NPU
    }

    private fun LiteRtBackendMode.toLiteRtBackend(threads: Int): Backend = when (this) {
        LiteRtBackendMode.CPU -> Backend.CPU(numOfThreads = threads)
        LiteRtBackendMode.GPU -> Backend.GPU()
        LiteRtBackendMode.NPU -> Backend.NPU(nativeLibraryDir = context.applicationInfo.nativeLibraryDir)
    }

    private fun selectVisionBackend(capabilities: LiteRtModelCapabilities, threads: Int): Backend? {
        if (!capabilities.supportsVision) return null
        val supported = capabilities.supportedVisionBackends
        return when {
            BackendType.GPU in supported -> Backend.GPU()
            BackendType.NPU in supported -> Backend.NPU(context.applicationInfo.nativeLibraryDir)
            BackendType.CPU in supported -> Backend.CPU(numOfThreads = threads)
            else -> Backend.GPU()
        }
    }

    private fun selectAudioBackend(capabilities: LiteRtModelCapabilities, threads: Int): Backend? {
        if (!capabilities.supportsAudio) return null
        val supported = capabilities.supportedAudioBackends
        return when {
            BackendType.CPU in supported -> Backend.CPU(numOfThreads = threads)
            BackendType.GPU in supported -> Backend.GPU()
            BackendType.NPU in supported -> Backend.NPU(context.applicationInfo.nativeLibraryDir)
            else -> Backend.CPU(numOfThreads = threads)
        }
    }

    private data class EngineAttemptResult(
        val engine: Engine,
        val capabilities: LiteRtModelCapabilities,
        val note: String?,
    )

    private fun tryInitializeEngine(
        modelPath: String,
        backendMode: LiteRtBackendMode,
        capabilities: LiteRtModelCapabilities,
        cpuThreads: Int,
        maxNumTokens: Int,
        cacheDirPath: String,
    ): Result<EngineAttemptResult> {
        val textBackend = backendMode.toLiteRtBackend(cpuThreads)
        val visionBackend = selectVisionBackend(capabilities, cpuThreads)
        val audioBackend = selectAudioBackend(capabilities, cpuThreads)
        val maxImages = if (visionBackend != null) 4 else null

        val fullConfig = EngineConfig(
            modelPath = modelPath,
            backend = textBackend,
            visionBackend = visionBackend,
            audioBackend = audioBackend,
            maxNumTokens = maxNumTokens,
            maxNumImages = maxImages,
            cacheDir = cacheDirPath,
        )
        val firstTry = initializeSingleEngine(fullConfig)
        if (firstTry.isSuccess) {
            return Result.success(EngineAttemptResult(firstTry.getOrThrow(), capabilities, null))
        }
        if (visionBackend == null && audioBackend == null) {
            return Result.failure(firstTry.exceptionOrNull() ?: IllegalStateException("Engine init failed"))
        }

        // If vision/audio encoder failed on this backend, retry text-only on the same backend.
        val textOnlyConfig = EngineConfig(
            modelPath = modelPath,
            backend = textBackend,
            visionBackend = null,
            audioBackend = null,
            maxNumTokens = maxNumTokens,
            maxNumImages = null,
            cacheDir = cacheDirPath,
        )
        val secondTry = initializeSingleEngine(textOnlyConfig)
        return secondTry.map { eng ->
            EngineAttemptResult(
                engine = eng,
                capabilities = capabilities.copy(supportsVision = false, supportsAudio = false),
                note = "${backendMode.shortName} running text-only (vision/audio encoder unavailable)",
            )
        }
    }

    private fun initializeSingleEngine(config: EngineConfig): Result<Engine> {
        val candidateEngine = Engine(config)
        return try {
            candidateEngine.initialize()
            Result.success(candidateEngine)
        } catch (t: Throwable) {
            if (candidateEngine.isInitialized()) {
                runCatching { candidateEngine.close() }
            }
            if (t is CancellationException) throw t
            Result.failure(t)
        }
    }

    private suspend fun performOneTokenWarmUpOnExecutor(
        eng: Engine,
        capabilities: LiteRtModelCapabilities,
        config: LiteRtInferenceConfig,
    ) {
        var warmConv: Conversation? = null
        try {
            warmConv = eng.createConversation(
                ConversationConfig(
                    samplerConfig = SamplerConfig(
                        topK = 1,
                        topP = 1.0,
                        temperature = 0.0,
                    ),
                    maxOutputToken = 1,
                    enableSpeculativeDecoding = if (capabilities.supportsSpeculativeDecoding) {
                        config.speculativeDecoding
                    } else {
                        null
                    },
                )
            )
            warmConv.sendMessageAsync(
                Contents.of("Hi"),
                emptyMap(),
                null,
                null,
                null,
                1,
                null,
            ).collect {
                // Consume warm-up emission so kernel/JIT caches prime prior to turn 1.
            }
        } catch (_: Throwable) {
            // Non-fatal: warm-up failure should never block returning an initialized Engine.
        } finally {
            if (warmConv != null && warmConv.isAlive) {
                runCatching { warmConv.close() }
            }
        }
    }

    private fun buildTurnContents(
        prompt: String,
        imagePath: String?,
        audioPath: String?,
    ): Contents {
        val items = mutableListOf<Content>()
        if (!imagePath.isNullOrBlank()) {
            items.add(Content.ImageFile(imagePath))
        }
        if (!audioPath.isNullOrBlank()) {
            items.add(Content.AudioFile(audioPath))
        }
        if (prompt.isNotBlank() || items.isEmpty()) {
            items.add(Content.Text(prompt))
        }
        return Contents.of(items)
    }

    private fun resolveSystemPromptForConfig(
        capabilities: LiteRtModelCapabilities,
        config: LiteRtInferenceConfig,
    ): String {
        val useNativeTools = capabilities.supportsFunctionCalling && config.toolsEnabled
        val useReActPrompt = !capabilities.supportsFunctionCalling && config.toolsEnabled
        return when {
            useNativeTools -> PromptReActAgent.combineNativeAgentPrompt(
                config.systemPrompt,
                config.turnLanguageDirective,
            )
            useReActPrompt -> PromptReActAgent.combineReActPrompt(
                config.systemPrompt,
                config.turnLanguageDirective,
            )
            else -> PromptReActAgent.combineChatPrompt(
                config.systemPrompt,
                config.turnLanguageDirective,
            )
        }
    }

    private fun seedConversationWithBudgetOnExecutor(
        eng: Engine,
        capabilities: LiteRtModelCapabilities,
        config: LiteRtInferenceConfig,
        history: List<LiteRtHistoryTurn>,
        sysText: String,
        promptText: String,
        mediaTokens: Int,
        maxTurnsCap: Int,
    ): Pair<Conversation, String> {
        closeConversationOnExecutor()
        val reservedTokens = estimateTokenCount(sysText) +
            estimateTokenCount(promptText) +
            mediaTokens +
            config.maxOutputTokens.coerceAtMost(1024)
        val trimmed = trimHistoryToTokenBudget(
            history = history,
            maxNumTokens = configuredMaxNumTokens,
            reservedPromptAndSystemTokens = reservedTokens,
            maxTurnsCap = maxTurnsCap,
        )
        val seededMessages = buildInitialMessages(trimmed)
        var fallbackPrefix = ""
        val conv = if (seededMessages.isNotEmpty()) {
            val seededResult = runCatching {
                createConversationOnExecutor(
                    eng = eng,
                    capabilities = capabilities,
                    config = config,
                    initialMessages = seededMessages,
                )
            }
            if (seededResult.isSuccess) {
                hasConversationTurns = true
                seededResult.getOrThrow()
            } else {
                // Some .litertlm packages may disallow non-empty initialMessages;
                // seed trimmed transcript text onto the turn prompt instead.
                hasConversationTurns = false
                fallbackPrefix = buildFallbackTranscriptBlock(trimmed)
                createConversationOnExecutor(eng, capabilities, config)
            }
        } else {
            hasConversationTurns = false
            createConversationOnExecutor(eng, capabilities, config)
        }

        val seededHistoryTokens = trimmed.sumOf {
            estimateTokenCount(it.userPrompt) + estimateTokenCount(it.assistantReply) + 8
        }
        cumulativeSessionTokens = estimateTokenCount(sysText) + seededHistoryTokens
        conversation = conv
        activeConversationRef.set(conv)
        activeConversationConfig = config
        needsHistoryResync = false
        return conv to fallbackPrefix
    }

    private fun buildInitialMessages(trimmedHistory: List<LiteRtHistoryTurn>): List<Message> {
        if (trimmedHistory.isEmpty()) return emptyList()
        val result = ArrayList<Message>(trimmedHistory.size * 2)
        for (turn in trimmedHistory) {
            val u = turn.userPrompt.trim()
            val a = turn.assistantReply.trim()
            if (u.isNotEmpty() && a.isNotEmpty()) {
                result.add(Message.user(u))
                result.add(Message.model(a))
            }
        }
        return result
    }

    private fun buildFallbackTranscriptBlock(trimmedHistory: List<LiteRtHistoryTurn>): String {
        val turns = trimmedHistory.filter {
            it.userPrompt.isNotBlank() && it.assistantReply.isNotBlank()
        }
        if (turns.isEmpty()) return ""
        return buildString {
            append("[Conversation history:]\n")
            for (t in turns) {
                append("User: ").append(t.userPrompt.trim()).append('\n')
                append(if (t.wasCancelled) "Assistant (paused partial reply): " else "Assistant: ")
                append(t.assistantReply.trim()).append('\n')
            }
            append("\n[Current request:]\n")
        }
    }

    private fun createConversationOnExecutor(
        eng: Engine,
        capabilities: LiteRtModelCapabilities,
        config: LiteRtInferenceConfig,
        initialMessages: List<Message> = emptyList(),
    ): Conversation {
        val useNativeTools = capabilities.supportsFunctionCalling && config.toolsEnabled
        val combinedSysText = resolveSystemPromptForConfig(capabilities, config)
        val sysInstruction = combinedSysText
            .takeIf { it.isNotEmpty() }
            ?.let { Contents.of(Content.Text(it)) }
        val sampler = SamplerConfig(
            topK = config.topK.coerceIn(1, 200),
            topP = config.topP.coerceIn(0.05, 1.0),
            temperature = sanitizeTemperature(config.temperature),
        )
        val thinkingCfg = if (capabilities.supportsThinking) {
            ThinkingConfig(
                enableThinking = config.thinkingEnabled,
                thinkingTokenBudget = if (config.thinkingEnabled) config.thinkingBudgetTokens else 0,
            )
        } else {
            null
        }
        val specDecode = if (capabilities.supportsSpeculativeDecoding) {
            config.speculativeDecoding
        } else {
            null
        }
        val maxOut = config.maxOutputTokens.coerceIn(64, 4096)

        if (useNativeTools) {
            val withToolsResult = runCatching {
                eng.createConversation(
                    ConversationConfig(
                        systemInstruction = sysInstruction,
                        initialMessages = initialMessages,
                        tools = toolProviders,
                        samplerConfig = sampler,
                        automaticToolCalling = true,
                        maxOutputToken = maxOut,
                        thinkingConfig = thinkingCfg,
                        enableSpeculativeDecoding = specDecode,
                    )
                )
            }
            if (withToolsResult.isSuccess) {
                return withToolsResult.getOrThrow()
            }
            // Fallback to Prompt ReAct mode if native ToolSet template setup rejects
            val reactSys = Contents.of(
                Content.Text(
                    PromptReActAgent.combineReActPrompt(
                        config.systemPrompt,
                        config.turnLanguageDirective,
                    )
                )
            )
            return eng.createConversation(
                ConversationConfig(
                    systemInstruction = reactSys,
                    initialMessages = initialMessages,
                    samplerConfig = sampler,
                    maxOutputToken = maxOut,
                    thinkingConfig = thinkingCfg,
                    enableSpeculativeDecoding = specDecode,
                )
            )
        }

        return eng.createConversation(
            ConversationConfig(
                systemInstruction = sysInstruction,
                initialMessages = initialMessages,
                samplerConfig = sampler,
                maxOutputToken = maxOut,
                thinkingConfig = thinkingCfg,
                enableSpeculativeDecoding = specDecode,
            )
        )
    }

    private fun closeConversationOnExecutor() {
        val conv = conversation
        conversation = null
        activeConversationRef.set(null)
        synchronized(nativeLifecycleLock) {
            activeGeneratingConversationRef.compareAndSet(conv, null)
            if (conv != null && conv.isAlive) {
                runCatching { conv.close() }
            }
        }
    }

    private fun releaseResourcesOnExecutor() {
        phoneTools.cancelAllPendingConfirmations()
        loaded.set(false)
        hasConversationTurns = false
        needsHistoryResync = false
        cumulativeSessionTokens = 0
        closeConversationOnExecutor()

        val eng = engine
        engine = null
        if (eng != null && eng.isInitialized()) {
            runCatching { eng.close() }
        }
        stateRef.set(EngineLifecycleState.UNLOADED)
    }

    private fun emptyErrorResult(message: String, cancelled: Boolean): LiteRtTurnResult =
        LiteRtTurnResult(
            summaryLine = "0.0 tok/s · 0 ms TTFT · ${activeBackendMode.badgeLabel} · error: $message",
            decodeTokPerSec = 0.0,
            prefillTokPerSec = 0.0,
            ttftMs = 0,
            prefillTokens = 0,
            decodeTokens = 0,
            initTimeSec = 0.0,
            activeBackendLabel = activeBackendMode.badgeLabel,
            thoughtText = "",
            cancelled = cancelled,
            truncated = false,
            errorMessage = message,
        )
}
