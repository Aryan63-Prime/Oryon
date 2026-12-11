package com.oryon.ai.memory

import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.EmbeddingOptions
import com.google.ai.edge.litertlm.InputData
import com.google.ai.edge.litertlm.ModelInfo
import com.google.ai.edge.litertlm.ModelType
import java.io.File
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write
import kotlin.math.sqrt

/**
 * Configuration for an optional on-device LiteRT-LM embedding model (e.g. EmbeddingGemma 2).
 */
data class ExternalEmbedderConfig(
    val modelPath: String,
    val displayName: String,
    val backendPreference: String = BACKEND_CPU,
) {
    companion object {
        const val BACKEND_CPU = "CPU"
        const val BACKEND_GPU = "GPU"
        const val BACKEND_NPU = "NPU"
    }
}

/**
 * Thread-safe hot-swappable wrapper around [MemoryEmbeddingProvider].
 *
 * Defaults to the zero-RAM [DeterministicHybridEmbedder] and can atomically upgrade to an
 * on-device LiteRT-LM [EmbeddingEngine] (e.g. EmbeddingGemma 2) or revert cleanly on failure.
 */
class SwappableEmbeddingProvider(
    private val defaultProvider: MemoryEmbeddingProvider = DeterministicHybridEmbedder(),
) : MemoryEmbeddingProvider, AutoCloseable {

    private val lock = ReentrantReadWriteLock()

    @Volatile
    private var currentDelegate: MemoryEmbeddingProvider = defaultProvider

    @Volatile
    private var currentLabel: String = DEFAULT_LABEL

    @Volatile
    private var currentConfig: ExternalEmbedderConfig? = null

    override val dimensions: Int
        get() = lock.read { currentDelegate.dimensions }

    val activeLabel: String
        get() = lock.read { currentLabel }

    val isExternalActive: Boolean
        get() = lock.read { currentConfig != null || currentDelegate !== defaultProvider }

    val activeConfig: ExternalEmbedderConfig?
        get() = lock.read { currentConfig }

    override fun embed(text: String): FloatArray =
        lock.read { currentDelegate.embed(text) }

    fun swapTo(
        provider: MemoryEmbeddingProvider,
        label: String,
        config: ExternalEmbedderConfig? = null,
    ) {
        var toClose: AutoCloseable? = null
        lock.write {
            val prev = currentDelegate
            if (prev !== defaultProvider && prev !== provider && prev is AutoCloseable) {
                toClose = prev
            }
            currentDelegate = provider
            currentLabel = label.ifBlank { DEFAULT_LABEL }
            currentConfig = config
        }
        runCatching { toClose?.close() }
    }

    fun resetToDefault() {
        swapTo(
            provider = defaultProvider,
            label = DEFAULT_LABEL,
            config = null,
        )
    }

    fun loadExternalLiteRt(
        config: ExternalEmbedderConfig,
        nativeLibDir: String? = null,
        cacheDir: String? = null,
    ): Result<String> {
        val loaded = LiteRtEmbeddingProvider.create(
            config = config,
            nativeLibDir = nativeLibDir,
            cacheDir = cacheDir,
        )
        return loaded.map { external ->
            val label = "${config.displayName.ifBlank { DEFAULT_EXTERNAL_NAME }} (${external.dimensions}d · ${external.activeBackend})"
            swapTo(
                provider = external,
                label = label,
                config = config.copy(backendPreference = external.activeBackend),
            )
            label
        }
    }

    override fun close() {
        resetToDefault()
    }

    companion object {
        const val DEFAULT_LABEL = "Deterministic 256d (Default)"
        private const val DEFAULT_EXTERNAL_NAME = "EmbeddingGemma"
    }
}

/**
 * LiteRT-LM 0.18.1 [EmbeddingEngine] adapter implementing [MemoryEmbeddingProvider].
 * Keeps the engine serialized behind an internal lock and never crashes if native libs are absent.
 */
class LiteRtEmbeddingProvider private constructor(
    private val engine: EmbeddingEngine,
    override val dimensions: Int,
    val activeBackend: String,
) : MemoryEmbeddingProvider, AutoCloseable {

    private val lifecycleLock = ReentrantReadWriteLock()
    private val inferenceLock = Any()

    @Volatile
    private var closed = false

    override fun embed(text: String): FloatArray {
        val clean = text.trim()
        if (clean.isEmpty()) return FloatArray(dimensions)
        return lifecycleLock.read {
            if (closed || !engine.isInitialized()) {
                return@read FloatArray(dimensions)
            }
            val raw = synchronized(inferenceLock) {
                if (closed) return@synchronized null
                runCatching {
                    engine.computeEmbedding(
                        listOf(InputData.Text(clean)),
                        EmbeddingOptions(normalize = true),
                    ).embedding
                }.getOrNull()
            } ?: return@read FloatArray(dimensions)

            if (raw.size != dimensions || raw.isEmpty()) {
                return@read FloatArray(dimensions)
            }
            l2Normalize(raw)
        }
    }

    override fun close() {
        lifecycleLock.write {
            if (closed) return
            closed = true
            synchronized(inferenceLock) {
                runCatching { engine.close() }
            }
        }
    }

    companion object {
        fun create(
            config: ExternalEmbedderConfig,
            nativeLibDir: String? = null,
            cacheDir: String? = null,
        ): Result<LiteRtEmbeddingProvider> = runCatching {
            val file = File(config.modelPath)
            require(file.exists() && file.isFile && file.length() > 0L) {
                "Embedding model file not found: ${config.modelPath}"
            }

            val inspectedDim: Int? = ModelInfo.from(file.absolutePath).use { info ->
                require(info.modelType == ModelType.EMBEDDING) {
                    "Selected model is ${info.modelType}; expected an EMBEDDING .litertlm package."
                }
                (info as? ModelInfo.Embedding)?.dimension()?.takeIf { it > 0 }
            }

            val candidates = buildBackendCandidates(
                preferred = config.backendPreference,
                nativeLibDir = nativeLibDir,
            )
            var lastError: Throwable? = null
            for ((label, backend) in candidates) {
                var engine: EmbeddingEngine? = null
                val attempt = runCatching {
                    val cfg = EmbeddingEngineConfig(
                        modelPath = file.absolutePath,
                        backend = backend,
                        cacheDir = cacheDir,
                    )
                    val instance = EmbeddingEngine(cfg)
                    engine = instance
                    instance.initialize()
                    val probe = instance.computeEmbedding(
                        listOf(InputData.Text("oryon probe")),
                        EmbeddingOptions(normalize = true),
                    ).embedding
                    require(probe.isNotEmpty()) { "EmbeddingEngine returned empty vector." }
                    val dims = inspectedDim ?: probe.size
                    require(dims > 0 && probe.size == dims) {
                        "Embedding dimension mismatch (expected $dims, got ${probe.size})."
                    }
                    LiteRtEmbeddingProvider(
                        engine = instance,
                        dimensions = dims,
                        activeBackend = label,
                    )
                }
                if (attempt.isSuccess) {
                    return@runCatching attempt.getOrThrow()
                }
                lastError = attempt.exceptionOrNull()
                runCatching { engine?.close() }
            }
            throw IllegalStateException(
                "Unable to initialize LiteRT EmbeddingEngine: ${lastError?.message ?: "unknown error"}",
                lastError,
            )
        }

        private fun buildBackendCandidates(
            preferred: String,
            nativeLibDir: String?,
        ): List<Pair<String, Backend>> {
            val ordered = mutableListOf<Pair<String, Backend>>()
            when (preferred.uppercase()) {
                ExternalEmbedderConfig.BACKEND_NPU -> {
                    if (!nativeLibDir.isNullOrBlank()) {
                        ordered += ExternalEmbedderConfig.BACKEND_NPU to Backend.NPU(nativeLibraryDir = nativeLibDir)
                    }
                    ordered += ExternalEmbedderConfig.BACKEND_GPU to Backend.GPU()
                    ordered += ExternalEmbedderConfig.BACKEND_CPU to Backend.CPU()
                }
                ExternalEmbedderConfig.BACKEND_GPU -> {
                    ordered += ExternalEmbedderConfig.BACKEND_GPU to Backend.GPU()
                    ordered += ExternalEmbedderConfig.BACKEND_CPU to Backend.CPU()
                }
                else -> {
                    ordered += ExternalEmbedderConfig.BACKEND_CPU to Backend.CPU()
                    ordered += ExternalEmbedderConfig.BACKEND_GPU to Backend.GPU()
                }
            }
            return ordered
        }

        internal fun l2Normalize(vec: FloatArray): FloatArray {
            val out = FloatArray(vec.size)
            var sumSq = 0.0
            for (i in vec.indices) {
                val v = vec[i]
                if (!v.isFinite()) return FloatArray(vec.size)
                out[i] = v
                sumSq += v.toDouble() * v.toDouble()
            }
            val norm = sqrt(sumSq)
            if (norm <= 1e-12 || !norm.isFinite()) return FloatArray(vec.size)
            val inv = (1.0 / norm).toFloat()
            for (i in out.indices) {
                out[i] *= inv
            }
            return out
        }
    }
}
