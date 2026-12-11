package com.oryon.ai

interface TokenCallback {
    fun onToken(token: String)
}

object OryonEngine {
    init {
        System.loadLibrary("oryon_lm")
    }

    external fun nativeProbeHardware(nativeLibDir: String): String

    external fun nativeSetBackend(handle: Long, mode: Int): String

    external fun nativeCancelGeneration(handle: Long)

    external fun nativeResetState(handle: Long)

    external fun nativeLoadModel(
        modelPath: String,
        tokenizerPath: String,
        nativeLibDir: String,
        maxCtx: Int
    ): Long

    external fun nativeModelInfo(handle: Long): String?

    external fun nativeGenerate(
        handle: Long,
        prompt: String,
        maxTokens: Int,
        threads: Int,
        temperature: Float,
        minP: Float,
        callback: TokenCallback
    ): String?

    external fun nativeRelease(handle: Long)

    external fun nativeLoadLora(path: String): Boolean

    external fun nativeUnloadLora(): Boolean

    @Volatile
    var activeLoraPath: String? = null
        private set

    fun loadLoraSafely(path: String): Boolean {
        val clean = path.trim()
        if (clean.isEmpty()) return false
        val ok = runCatching { nativeLoadLora(clean) }.getOrDefault(false)
        if (ok) {
            activeLoraPath = clean
        }
        return ok
    }

    fun unloadLoraSafely(): Boolean {
        val hadActive = activeLoraPath != null
        val unloaded = runCatching { nativeUnloadLora() }.getOrDefault(false)
        activeLoraPath = null
        return unloaded || hadActive
    }
}
