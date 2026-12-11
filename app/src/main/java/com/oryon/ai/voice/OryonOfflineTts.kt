package com.oryon.ai.voice

import android.content.Context
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import com.oryon.ai.agent.UserLanguage
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.Locale
import java.util.UUID

/**
 * Offline-first Android TextToSpeech wrapper supporting queued sentence-by-sentence streaming,
 * instant barge-in cancellation, and automatic English / Hinglish / Hindi locale mirroring.
 */
class OryonOfflineTts(context: Context) {
    private val appCtx = context.applicationContext
    private val lock = Any()

    @Volatile
    private var tts: TextToSpeech? = null

    @Volatile
    private var ready: Boolean = false

    private val pendingQueue = PendingUtteranceQueue()

    private val _isSpeaking = MutableStateFlow(false)
    val isSpeaking: StateFlow<Boolean> = _isSpeaking.asStateFlow()

    fun ensureInitialized(onReady: (() -> Unit)? = null) {
        var alreadyReady = false
        synchronized(lock) {
            if (tts != null) {
                alreadyReady = ready
            } else {
                var created: TextToSpeech? = null
                created = TextToSpeech(appCtx) { status ->
                    val ok = status == TextToSpeech.SUCCESS
                    val (engineToSpeak, drained) = synchronized(lock) {
                        val activeEngine = tts ?: created
                        ready = ok && activeEngine != null
                        if (ready && activeEngine != null) {
                            activeEngine.setOnUtteranceProgressListener(
                                object : UtteranceProgressListener() {
                                    override fun onStart(utteranceId: String?) {
                                        _isSpeaking.value = true
                                    }

                                    override fun onDone(utteranceId: String?) {
                                        _isSpeaking.value = tts?.isSpeaking == true
                                    }

                                    @Deprecated("Deprecated in Android SDK")
                                    override fun onError(utteranceId: String?) {
                                        _isSpeaking.value = false
                                    }

                                    override fun onError(utteranceId: String?, errorCode: Int) {
                                        _isSpeaking.value = false
                                    }
                                },
                            )
                            activeEngine to pendingQueue.drainAll()
                        } else {
                            pendingQueue.clear()
                            null to emptyList()
                        }
                    }
                    if (engineToSpeak != null) {
                        drained.forEach { queued ->
                            speakNow(engineToSpeak, queued.text, queued.language, queued.flushQueue)
                        }
                        onReady?.invoke()
                    }
                }
                tts = created
            }
        }
        if (alreadyReady) {
            onReady?.invoke()
        }
    }

    fun speakQueued(text: String, language: UserLanguage, flushQueue: Boolean = false) {
        val clean = StreamingSentenceBuffer.sanitizeForSpeech(text)
        if (clean.isEmpty()) return
        ensureInitialized()
        val engine = synchronized(lock) {
            val active = tts
            if (!ready || active == null) {
                pendingQueue.enqueue(PendingUtterance(clean, language, flushQueue))
                null
            } else {
                active
            }
        } ?: return

        speakNow(engine, clean, language, flushQueue)
    }

    private fun speakNow(
        engine: TextToSpeech,
        clean: String,
        language: UserLanguage,
        flushQueue: Boolean,
    ) {
        val targetLocale = localeFor(language)
        runCatching {
            val res = engine.setLanguage(targetLocale)
            if (res == TextToSpeech.LANG_MISSING_DATA || res == TextToSpeech.LANG_NOT_SUPPORTED) {
                engine.setLanguage(Locale.US)
            }
            // Prefer an offline voice matching the target language when installed
            engine.voices
                ?.firstOrNull { !it.isNetworkConnectionRequired && it.locale.language == targetLocale.language }
                ?.let { engine.voice = it }
        }
        val params = Bundle().apply {
            // Avoids compile-time deprecation warning on SDK 35 while enforcing offline synthesis.
            putString(KEY_OFFLINE_NETWORK_SYNTHESIS, "false")
        }
        val mode = if (flushQueue) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        val uttId = "oryon_tts_${UUID.randomUUID().toString().take(8)}"
        _isSpeaking.value = true
        runCatching { engine.speak(clean, mode, params, uttId) }
    }

    fun stopImmediately() {
        val engine = synchronized(lock) {
            pendingQueue.clear()
            tts
        }
        runCatching { engine?.stop() }
        _isSpeaking.value = false
    }

    fun shutdown() {
        synchronized(lock) {
            pendingQueue.clear()
            runCatching { tts?.stop() }
            runCatching { tts?.shutdown() }
            tts = null
            ready = false
            _isSpeaking.value = false
        }
    }

    companion object {
        private const val KEY_OFFLINE_NETWORK_SYNTHESIS = "networkTts"

        fun localeFor(language: UserLanguage): Locale = when (language) {
            UserLanguage.HINDI_DEVANAGARI -> Locale.forLanguageTag("hi-IN")
            UserLanguage.HINGLISH -> Locale.forLanguageTag("en-IN")
            UserLanguage.ENGLISH -> Locale.US
        }
    }
}

data class PendingUtterance(
    val text: String,
    val language: UserLanguage,
    val flushQueue: Boolean,
)

/**
 * Bounded FIFO queue preserving speech chunks emitted before Android's TextToSpeech
 * service completes asynchronous cold-start initialization.
 */
class PendingUtteranceQueue(private val maxSize: Int = 8) {
    private val queue = ArrayDeque<PendingUtterance>()

    fun enqueue(utterance: PendingUtterance) {
        if (maxSize <= 0) return
        if (utterance.flushQueue) {
            queue.clear()
        }
        while (queue.size >= maxSize) {
            queue.removeFirst()
        }
        queue.addLast(utterance)
    }

    fun drainAll(): List<PendingUtterance> {
        if (queue.isEmpty()) return emptyList()
        val snapshot = queue.toList()
        queue.clear()
        return snapshot
    }

    fun clear() {
        queue.clear()
    }

    fun size(): Int = queue.size
}
