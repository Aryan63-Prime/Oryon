package com.oryon.ai.voice

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import com.oryon.ai.agent.UserLanguage
import com.oryon.ai.memory.MemoryPrivacyFilter
import com.oryon.ai.memory.MemorySource
import com.oryon.ai.memory.RememberOutcome
import com.oryon.ai.memory.SecondBrainRepository
import java.util.Locale

/**
 * Pure-Kotlin accumulator for continuous Audio Scribe meeting/voice-memo transcripts.
 */
class AudioScribeSession(
    private val startedAtMs: Long = System.currentTimeMillis(),
) {
    private val segments = mutableListOf<String>()

    fun appendSegment(raw: String): Boolean {
        val clean = raw.trim()
        if (clean.length < 2) return false
        if (segments.lastOrNull()?.equals(clean, ignoreCase = true) == true) return false
        segments.add(clean)
        return true
    }

    fun currentTranscript(): String = segments.joinToString(" ").trim()

    fun wordCount(): Int = currentTranscript().split(WHITESPACE_REGEX).count { it.isNotEmpty() }

    fun durationSeconds(nowMs: Long = System.currentTimeMillis()): Long =
        ((nowMs - startedAtMs) / 1000L).coerceAtLeast(1L)

    suspend fun saveToSecondBrain(
        repository: SecondBrainRepository,
        title: String = "Audio Scribe",
        nowMs: Long = System.currentTimeMillis(),
    ): RememberOutcome {
        val transcript = currentTranscript()
        if (transcript.length < 4) return RememberOutcome.EmptyOrTooShort
        val rejection = MemoryPrivacyFilter.rejectionReason(transcript)
        if (rejection != null) return RememberOutcome.RejectedPrivacy(rejection)
        val secs = durationSeconds(nowMs)
        val mm = secs / 60
        val ss = secs % 60
        val labeled = String.format(Locale.US, "[Audio Scribe %02d:%02d] %s", mm, ss, transcript)
        return repository.remember(
            text = labeled,
            source = MemorySource.USER_NOTE,
            sourceLabel = title.trim().ifBlank { "Audio Scribe" },
            nowMs = nowMs,
            tags = listOf("audio_scribe"),
        )
    }

    fun clear() = segments.clear()

    companion object {
        private val WHITESPACE_REGEX = Regex("\\s+")
    }
}

class OryonOfflineStt(context: Context) {
    private val appCtx = context.applicationContext
    private var recognizer: SpeechRecognizer? = null

    @Volatile
    var isListening: Boolean = false
        private set

    fun isAvailable(): Boolean = SpeechRecognizer.isRecognitionAvailable(appCtx)

    fun startListening(
        language: UserLanguage = UserLanguage.ENGLISH,
        onPartial: (String) -> Unit,
        onFinal: (String) -> Unit,
        onError: (String) -> Unit,
    ): Boolean {
        if (!isAvailable()) {
            onError("Offline speech recognition is unavailable on this device.")
            return false
        }
        stopListening()
        val sr = runCatching { SpeechRecognizer.createSpeechRecognizer(appCtx) }.getOrNull() ?: run {
            onError("Failed to initialize SpeechRecognizer.")
            return false
        }
        recognizer = sr
        sr.setRecognitionListener(
            object : RecognitionListener {
                override fun onReadyForSpeech(params: Bundle?) {
                    isListening = true
                }

                override fun onBeginningOfSpeech() = Unit
                override fun onRmsChanged(rmsdB: Float) = Unit
                override fun onBufferReceived(buffer: ByteArray?) = Unit
                override fun onEndOfSpeech() {
                    isListening = false
                }

                override fun onError(error: Int) {
                    isListening = false
                    val msg = when (error) {
                        SpeechRecognizer.ERROR_AUDIO -> "Audio recording error"
                        SpeechRecognizer.ERROR_NO_MATCH -> "No speech detected"
                        SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "Speech timeout"
                        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Microphone permission required"
                        else -> "Offline speech error ($error)"
                    }
                    onError(msg)
                }

                override fun onResults(results: Bundle?) {
                    isListening = false
                    val best = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty()
                    if (best.isNotBlank()) onFinal(best.trim()) else onError("No speech detected")
                }

                override fun onPartialResults(partialResults: Bundle?) {
                    val partial = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty()
                    if (partial.isNotBlank()) onPartial(partial.trim())
                }

                override fun onEvent(eventType: Int, params: Bundle?) = Unit
            },
        )

        val localeTag = when (language) {
            UserLanguage.HINDI_DEVANAGARI -> "hi-IN"
            UserLanguage.HINGLISH -> "en-IN"
            UserLanguage.ENGLISH -> "en-US"
        }
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, localeTag)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
        }
        isListening = true
        runCatching { sr.startListening(intent) }.onFailure {
            isListening = false
            onError(it.message ?: "Failed to start offline speech recognizer")
            return false
        }
        return true
    }

    fun stopListening() {
        isListening = false
        runCatching { recognizer?.stopListening() }
        runCatching { recognizer?.cancel() }
        runCatching { recognizer?.destroy() }
        recognizer = null
    }

    fun destroy() = stopListening()
}
