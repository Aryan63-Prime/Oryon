package com.oryon.ai.voice

import kotlin.math.log10
import kotlin.math.sqrt

/**
 * Buffers streaming LLM tokens and emits clean, speakable sentences as soon as a sentence
 * boundary (`.`, `!`, `?`, Devanagari `।`, or newline) arrives, enabling zero-wait streaming TTS.
 */
class StreamingSentenceBuffer(
    private val minSentenceChars: Int = 18,
    private val maxSentenceChars: Int = 240,
) {
    private val buf = StringBuilder()
    private var inCodeFence = false

    fun append(token: String): List<String> {
        if (token.isEmpty()) return emptyList()
        buf.append(token)
        val emitted = mutableListOf<String>()

        while (true) {
            val raw = buf.toString()
            val fenceIdx = raw.indexOf("```")
            if (fenceIdx >= 0) {
                val beforeFence = raw.substring(0, fenceIdx)
                if (!inCodeFence && beforeFence.isNotBlank()) {
                    sanitizeForSpeech(beforeFence).takeIf { it.isNotEmpty() }?.let(emitted::add)
                }
                inCodeFence = !inCodeFence
                buf.delete(0, fenceIdx + 3)
                continue
            }
            if (inCodeFence) {
                if (buf.length > 2048) buf.clear()
                break
            }

            val splitIdx = findSentenceBoundary(raw)
            if (splitIdx > 0) {
                val piece = raw.substring(0, splitIdx)
                buf.delete(0, splitIdx)
                val clean = sanitizeForSpeech(piece)
                if (clean.isNotEmpty()) emitted.add(clean)
                continue
            }

            if (raw.length >= maxSentenceChars) {
                val spaceIdx = raw.lastIndexOf(' ', maxSentenceChars)
                val cut = if (spaceIdx >= minSentenceChars) spaceIdx + 1 else maxSentenceChars
                val piece = raw.substring(0, cut)
                buf.delete(0, cut)
                val clean = sanitizeForSpeech(piece)
                if (clean.isNotEmpty()) emitted.add(clean)
                continue
            }
            break
        }
        return emitted
    }

    fun flush(): String? {
        if (inCodeFence) {
            buf.clear()
            inCodeFence = false
            return null
        }
        val clean = sanitizeForSpeech(buf.toString())
        buf.clear()
        return clean.takeIf { it.isNotEmpty() }
    }

    fun reset() {
        buf.clear()
        inCodeFence = false
    }

    private fun findSentenceBoundary(text: String): Int {
        for (i in text.indices) {
            val c = text[i]
            val isEndPunct = c == '.' || c == '!' || c == '?' || c == '।' || c == '\n'
            if (!isEndPunct) continue
            if (i + 1 < minSentenceChars && c != '\n' && c != '।') continue
            // Avoid splitting decimal numbers like "3.14" or "1.87"
            if (c == '.' && i > 0 && i + 1 < text.length && text[i - 1].isDigit() && text[i + 1].isDigit()) {
                continue
            }
            val atEndOrWhitespace = i + 1 >= text.length || text[i + 1].isWhitespace() || c == '\n' || c == '।'
            if (atEndOrWhitespace) {
                return i + 1
            }
        }
        return -1
    }

    companion object {
        private val MD_LINK_REGEX = Regex("\\[([^\\]]+)]\\([^)]+\\)")
        private val MD_SYMBOLS_REGEX = Regex("[*_`~#>]+")
        private val MULTI_SPACE_REGEX = Regex("\\s+")

        fun sanitizeForSpeech(raw: String): String = raw
            .replace(MD_LINK_REGEX, "$1")
            .replace(MD_SYMBOLS_REGEX, " ")
            .replace(MULTI_SPACE_REGEX, " ")
            .trim()
    }
}

enum class VadEvent {
    SILENCE,
    SPEECH_ACTIVE,
    SPEECH_ENDED,
    BARGE_IN_TRIGGERED,
}

/**
 * Pure-Kotlin 16 kHz PCM16 Voice Activity Detector with adaptive noise floor,
 * end-of-speech silence detection, and barge-in interruption while TTS is playing.
 */
class AdaptiveEnergyVad(
    private val sampleRateHz: Int = 16_000,
    private val speechMarginDb: Float = 8.0f,
    private val bargeInMarginDb: Float = 13.0f,
    private val minSpeechDbfs: Float = -42.0f,
    private val onsetFramesRequired: Int = 3,
    private val silenceEndMs: Long = 1_100L,
) {
    private var noiseFloorDbfs: Float = -55.0f
    private var consecutiveSpeechFrames: Int = 0
    private var silenceAccumulatedMs: Long = 0L
    private var inSpeech: Boolean = false

    fun reset() {
        noiseFloorDbfs = -55.0f
        consecutiveSpeechFrames = 0
        silenceAccumulatedMs = 0L
        inSpeech = false
    }

    fun processFrame(pcm16: ShortArray, isTtsSpeaking: Boolean = false): VadEvent {
        if (pcm16.isEmpty()) return VadEvent.SILENCE
        val frameMs = ((pcm16.size * 1000L) / sampleRateHz.coerceAtLeast(8000)).coerceAtLeast(10L)
        val dbfs = computeRmsDbfs(pcm16)
        val threshold = (noiseFloorDbfs + if (isTtsSpeaking) bargeInMarginDb else speechMarginDb)
            .coerceAtLeast(minSpeechDbfs)

        val isVoiceFrame = dbfs >= threshold
        if (isVoiceFrame) {
            consecutiveSpeechFrames++
            silenceAccumulatedMs = 0L
            if (isTtsSpeaking && consecutiveSpeechFrames >= onsetFramesRequired) {
                inSpeech = true
                return VadEvent.BARGE_IN_TRIGGERED
            }
            if (!inSpeech && consecutiveSpeechFrames >= onsetFramesRequired) {
                inSpeech = true
            }
            return if (inSpeech) VadEvent.SPEECH_ACTIVE else VadEvent.SILENCE
        } else {
            consecutiveSpeechFrames = 0
            // Slowly adapt ambient noise floor when quiet and not speaking
            if (!isTtsSpeaking && !inSpeech) {
                noiseFloorDbfs = (0.94f * noiseFloorDbfs + 0.06f * dbfs).coerceIn(-75f, -38f)
            }
            if (inSpeech) {
                silenceAccumulatedMs += frameMs
                if (silenceAccumulatedMs >= silenceEndMs) {
                    inSpeech = false
                    silenceAccumulatedMs = 0L
                    return VadEvent.SPEECH_ENDED
                }
                return VadEvent.SPEECH_ACTIVE
            }
            return VadEvent.SILENCE
        }
    }

    companion object {
        fun computeRmsDbfs(pcm16: ShortArray): Float {
            if (pcm16.isEmpty()) return -90f
            var sumSq = 0.0
            for (s in pcm16) {
                val n = s.toDouble() / 32768.0
                sumSq += n * n
            }
            val rms = sqrt(sumSq / pcm16.size.toDouble())
            return if (rms <= 1e-9) -90f else (20.0 * log10(rms)).toFloat().coerceIn(-90f, 0f)
        }
    }
}
