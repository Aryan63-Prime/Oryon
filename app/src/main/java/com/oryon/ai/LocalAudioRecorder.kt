package com.oryon.ai

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.core.content.ContextCompat
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

data class RecordedAudioClip(
    val file: File,
    val durationMs: Long,
    val sizeBytes: Long,
)

/**
 * Captures 16 kHz mono 16-bit PCM WAV audio completely offline via [AudioRecord]
 * for LiteRT-LM audio-capable models (`Content.AudioFile`).
 */
class LocalAudioRecorder(private val context: Context) {

    companion object {
        private const val SAMPLE_RATE_HZ = 16_000
        private const val CHANNEL_CONFIG = AudioFormat.CHANNEL_IN_MONO
        private const val AUDIO_FORMAT = AudioFormat.ENCODING_PCM_16BIT
        private const val WAV_HEADER_BYTES = 44
        const val MAX_RECORD_MS = 60_000L
    }

    private val recording = AtomicBoolean(false)
    private var audioRecord: AudioRecord? = null
    private var workerThread: Thread? = null
    private var activeOutputFile: File? = null
    private var startTimeMs: Long = 0L

    val isRecording: Boolean
        get() = recording.get()

    fun hasRecordPermission(): Boolean =
        ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

    @SuppressLint("MissingPermission")
    fun start(
        onElapsedMs: (Long) -> Unit,
        onAutoStopped: (Result<RecordedAudioClip>) -> Unit,
    ): Result<Unit> {
        if (!hasRecordPermission()) {
            return Result.failure(SecurityException("Microphone permission required for voice input"))
        }
        if (!recording.compareAndSet(false, true)) {
            return Result.failure(IllegalStateException("Recording already active"))
        }

        val minBuf = AudioRecord.getMinBufferSize(SAMPLE_RATE_HZ, CHANNEL_CONFIG, AUDIO_FORMAT)
        if (minBuf <= 0) {
            recording.set(false)
            return Result.failure(IllegalStateException("Audio input buffer unavailable on device"))
        }
        val bufferSize = maxOf(minBuf * 2, SAMPLE_RATE_HZ)

        val mediaDir = File(context.cacheDir, "chat_media").apply { mkdirs() }
        val outFile = File(mediaDir, "voice_${UUID.randomUUID().toString().take(8)}.wav")

        val recorder = try {
            AudioRecord(
                MediaRecorder.AudioSource.MIC,
                SAMPLE_RATE_HZ,
                CHANNEL_CONFIG,
                AUDIO_FORMAT,
                bufferSize,
            )
        } catch (t: Throwable) {
            recording.set(false)
            outFile.delete()
            return Result.failure(t)
        }

        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            recording.set(false)
            outFile.delete()
            return Result.failure(IllegalStateException("Microphone initialization failed"))
        }

        audioRecord = recorder
        activeOutputFile = outFile
        startTimeMs = System.currentTimeMillis()

        try {
            recorder.startRecording()
        } catch (t: Throwable) {
            recorder.release()
            audioRecord = null
            activeOutputFile = null
            recording.set(false)
            outFile.delete()
            return Result.failure(t)
        }

        workerThread = thread(start = true, isDaemon = true, name = "oryon-audio-rec") {
            var pcmBytesWritten = 0L
            var error: Throwable? = null
            var hitMaxDuration = false
            val buffer = ByteArray(bufferSize)

            try {
                FileOutputStream(outFile).use { fos ->
                    fos.write(ByteArray(WAV_HEADER_BYTES))
                    var lastTickMs = 0L
                    while (recording.get()) {
                        val read = recorder.read(buffer, 0, buffer.size)
                        if (read > 0) {
                            fos.write(buffer, 0, read)
                            pcmBytesWritten += read
                        } else if (read < 0) {
                            break
                        }
                        val elapsed = (System.currentTimeMillis() - startTimeMs).coerceAtLeast(0L)
                        if (elapsed - lastTickMs >= 200L) {
                            lastTickMs = elapsed
                            onElapsedMs(elapsed)
                        }
                        if (elapsed >= MAX_RECORD_MS) {
                            hitMaxDuration = true
                            recording.set(false)
                            break
                        }
                    }
                    fos.flush()
                }

                if (pcmBytesWritten > 0L) {
                    writeWavHeader(outFile, pcmBytesWritten)
                }
            } catch (t: Throwable) {
                error = t
            } finally {
                runCatching { recorder.stop() }
                runCatching { recorder.release() }
                if (audioRecord === recorder) {
                    audioRecord = null
                }
            }

            if (hitMaxDuration) {
                val err = error
                val clipRes = if (err != null) {
                    outFile.delete()
                    Result.failure(err)
                } else if (pcmBytesWritten <= 0L) {
                    outFile.delete()
                    Result.failure(IllegalStateException("No audio samples captured"))
                } else {
                    Result.success(
                        RecordedAudioClip(
                            file = outFile,
                            durationMs = (System.currentTimeMillis() - startTimeMs).coerceAtLeast(1L),
                            sizeBytes = outFile.length(),
                        )
                    )
                }
                activeOutputFile = null
                onAutoStopped(clipRes)
            }
        }

        return Result.success(Unit)
    }

    fun stop(): Result<RecordedAudioClip> {
        val wasRecording = recording.getAndSet(false)
        val threadRef = workerThread
        val outFile = activeOutputFile
        workerThread = null
        activeOutputFile = null

        if (!wasRecording && threadRef == null) {
            outFile?.delete()
            return Result.failure(IllegalStateException("No active recording"))
        }

        runCatching { audioRecord?.stop() }
        runCatching { threadRef?.join(1_500L) }

        if (outFile == null || !outFile.exists() || outFile.length() <= WAV_HEADER_BYTES) {
            outFile?.delete()
            return Result.failure(IllegalStateException("Captured audio clip is empty"))
        }

        val durationMs = (System.currentTimeMillis() - startTimeMs).coerceAtLeast(100L)
        return Result.success(
            RecordedAudioClip(
                file = outFile,
                durationMs = durationMs,
                sizeBytes = outFile.length(),
            )
        )
    }

    fun cancel() {
        recording.set(false)
        val threadRef = workerThread
        val outFile = activeOutputFile
        workerThread = null
        activeOutputFile = null
        runCatching { audioRecord?.stop() }
        runCatching { threadRef?.join(1_000L) }
        runCatching { audioRecord?.release() }
        audioRecord = null
        outFile?.delete()
    }

    private fun writeWavHeader(file: File, pcmDataBytes: Long) {
        val totalDataLen = pcmDataBytes + 36L
        val byteRate = SAMPLE_RATE_HZ * 2L // 16-bit mono
        RandomAccessFile(file, "rw").use { raf ->
            raf.seek(0L)
            val header = byteArrayOf(
                'R'.code.toByte(), 'I'.code.toByte(), 'F'.code.toByte(), 'F'.code.toByte(),
                (totalDataLen and 0xff).toByte(),
                ((totalDataLen shr 8) and 0xff).toByte(),
                ((totalDataLen shr 16) and 0xff).toByte(),
                ((totalDataLen shr 24) and 0xff).toByte(),
                'W'.code.toByte(), 'A'.code.toByte(), 'V'.code.toByte(), 'E'.code.toByte(),
                'f'.code.toByte(), 'm'.code.toByte(), 't'.code.toByte(), ' '.code.toByte(),
                16, 0, 0, 0, // Subchunk1Size = 16 (PCM)
                1, 0,       // AudioFormat = 1 (PCM)
                1, 0,       // NumChannels = 1 (Mono)
                (SAMPLE_RATE_HZ and 0xff).toByte(),
                ((SAMPLE_RATE_HZ shr 8) and 0xff).toByte(),
                ((SAMPLE_RATE_HZ shr 16) and 0xff).toByte(),
                ((SAMPLE_RATE_HZ shr 24) and 0xff).toByte(),
                (byteRate and 0xff).toByte(),
                ((byteRate shr 8) and 0xff).toByte(),
                ((byteRate shr 16) and 0xff).toByte(),
                ((byteRate shr 24) and 0xff).toByte(),
                2, 0,       // BlockAlign = 2
                16, 0,      // BitsPerSample = 16
                'd'.code.toByte(), 'a'.code.toByte(), 't'.code.toByte(), 'a'.code.toByte(),
                (pcmDataBytes and 0xff).toByte(),
                ((pcmDataBytes shr 8) and 0xff).toByte(),
                ((pcmDataBytes shr 16) and 0xff).toByte(),
                ((pcmDataBytes shr 24) and 0xff).toByte(),
            )
            raf.write(header)
        }
    }
}
