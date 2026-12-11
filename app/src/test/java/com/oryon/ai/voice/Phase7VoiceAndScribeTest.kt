package com.oryon.ai.voice

import com.oryon.ai.agent.ActionRiskLevel
import com.oryon.ai.agent.RouterTier
import com.oryon.ai.agent.SlashCommandRegistry
import com.oryon.ai.agent.UserLanguage
import com.oryon.ai.crypto.InMemoryTestRootSealer
import com.oryon.ai.crypto.OryonPqcEnvelopeCipher
import com.oryon.ai.crypto.OryonPqcKeyManager
import com.oryon.ai.memory.EncryptedMemoryStore
import com.oryon.ai.memory.MemoryCipher
import com.oryon.ai.memory.MemorySource
import com.oryon.ai.memory.RememberOutcome
import com.oryon.ai.memory.SecondBrainRepository
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class Phase7VoiceAndScribeTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun streamingSentenceBufferHandlesDecimalsHindiDandaMarkdownAndFences() {
        val buf = StreamingSentenceBuffer()

        val chunk1 = buf.append("Pi is **approximately** 3.14 ")
        assertTrue("Must not split decimal 3.14", chunk1.isEmpty())

        val chunk2 = buf.append("for everyday math. Check [docs](https://example.com) now! Should offline voice speak this? ")
        assertEquals(
            listOf(
                "Pi is approximately 3.14 for everyday math.",
                "Check docs now!",
                "Should offline voice speak this?",
            ),
            chunk2,
        )

        val chunk3 = buf.append("```kotlin\nprintln(\"hidden code\")\n```\nFinal spoken summary line")
        assertTrue(chunk3.none { it.contains("println") })

        val flushed = buf.flush()
        assertEquals("Final spoken summary line", flushed)

        val hindiBuf = StreamingSentenceBuffer()
        val hiOut = hindiBuf.append("नमस्ते ओरियन। आज मौसम अच्छा है।")
        assertEquals(listOf("नमस्ते ओरियन।", "आज मौसम अच्छा है।"), hiOut)
    }

    @Test
    fun adaptiveEnergyVadTracksSilenceSpeechEndAndBargeIn() {
        val vad = AdaptiveEnergyVad(sampleRateHz = 16_000, silenceEndMs = 1_100L)
        val quietFrame = ShortArray(320) { idx -> if (idx % 2 == 0) 6 else -6 } // 20 ms
        val loudFrame = ShortArray(320) { idx -> if (idx % 2 == 0) 8500 else -8500 }

        repeat(10) {
            assertEquals(VadEvent.SILENCE, vad.processFrame(quietFrame, isTtsSpeaking = false))
        }

        // First two loud frames build onset; third confirms active speech
        vad.processFrame(loudFrame, isTtsSpeaking = false)
        vad.processFrame(loudFrame, isTtsSpeaking = false)
        assertEquals(VadEvent.SPEECH_ACTIVE, vad.processFrame(loudFrame, isTtsSpeaking = false))

        var ended = false
        for (i in 0 until 60) {
            val ev = vad.processFrame(quietFrame, isTtsSpeaking = false)
            if (ev == VadEvent.SPEECH_ENDED) {
                ended = true
                break
            }
        }
        assertTrue("Expected SPEECH_ENDED after >=1100 ms silence", ended)

        // Barge-in detection while TTS is speaking
        var bargeIn = false
        repeat(4) {
            if (vad.processFrame(loudFrame, isTtsSpeaking = true) == VadEvent.BARGE_IN_TRIGGERED) {
                bargeIn = true
            }
        }
        assertTrue("Expected BARGE_IN_TRIGGERED during TTS playback", bargeIn)
    }

    @Test
    fun audioScribeSessionDeduplicatesEncryptsUnderPqcAndRejectsOtpSecrets() = runBlocking {
        val dir = tempFolder.newFolder("scribe_sb")
        val km = OryonPqcKeyManager(File(dir, "id.bin"), InMemoryTestRootSealer())
        val pqcCipher = OryonPqcEnvelopeCipher(km)
        val noopLegacy = object : MemoryCipher {
            override fun encrypt(plaintext: ByteArray): ByteArray = plaintext
            override fun decrypt(ciphertext: ByteArray): ByteArray = ciphertext
        }
        val sbFile = File(dir, "sb.enc")
        val repo = SecondBrainRepository(EncryptedMemoryStore(sbFile, noopLegacy, pqcCipher = pqcCipher))

        val session = AudioScribeSession(startedAtMs = 1_000L)
        assertTrue(session.appendSegment("Sprint review scheduled for Friday morning"))
        assertFalse(session.appendSegment("sprint review scheduled for friday morning"))
        assertTrue(session.appendSegment("Bring Snapdragon NPU benchmarks"))
        assertTrue(session.wordCount() >= 8)

        val saved = session.saveToSecondBrain(repo, title = "Sprint Scribe", nowMs = 66_000L)
        assertTrue(saved is RememberOutcome.Saved)
        val entry = (saved as RememberOutcome.Saved).entry
        assertEquals(MemorySource.USER_NOTE, entry.source)
        assertTrue("audio_scribe" in entry.tags)
        assertTrue(entry.text.startsWith("[Audio Scribe 01:05]"))
        assertEquals("ORYONPQ1", sbFile.readBytes().copyOfRange(0, 8).toString(Charsets.US_ASCII))

        val sensitiveSession = AudioScribeSession()
        sensitiveSession.appendSegment("Your OTP is 482910 for bank transfer")
        val rejected = sensitiveSession.saveToSecondBrain(repo)
        assertTrue(rejected is RememberOutcome.RejectedPrivacy)
    }

    @Test
    fun slashRegistryParsesLiveAndScribeCommandsWithLocaleMirroring() {
        val now = System.nanoTime()

        val liveToggle = SlashCommandRegistry.parse("/live", UserLanguage.ENGLISH, now)
        assertNotNull(liveToggle)
        assertEquals(RouterTier.SLASH_COMMAND, liveToggle!!.tier)
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, liveToggle.riskLevel)
        assertTrue(liveToggle.canAutoExecute())
        assertEquals("live_voice_toggle", liveToggle.directTool?.toolName)
        assertEquals("toggle", liveToggle.directTool?.args?.get("action"))

        val liveOff = SlashCommandRegistry.parse("/live off", UserLanguage.HINGLISH, now)
        assertNotNull(liveOff)
        assertEquals("off", liveOff!!.directTool?.args?.get("action"))
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, liveOff.riskLevel)
        assertTrue(liveOff.canAutoExecute())

        val scribeStart = SlashCommandRegistry.parse("/scribe", UserLanguage.ENGLISH, now)
        assertNotNull(scribeStart)
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, scribeStart!!.riskLevel)
        assertTrue(scribeStart.canAutoExecute())
        assertEquals("audio_scribe_toggle", scribeStart.directTool?.toolName)
        assertEquals("toggle", scribeStart.directTool?.args?.get("action"))

        val scribeStop = SlashCommandRegistry.parse("/scribe stop", UserLanguage.HINDI_DEVANAGARI, now)
        assertNotNull(scribeStop)
        assertEquals("stop", scribeStop!!.directTool?.args?.get("action"))
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, scribeStop.riskLevel)
        assertTrue(scribeStop.canAutoExecute())

        assertEquals("hi", OryonOfflineTts.localeFor(UserLanguage.HINDI_DEVANAGARI).language)
        assertEquals("IN", OryonOfflineTts.localeFor(UserLanguage.HINGLISH).country)
        assertEquals("US", OryonOfflineTts.localeFor(UserLanguage.ENGLISH).country)
    }
}
