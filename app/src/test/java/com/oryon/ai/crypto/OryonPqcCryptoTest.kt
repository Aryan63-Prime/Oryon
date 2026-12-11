package com.oryon.ai.crypto

import com.oryon.ai.ChatSessionStore
import com.oryon.ai.agent.ActionRiskLevel
import com.oryon.ai.agent.CompiledWorkflow
import com.oryon.ai.agent.CompiledWorkflowStep
import com.oryon.ai.agent.WorkflowStore
import com.oryon.ai.memory.EncryptedMemoryStore
import com.oryon.ai.memory.MemoryCipher
import com.oryon.ai.memory.MemorySource
import com.oryon.ai.memory.RememberOutcome
import com.oryon.ai.memory.SecondBrainRepository
import com.oryon.ai.server.EdgeServerAuth
import com.oryon.ai.ui.components.ChatMessage
import com.oryon.ai.ui.components.ChatSession
import com.oryon.ai.ui.components.SessionStatus
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import javax.crypto.AEADBadTagException

class OryonPqcCryptoTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class ToggleableFailureRootSealer(
        private val delegate: RootKeySealer = InMemoryTestRootSealer(),
    ) : RootKeySealer {
        @Volatile
        var locked = false

        override fun seal(plaintext: ByteArray, aad: ByteArray): ByteArray {
            if (locked) throw IllegalStateException("Simulated Android Keystore locked")
            return delegate.seal(plaintext, aad)
        }

        override fun unseal(blob: ByteArray, aad: ByteArray): ByteArray {
            if (locked) throw IllegalStateException("Simulated Android Keystore locked")
            return delegate.unseal(blob, aad)
        }
    }

    private class NoopLegacyCipher : MemoryCipher {
        override fun encrypt(plaintext: ByteArray): ByteArray = plaintext
        override fun decrypt(ciphertext: ByteArray): ByteArray = ciphertext
    }

    @Test
    fun mlKem768RoundTripProducesUniqueNonDeterministicEnvelopesAcrossLanguages() {
        val idFile = File(tempFolder.root, "pqc_id.bin")
        val km = OryonPqcKeyManager(idFile, InMemoryTestRootSealer())
        val cipher = OryonPqcEnvelopeCipher(km)

        val ek = cipher.publicKeyBytes()
        assertEquals(1184, ek.size)

        val payload = "नमस्ते ओरियन 🚀 | Kal 7 baje alarm lagao | Offline UTF-8 check".toByteArray(Charsets.UTF_8)
        val env1 = cipher.encrypt(payload, "oryon:second_brain:v1")
        val env2 = cipher.encrypt(payload, "oryon:second_brain:v1")

        assertTrue(OryonPqcEnvelopeCipher.isPqcEnvelope(env1))
        assertEquals("ORYONPQ1", String(env1.copyOfRange(0, 8), Charsets.US_ASCII))
        assertFalse("Fresh KEM encapsulations & IVs must differ", env1.contentEquals(env2))

        val dec1 = cipher.decrypt(env1, "oryon:second_brain:v1")
        val dec2 = cipher.decrypt(env2, "oryon:second_brain:v1")
        assertArrayEquals(payload, dec1)
        assertArrayEquals(payload, dec2)
    }

    @Test
    fun detectsBitFlipsInKemCiphertextSaltIvAndPayload() {
        val km = OryonPqcKeyManager(File(tempFolder.root, "pqc_tamper.bin"), InMemoryTestRootSealer())
        val cipher = OryonPqcEnvelopeCipher(km)
        val domain = "oryon:second_brain:v1"
        val env = cipher.encrypt("Sensitive note".toByteArray(Charsets.UTF_8), domain)

        // Header layout: 8 (MAGIC) + 1 (ver) + 2 (kemLen=1088) + 1088 (kemCt) + 32 (salt) + 12 (iv) + ct+tag
        val testOffsets = listOf(
            20,                     // Inside ML-KEM-768 ciphertext
            8 + 1 + 2 + 1088 + 5,   // Inside 32-byte HKDF salt
            8 + 1 + 2 + 1088 + 32 + 2, // Inside 12-byte GCM IV
            env.size - 5,           // Inside AES-256-GCM tag/ciphertext
        )
        for (offset in testOffsets) {
            val tampered = env.copyOf()
            tampered[offset] = (tampered[offset].toInt() xor 0x01).toByte()
            val res = runCatching { cipher.decrypt(tampered, domain) }
            assertTrue("Expected tamper at offset $offset to fail decryption", res.isFailure)
        }
    }

    @Test(expected = AEADBadTagException::class)
    fun domainSeparationRejectsCrossStoreEnvelopeReplay() {
        val km = OryonPqcKeyManager(File(tempFolder.root, "pqc_domain.bin"), InMemoryTestRootSealer())
        val cipher = OryonPqcEnvelopeCipher(km)
        val env = cipher.encrypt("workflow secret".toByteArray(Charsets.UTF_8), "oryon:second_brain:v1")
        cipher.decrypt(env, "oryon:workflows:v1")
    }

    @Test
    fun failClosedZeroDataLossWhenKeystoreLockedAcrossIdentityAndVault() = runBlocking {
        val idFile = File(tempFolder.root, "pqc_locked_id.bin")
        val sbFile = File(tempFolder.root, "second_brain_locked.enc")
        val sealer = ToggleableFailureRootSealer()
        val km = OryonPqcKeyManager(idFile, sealer)
        val pqcCipher = OryonPqcEnvelopeCipher(km)

        val store = EncryptedMemoryStore(sbFile, NoopLegacyCipher(), pqcCipher = pqcCipher)
        val repo = SecondBrainRepository(store)
        val saved = repo.remember("Flight gate B14 leaves at 09:30", MemorySource.USER_NOTE)
        assertTrue(saved is RememberOutcome.Saved)
        assertTrue(OryonPqcEnvelopeCipher.isPqcEnvelope(sbFile.readBytes()))

        val originalIdentityBytes = idFile.readBytes()
        val originalVaultBytes = sbFile.readBytes()

        // Simulate reboot + locked Android Keystore on startup
        sealer.locked = true
        val lockedKm = OryonPqcKeyManager(idFile, sealer)
        val keyLoadAttempt = runCatching { lockedKm.publicKeyBytes() }
        assertTrue(keyLoadAttempt.isFailure)
        assertArrayEquals("Identity file must NEVER be overwritten on failure", originalIdentityBytes, idFile.readBytes())

        val lockedStore = EncryptedMemoryStore(sbFile, NoopLegacyCipher(), pqcCipher = OryonPqcEnvelopeCipher(lockedKm))
        val loadRes = lockedStore.loadEntriesResult()
        assertTrue(loadRes is VaultLoadResult.CorruptOrLocked)

        val lockedRepo = SecondBrainRepository(lockedStore)
        val writeWhileLocked = lockedRepo.remember("Do not clobber", MemorySource.USER_NOTE)
        assertTrue(writeWhileLocked is RememberOutcome.Rejected)
        assertTrue(lockedRepo.isVaultLocked)
        assertArrayEquals("Existing Second Brain file must stay byte-identical", originalVaultBytes, sbFile.readBytes())

        // Unlocking Keystore recovers original data losslessly
        sealer.locked = false
        val unlockedStore = EncryptedMemoryStore(sbFile, NoopLegacyCipher(), pqcCipher = OryonPqcEnvelopeCipher(lockedKm))
        val unlockedRepo = SecondBrainRepository(unlockedStore)
        assertEquals(1, unlockedRepo.count())
        assertFalse(unlockedRepo.isVaultLocked)
    }

    @Test
    fun legacyPlaintextAutoMigratesToPqcAcrossWorkflowsSessionsAndEdgeToken() = runBlocking {
        val dir = tempFolder.newFolder("pqc_stores")
        val km = OryonPqcKeyManager(File(dir, "id.bin"), InMemoryTestRootSealer())
        val pqcCipher = OryonPqcEnvelopeCipher(km)
        val fileStore = OryonPqcFileStore(pqcCipher)

        // 1. WorkflowStore legacy plaintext JSON -> compiled_workflows.pq.enc
        val legacyWf = File(dir, "compiled_workflows.json")
        val wf = CompiledWorkflow(
            id = "wf-1",
            slashCommand = "/night",
            title = "Night Mode",
            originalGoalPrompt = "Turn on DND",
            triggerPhrases = listOf("night mode"),
            steps = listOf(
                CompiledWorkflowStep(
                    toolName = "set_do_not_disturb",
                    args = mapOf("enabled" to "true"),
                    riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                ),
            ),
            requiresConfirmation = false,
            createdAtMs = 1_700_000_000_000L,
        )
        legacyWf.writeText(WorkflowStore.serializeWorkflowsToJson(listOf(wf)), Charsets.UTF_8)

        val wfRes = WorkflowStore.loadResult(dir, fileStore)
        assertTrue(wfRes is VaultLoadResult.Success)
        val wfSuccess = wfRes as VaultLoadResult.Success
        assertTrue(wfSuccess.migratedFromLegacy)
        assertEquals(1, wfSuccess.value.size)
        assertEquals("/night", wfSuccess.value[0].slashCommand)
        val pqcWfFile = File(dir, "compiled_workflows.pq.enc")
        assertTrue(pqcWfFile.exists())
        assertTrue(OryonPqcEnvelopeCipher.isPqcEnvelope(pqcWfFile.readBytes()))
        assertFalse("Legacy plaintext workflows file must be removed after PQC write", legacyWf.exists())

        // 2. ChatSessionStore legacy plaintext JSON -> chat_sessions.pq.enc
        val legacySess = File(dir, "chat_sessions.json")
        val session = ChatSession(
            id = "s-1",
            title = "PQC check",
            updatedAtMs = 1_700_000_000_000L,
            modelName = "gemma-4-E2B",
            acceleratorName = "Hexagon HTP V79",
            messages = listOf(ChatMessage(isUser = true, text = "Hello PQC")),
            status = SessionStatus.COMPLETED,
        )
        legacySess.writeText(ChatSessionStore.serializeSessionsToJson(listOf(session)), Charsets.UTF_8)

        val sessRes = ChatSessionStore.loadResult(dir, fileStore)
        assertTrue(sessRes is VaultLoadResult.Success)
        assertTrue((sessRes as VaultLoadResult.Success).migratedFromLegacy)
        val pqcSessFile = File(dir, "chat_sessions.pq.enc")
        assertTrue(OryonPqcEnvelopeCipher.isPqcEnvelope(pqcSessFile.readBytes()))
        assertFalse(legacySess.exists())

        // 3. Persisted PQC Edge Bearer Token lifecycle
        val tok1 = EdgeServerAuth.loadOrCreatePersistedToken(dir, fileStore)
        assertEquals(64, tok1.length)
        assertEquals(tok1, EdgeServerAuth.loadOrCreatePersistedToken(dir, fileStore))
        val tok2 = EdgeServerAuth.rotatePersistedToken(dir, fileStore)
        assertNotEquals(tok1, tok2)
        assertEquals(tok2, EdgeServerAuth.loadOrCreatePersistedToken(dir, fileStore))
    }
}
