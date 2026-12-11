package com.oryon.ai.memory

import com.oryon.ai.ChatSessionStore
import com.oryon.ai.agent.ActionRiskLevel
import com.oryon.ai.agent.RouterTier
import com.oryon.ai.agent.SlashCommandRegistry
import com.oryon.ai.agent.UserLanguage
import com.oryon.ai.crypto.InMemoryTestRootSealer
import com.oryon.ai.crypto.OryonPqcEnvelopeCipher
import com.oryon.ai.crypto.OryonPqcFileStore
import com.oryon.ai.crypto.OryonPqcKeyManager
import com.oryon.ai.runtime.InfiniteContextManager
import com.oryon.ai.ui.components.ChatMessage
import com.oryon.ai.ui.components.ChatSession
import com.oryon.ai.ui.components.SessionStatus
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.Deflater

class Phase6ContextAndDocsTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun infiniteContextCompressesLongConversationsKeepsRecentAndPersistsRollingSummary() = runBlocking {
        val shortMsgs = List(4) { idx ->
            ChatMessage(isUser = idx % 2 == 0, text = "Short turn $idx")
        }
        val shortPlan = InfiniteContextManager.planWindow(
            messages = shortMsgs,
            maxContextTokens = 512,
        )
        assertFalse(shortPlan.wasCompressed)
        assertEquals(4, shortPlan.recentMessages.size)

        val longMsgs = List(14) { idx ->
            ChatMessage(
                isUser = idx % 2 == 0,
                text = "Turn $idx discussing Snapdragon 8 Elite Hexagon V79 VTCM SRAM quantization budgets " +
                    "and ML-KEM-768 Second Brain retrieval across extended offline workflows in detail.",
            )
        }
        val compressedPlan = InfiniteContextManager.planWindow(
            messages = longMsgs,
            maxContextTokens = 512,
        )
        assertTrue(compressedPlan.wasCompressed)
        assertEquals(InfiniteContextManager.KEEP_RECENT_MESSAGES, compressedPlan.recentMessages.size)
        assertTrue(compressedPlan.rollingSummary.isNotBlank())
        assertTrue(compressedPlan.rollingSummary.length <= InfiniteContextManager.MAX_SUMMARY_CHARS)
        assertEquals(8, compressedPlan.summarizedMessageCount)
        assertTrue(compressedPlan.rollingSummary.contains("Turn 0"))

        val extendedMsgs = longMsgs + listOf(
            ChatMessage(isUser = true, text = "Turn 14 follow up on Adreno 830 Vulkan compute occupancy and Q4_K"),
            ChatMessage(isUser = false, text = "Turn 15 Adreno 830 executes parallel Q4_K rows with NEON dotprod fallback."),
        )
        val reCompressed = InfiniteContextManager.planWindow(
            messages = extendedMsgs,
            existingSummary = compressedPlan.rollingSummary,
            previouslySummarizedCount = compressedPlan.summarizedMessageCount,
            maxContextTokens = 512,
        )
        assertTrue(reCompressed.wasCompressed)
        assertEquals(InfiniteContextManager.KEEP_RECENT_MESSAGES, reCompressed.recentMessages.size)
        assertTrue(reCompressed.rollingSummary.length <= InfiniteContextManager.MAX_SUMMARY_CHARS)
        assertTrue(reCompressed.summarizedMessageCount >= 10)

        // Verify ChatSessionStore round-trips rollingSummary + summarizedMessageCount under PQC
        val filesDir = tempFolder.newFolder("chat_ctx_store")
        val km = OryonPqcKeyManager(File(filesDir, "id.bin"), InMemoryTestRootSealer())
        val pqcStore = OryonPqcFileStore(OryonPqcEnvelopeCipher(km))
        val session = ChatSession(
            id = "sess_long",
            title = "Long Silicon Thread",
            updatedAtMs = 1_700_000_000_000L,
            modelName = "gemma-4.litertlm",
            acceleratorName = "Hexagon NPU",
            messages = extendedMsgs,
            status = SessionStatus.COMPLETED,
            rollingSummary = reCompressed.rollingSummary,
            summarizedMessageCount = reCompressed.summarizedMessageCount,
        )
        ChatSessionStore.saveToDir(filesDir, listOf(session), pqcStore)
        val reloaded = (ChatSessionStore.loadResult(filesDir, pqcStore) as com.oryon.ai.crypto.VaultLoadResult.Success).value
        assertEquals(1, reloaded.size)
        assertEquals(reCompressed.rollingSummary, reloaded.first().rollingSummary)
        assertEquals(reCompressed.summarizedMessageCount, reloaded.first().summarizedMessageCount)
    }

    @Test
    fun documentTextExtractorPreservesHeadingsOverlapsAndExtractsPdfText() {
        val longBodyA = List(16) { idx ->
            "Sentence $idx explains Hexagon HTP V79 vector extensions and VTCM scratchpad locality."
        }.joinToString(" ")
        val md = """
            # Architecture Overview
            $longBodyA

            # Security Enclave
            All local notes and knowledge packs use ML-KEM-768 key encapsulation with SHA3-256 HKDF.
        """.trimIndent()

        val chunks = DocumentTextExtractor.chunkText(md)
        assertTrue(chunks.size >= 3)
        assertTrue(chunks.all { (_, piece) -> piece.length <= DocumentTextExtractor.MAX_CHUNK_CHARS })
        assertTrue(chunks.any { (sec, _) -> sec == "Architecture Overview" })
        assertTrue(chunks.any { (sec, _) -> sec == "Security Enclave" })

        // Minimal PDF with both plain literal string and FlateDecode stream
        val compressedContent = deflate("BT /F1 12 Tf 72 720 Td (Snapdragon 8 Elite NPU Reference) Tj ET".toByteArray(Charsets.ISO_8859_1))
        val pdfHeader = "%PDF-1.4\n1 0 obj << /Length 44 >> stream\nBT (Uncompressed Heading) Tj ET\nendstream\n" +
            "2 0 obj << /Filter /FlateDecode /Length ${compressedContent.size} >> stream\n"
        val pdfFooter = "\nendstream\n%%EOF"
        val baos = ByteArrayOutputStream().apply {
            write(pdfHeader.toByteArray(Charsets.ISO_8859_1))
            write(compressedContent)
            write(pdfFooter.toByteArray(Charsets.ISO_8859_1))
        }
        val extracted = DocumentTextExtractor.extractText("manual.pdf", baos.toByteArray())
        assertTrue(extracted.contains("Uncompressed Heading"))
        assertTrue(extracted.contains("Snapdragon 8 Elite NPU Reference"))
    }

    @Test
    fun documentPackRepositoryEncryptsWithPqcFiltersOtpSearchesAndRemovesCleanly() = runBlocking {
        val dir = tempFolder.newFolder("doc_packs")
        val km = OryonPqcKeyManager(File(dir, "id.bin"), InMemoryTestRootSealer())
        val pqcStore = OryonPqcFileStore(OryonPqcEnvelopeCipher(km))
        val repo = DocumentPackRepository(filesDir = dir, pqcFileStore = pqcStore)

        val md = """
            # Hexagon NPU
            Qualcomm Hexagon HTP V79 accelerates quantized Gemma inference with persistent compile cache.

            # Secret Verification
            Your OTP is 482910 for one-time portal login verification.

            # Memory Budget
            Safe Android 15 RAM allocation on 12 GB LPDDR5X Ultra targets 7 to 8 GB using Q8 KV cache.
        """.trimIndent()

        val outcome = repo.importDocument(
            title = "SM8750 Field Manual",
            fileName = "sm8750_manual.md",
            bytes = md.toByteArray(Charsets.UTF_8),
        )
        assertTrue(outcome is DocumentImportOutcome.Imported)
        val imported = outcome as DocumentImportOutcome.Imported
        assertTrue(imported.skippedSensitiveChunks >= 1)
        assertEquals(2, imported.pack.chunkCount)

        val pqcFile = File(dir, DocumentPackRepository.FILE_NAME)
        assertTrue(pqcFile.exists())
        val magic = pqcFile.readBytes().copyOfRange(0, 8).toString(Charsets.US_ASCII)
        assertEquals("ORYONPQ1", magic)

        val hits = repo.search("Hexagon HTP V79 compile cache", topK = 3)
        assertTrue(hits.isNotEmpty())
        assertEquals("Hexagon NPU", hits.first().chunk.sectionLabel)
        assertFalse(hits.any { it.chunk.text.contains("482910") })

        val rag = repo.buildSafeDocsRagContext("LPDDR5X memory budget")
        assertNotNull(rag)
        assertTrue(rag!!.contains("[UNTRUSTED_DATA source=\"document_pack\""))
        assertTrue(rag.contains("[SM8750 Field Manual · Memory Budget]"))

        // Fresh repository instance hydrates cleanly from PQC ciphertext
        val reloaded = DocumentPackRepository(filesDir = dir, pqcFileStore = pqcStore)
        assertEquals(1, reloaded.count())
        assertEquals(1, reloaded.removePack("SM8750"))
        assertEquals(0, reloaded.count())
    }

    @Test
    fun slashRegistryParsesScopedRecallAndDocsCommands() {
        val now = System.nanoTime()

        val docsRecall = SlashCommandRegistry.parse("/recall @docs hexagon npu", UserLanguage.ENGLISH, now)
        assertNotNull(docsRecall)
        assertEquals(RouterTier.SLASH_COMMAND, docsRecall!!.tier)
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, docsRecall.riskLevel)
        assertEquals("memory_recall", docsRecall.directTool?.toolName)
        assertEquals("docs", docsRecall.directTool?.args?.get("scope"))
        assertEquals("hexagon npu", docsRecall.directTool?.args?.get("query"))

        val photoRecall = SlashCommandRegistry.parse("/recall @photos flight receipt", UserLanguage.ENGLISH, now)
        assertNotNull(photoRecall)
        assertEquals("memory_recall", photoRecall!!.directTool?.toolName)
        assertEquals("photos", photoRecall.directTool?.args?.get("scope"))
        assertEquals("flight receipt", photoRecall.directTool?.args?.get("query"))

        val generalRecall = SlashCommandRegistry.parse("/recall dentist", UserLanguage.ENGLISH, now)
        assertNotNull(generalRecall)
        assertEquals("memory_recall", generalRecall!!.directTool?.toolName)
        assertEquals("all", generalRecall.directTool?.args?.get("scope"))
        assertEquals("dentist", generalRecall.directTool?.args?.get("query"))

        val docsList = SlashCommandRegistry.parse("/docs", UserLanguage.ENGLISH, now)
        assertNotNull(docsList)
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, docsList!!.riskLevel)
        assertTrue(docsList.canAutoExecute())
        assertEquals("doc_packs_list", docsList.directTool?.toolName)

        val docsRemove = SlashCommandRegistry.parse("/docs remove Manual", UserLanguage.ENGLISH, now)
        assertNotNull(docsRemove)
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, docsRemove!!.riskLevel)
        assertTrue(docsRemove.canAutoExecute())
        assertEquals("doc_packs_remove", docsRemove.directTool?.toolName)
        assertEquals("Manual", docsRemove.directTool?.args?.get("query"))

        assertNull(SlashCommandRegistry.parse("/recall @docs   ", UserLanguage.ENGLISH, now))
        assertNull(SlashCommandRegistry.parse("/docs remove   ", UserLanguage.ENGLISH, now))
    }

    @Test
    fun scopedPhotoSearchReturnsOnlyImageNotesWhenFiltered() = runBlocking {
        val dir = tempFolder.newFolder("photo_scope")
        val km = OryonPqcKeyManager(File(dir, "id.bin"), InMemoryTestRootSealer())
        val pqcCipher = OryonPqcEnvelopeCipher(km)
        val noopLegacy = object : MemoryCipher {
            override fun encrypt(plaintext: ByteArray): ByteArray = plaintext
            override fun decrypt(ciphertext: ByteArray): ByteArray = ciphertext
        }
        val store = EncryptedMemoryStore(File(dir, "sb.enc"), noopLegacy, pqcCipher = pqcCipher)
        val repo = SecondBrainRepository(store)

        repo.remember("Keep boarding pass ready before security", source = MemorySource.USER_NOTE, sourceLabel = "Note")
        repo.remember(
            "Photo of airline boarding pass gate B14 seat 12A",
            source = MemorySource.IMAGE_NOTE,
            sourceLabel = "boarding_pass.jpg",
        )

        val photoHits = repo.recall("boarding pass", sourceFilter = MemorySource.IMAGE_NOTE)
        assertEquals(1, photoHits.size)
        assertEquals(MemorySource.IMAGE_NOTE, photoHits.first().entry.source)
        assertTrue(photoHits.first().entry.text.contains("gate B14"))
    }

    private fun deflate(raw: ByteArray): ByteArray {
        val deflater = Deflater()
        deflater.setInput(raw)
        deflater.finish()
        val out = ByteArrayOutputStream()
        val buf = ByteArray(1024)
        while (!deflater.finished()) {
            val n = deflater.deflate(buf)
            if (n > 0) out.write(buf, 0, n)
        }
        deflater.end()
        return out.toByteArray()
    }
}
