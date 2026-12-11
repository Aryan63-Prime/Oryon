package com.oryon.ai.runtime

import android.content.Context
import com.oryon.ai.BuildConfig
import com.oryon.ai.ChatSessionStore
import com.oryon.ai.LocalAudioRecorder
import com.oryon.ai.NpuLiteRtEngine
import com.oryon.ai.agent.AutonomousTaskRunner
import com.oryon.ai.agent.CalibratedEmbeddingDecisionScorer
import com.oryon.ai.agent.CompiledWorkflow
import com.oryon.ai.agent.NeuralOsRouter
import com.oryon.ai.agent.OryonDecisionEngine
import com.oryon.ai.agent.OryonSkillDefinition
import com.oryon.ai.agent.OryonSkillRepository
import com.oryon.ai.agent.SlashCommandRegistry
import com.oryon.ai.agent.WorkflowStore
import com.oryon.ai.crypto.OryonPqcEnvelopeCipher
import com.oryon.ai.crypto.OryonPqcFileStore
import com.oryon.ai.crypto.OryonPqcKeyManager
import com.oryon.ai.crypto.OryonPqcVault
import com.oryon.ai.memory.DocumentPackRepository
import com.oryon.ai.memory.SecondBrainRepository
import com.oryon.ai.memory.SecondBrainRuntime
import com.oryon.ai.memory.SwappableEmbeddingProvider
import com.oryon.ai.server.EdgeServerAuth
import com.oryon.ai.server.LocalEdgeServer
import com.oryon.ai.ui.components.ChatSession
import com.oryon.ai.vision.CameraFrameBudgetGuard
import com.oryon.ai.voice.OryonOfflineStt
import com.oryon.ai.voice.OryonOfflineTts
import kotlinx.coroutines.CoroutineScope
import org.json.JSONObject
import java.io.File

data class RuntimeWarmupState(
    val sessions: List<ChatSession>,
    val workflows: List<CompiledWorkflow>,
    val customSkills: List<OryonSkillDefinition> = emptyList(),
    val memoryCount: Int,
    val docPackCount: Int,
    val skillCount: Int = 0,
    val bearerToken: String,
    val activeEmbedderLabel: String,
    val hasExternalEmbedder: Boolean,
    val requirePqcOnLan: Boolean,
)

/**
 * Single lifecycle-scoped runtime owner consolidating Oryon's post-quantum cryptography,
 * encrypted stores, thermal governor, local HTTP/MCP edge server, and on-device engines.
 */
class OryonRuntimeController(
    context: Context,
    private val scope: CoroutineScope,
    val pqcKeyManager: OryonPqcKeyManager = OryonPqcVault.getKeyManager(context),
    val pqcCipher: OryonPqcEnvelopeCipher = OryonPqcVault.getCipher(context),
    val pqcFileStore: OryonPqcFileStore = OryonPqcVault.getFileStore(context),
    val thermalConductor: ThermalSiliconConductor = ThermalSiliconConductor(context.applicationContext),
    val secondBrainEmbedder: SwappableEmbeddingProvider = SecondBrainRuntime.getEmbedder(context.applicationContext),
    val secondBrain: SecondBrainRepository = SecondBrainRuntime.getRepository(context.applicationContext),
    val documentPacks: DocumentPackRepository = DocumentPackRepository(
        filesDir = context.applicationContext.filesDir,
        pqcFileStore = pqcFileStore,
        embedder = secondBrainEmbedder,
    ),
    val workflowStore: WorkflowStore = WorkflowStore,
    val chatSessionStore: ChatSessionStore = ChatSessionStore,
    val npuEngine: NpuLiteRtEngine = NpuLiteRtEngine(context.applicationContext),
    val audioRecorder: LocalAudioRecorder = LocalAudioRecorder(context.applicationContext),
    val offlineTts: OryonOfflineTts = OryonOfflineTts(context.applicationContext),
    val offlineStt: OryonOfflineStt = OryonOfflineStt(context.applicationContext),
) {
    private val appContext = context.applicationContext

    val decisionEngine: OryonDecisionEngine = OryonDecisionEngine(secondBrainEmbedder)
    val thinkingEscalator: AdaptiveThinkingEscalator = AdaptiveThinkingEscalator(decisionEngine)
    val cameraFrameBudgetGuard: CameraFrameBudgetGuard = CameraFrameBudgetGuard()
    val autonomousTaskRunner: AutonomousTaskRunner = AutonomousTaskRunner()
    val benchmarkHarness: SiliconBenchmarkHarness = SiliconBenchmarkHarness(
        deviceProfile = BuildConfig.ORYON_SILICON_PROFILE,
    )
    val skillRepository: OryonSkillRepository = OryonSkillRepository(
        storeFile = File(appContext.filesDir, "skills.pq.enc"),
        pqcCipher = pqcCipher,
    )

    val neuralOsRouter: NeuralOsRouter = NeuralOsRouter(
        neuralScorer = CalibratedEmbeddingDecisionScorer(secondBrainEmbedder),
    )

    @Volatile
    var activeModelDelegate: () -> Pair<String, String> = { "oryon-local" to "Local runtime" }

    @Volatile
    var completeChatDelegate: suspend (prompt: String, maxTokens: Int) -> String = { _, _ ->
        throw IllegalStateException("No local model loaded in Oryon")
    }

    @Volatile
    var requirePqcOnLanEnabled: Boolean = loadRequirePqcOnLanPref(appContext)
        private set

    val localEdgeServer: LocalEdgeServer = LocalEdgeServer(
        scope = scope,
        activeModelProvider = { activeModelDelegate() },
        completeChat = { prompt, maxTokens -> completeChatDelegate(prompt, maxTokens) },
        readDeviceStatus = { JSONObject(npuEngine.phoneTools.get_device_status()).toString() },
        recallSecondBrain = { query, topK ->
            secondBrain.buildSafeRagContext(
                query = query,
                topK = topK,
                minScore = 0.25f,
            ) ?: "[]"
        },
        isThermalCritical = { !thermalConductor.currentBudget().allowHeavyLlmTurn },
        pqcCipher = pqcCipher,
        requirePqcOnLan = { requirePqcOnLanEnabled },
    )

    suspend fun warmupStores(): RuntimeWarmupState {
        val persistedToken = EdgeServerAuth.loadOrCreatePersistedToken(
            filesDir = appContext.filesDir,
            pqcFileStore = pqcFileStore,
        )
        localEdgeServer.updateBearerToken(persistedToken)

        val loadedSessions = chatSessionStore.load(appContext, pqcFileStore)
        val loadedWorkflows = workflowStore.loadAll(appContext, pqcFileStore)
        SlashCommandRegistry.setCompiledWorkflows(loadedWorkflows)
        val loadedSkills = skillRepository.listSkills()
        SlashCommandRegistry.setCustomSkills(loadedSkills)
        val memCount = secondBrain.count()
        val packCount = documentPacks.count()
        SecondBrainRuntime.restoreSavedEmbedderIfNeeded(appContext)

        return RuntimeWarmupState(
            sessions = loadedSessions,
            workflows = loadedWorkflows,
            customSkills = loadedSkills,
            memoryCount = memCount,
            docPackCount = packCount,
            skillCount = loadedSkills.size,
            bearerToken = localEdgeServer.bearerToken,
            activeEmbedderLabel = secondBrainEmbedder.activeLabel,
            hasExternalEmbedder = secondBrainEmbedder.isExternalActive,
            requirePqcOnLan = requirePqcOnLanEnabled,
        )
    }

    suspend fun rotateEdgeBearerToken(): String {
        val fresh = EdgeServerAuth.rotatePersistedToken(appContext.filesDir, pqcFileStore)
        localEdgeServer.updateBearerToken(fresh)
        return fresh
    }

    fun setRequirePqcOnLan(enabled: Boolean) {
        requirePqcOnLanEnabled = enabled
        appContext.getSharedPreferences(PREFS_EDGE, Context.MODE_PRIVATE)
            .edit()
            .putBoolean(KEY_REQUIRE_PQC_LAN, enabled)
            .apply()
    }

    companion object {
        private const val PREFS_EDGE = "oryon_edge_server_prefs"
        private const val KEY_REQUIRE_PQC_LAN = "require_pqc_on_lan"

        fun loadRequirePqcOnLanPref(context: Context): Boolean =
            context.applicationContext
                .getSharedPreferences(PREFS_EDGE, Context.MODE_PRIVATE)
                .getBoolean(KEY_REQUIRE_PQC_LAN, false)
    }
}
