package com.oryon.ai

import android.Manifest
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.provider.Settings
import android.widget.Toast
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.blur
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.oryon.ai.agent.AgentExecutionListener
import com.oryon.ai.agent.AgentStepState
import com.oryon.ai.agent.AgentStepUpdate
import com.oryon.ai.agent.OryonAccessibilityService
import com.oryon.ai.agent.OryonPhoneTools
import com.oryon.ai.agent.PendingPhoneAction
import com.oryon.ai.agent.PromptReActAgent
import com.oryon.ai.agent.ReActStreamFilter
import com.oryon.ai.agent.VerifiedChangeRecord
import com.oryon.ai.ui.components.AttachmentKind
import com.oryon.ai.ui.components.ChatConversationStream
import com.oryon.ai.ui.components.ChatMessage
import com.oryon.ai.ui.components.ChatSession
import com.oryon.ai.ui.components.OryonAtmosphereBackground
import com.oryon.ai.ui.components.OryonAttachment
import com.oryon.ai.ui.components.OryonGlassComposer
import com.oryon.ai.ui.components.OryonMode
import com.oryon.ai.ui.components.OryonTopBar
import com.oryon.ai.ui.components.ProcessTextQuickStrip
import com.oryon.ai.ui.components.QuietEntryHero
import com.oryon.ai.ui.components.RuntimeStep
import com.oryon.ai.ui.components.SessionStatus
import com.oryon.ai.ui.components.StepStatus
import com.oryon.ai.ui.components.TurnBenchmarkMetrics
import com.oryon.ai.ui.screens.ActivityHistoryScreen
import com.oryon.ai.ui.screens.ComfortAndAccessScreen
import com.oryon.ai.ui.sheets.AccessibilityOnboardingSheetContent
import com.oryon.ai.ui.sheets.ActiveModalSheet
import com.oryon.ai.ui.sheets.AddToChatSheetContent
import com.oryon.ai.ui.sheets.ConfirmPhoneActionSheetContent
import com.oryon.ai.ui.sheets.ModelStatusOverlayView
import com.oryon.ai.ui.sheets.OryonFloatingModalHost
import com.oryon.ai.ui.sheets.SiliconControlsSheetContent
import com.oryon.ai.ui.sheets.VerificationSheetContent
import com.oryon.ai.ui.theme.OryonColors
import com.oryon.ai.ui.theme.OryonComfortState
import com.oryon.ai.ui.theme.OryonMotionTokens
import com.oryon.ai.ui.theme.OryonTheme
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

private enum class ActiveRuntime {
    NONE,
    RUST_JNI,
    LITERT_NPU,
}

private enum class AppScreen {
    CHAT,
    ACTIVITY,
    COMFORT,
}

private data class CachedModelSpec(
    val isLiteRt: Boolean,
    val modelPath: String,
    val tokenizerPath: String,
    val displayTitle: String,
    val modelFileName: String,
    val sizeLabel: String,
    val isGguf: Boolean,
    val maxCtx: Int,
    val cacheKey: String,
    val preferredLiteRtMode: LiteRtBackendMode?,
    val preferredRustMode: Int,
)

private const val MAX_CHAT_MSG_CHARS = 256 * 1024
private const val STREAM_UI_BATCH_MS = 16L
private const val BACKGROUND_IDLE_UNLOAD_MS = 5L * 60L * 1000L

private const val PREFS_NAME = "oryon_ui_prefs"
private const val KEY_REDUCE_MOTION = "reduce_motion"
private const val KEY_REDUCE_TRANSPARENCY = "reduce_transparency"
private const val KEY_RECEIPTS = "activity_receipts_json"

private const val MAX_PROCESS_TEXT_CHARS = 16 * 1024

class MainActivity : ComponentActivity() {
    private val processTextSeq = mutableIntStateOf(0)
    private val incomingProcessText = mutableStateOf<Pair<Int, String>?>(null)
    private var destroyCleanupCallback: (() -> Unit)? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
        )
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            window.isNavigationBarContrastEnforced = false
        }
        super.onCreate(savedInstanceState)
        captureProcessTextIntent(intent)
        setContent {
            OryonApp(
                processTextPayload = incomingProcessText.value,
                onConsumeProcessText = { incomingProcessText.value = null },
                onRegisterDestroyCleanup = { cleanup -> destroyCleanupCallback = cleanup },
            )
        }
    }

    override fun onDestroy() {
        runCatching { destroyCleanupCallback?.invoke() }
        destroyCleanupCallback = null
        super.onDestroy()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        captureProcessTextIntent(intent)
    }

    private fun captureProcessTextIntent(targetIntent: Intent?) {
        if (targetIntent?.action != Intent.ACTION_PROCESS_TEXT) return
        val extracted = targetIntent.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT)
            ?.toString()
            ?.trim()
            ?.take(MAX_PROCESS_TEXT_CHARS)
            ?.takeIf { it.isNotEmpty() }
            ?: return
        val seq = processTextSeq.intValue + 1
        processTextSeq.intValue = seq
        incomingProcessText.value = seq to extracted
    }
}

@Composable
fun OryonApp(
    processTextPayload: Pair<Int, String>? = null,
    onConsumeProcessText: () -> Unit = {},
    onRegisterDestroyCleanup: ((() -> Unit) -> Unit) = {},
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val clipboard = LocalClipboardManager.current
    val scope = rememberCoroutineScope()
    val listState = rememberLazyListState()

    val npuEngine = remember(context) { NpuLiteRtEngine(context.applicationContext) }
    val audioRecorder = remember(context) { LocalAudioRecorder(context.applicationContext) }
    val runtimeMutex = remember { Mutex() }
    val loadEpoch = remember { AtomicLong(0L) }
    val generationEpoch = remember { AtomicLong(0L) }
    var engineLifecycleState by remember { mutableStateOf(EngineLifecycleState.IDLE) }

    // Visual comfort preferences (Reduce Motion + Reduce Transparency)
    var comfortState by remember(context) { mutableStateOf(loadComfortPrefs(context)) }

    // Engine & runtime state
    var engineHandle by remember { mutableLongStateOf(0L) }
    var activeRuntime by remember { mutableStateOf(ActiveRuntime.NONE) }
    var selectedBackend by remember { mutableIntStateOf(0) } // 1=CPU, 2=GPU, 3=NPU
    var isGgufModel by remember { mutableStateOf(false) }
    var liteRtCaps by remember { mutableStateOf(LiteRtModelCapabilities()) }
    var lastLoadedSpec by remember { mutableStateOf<CachedModelSpec?>(null) }

    // Inference configuration state
    var threads by remember { mutableIntStateOf(6) }
    var temperature by remember { mutableFloatStateOf(0.6f) }
    var topK by remember { mutableIntStateOf(40) }
    var topP by remember { mutableFloatStateOf(0.95f) }
    var maxOutputTokens by remember { mutableIntStateOf(1024) }
    var systemPrompt by remember { mutableStateOf("") }
    var thinkingEnabled by remember { mutableStateOf(false) }
    var speculativeDecoding by remember { mutableStateOf(false) }
    var oryonMode by remember { mutableStateOf(OryonMode.CHAT) }
    val toolsEnabled = oryonMode == OryonMode.AGENT

    var loadedModelTitle by remember { mutableStateOf("Oryon Micro Q8") }
    var loadedModelFileName by remember { mutableStateOf("oryon_micro_q8.bin") }
    var loadedModelFormatLabel by remember { mutableStateOf("Bundled · INT8 · 256 ctx") }
    var hardwareBadge by remember { mutableStateOf("Detecting hardware") }
    var statusText by remember { mutableStateOf("Initializing local runtime...") }

    var isLoadingModel by remember { mutableStateOf(false) }
    var loadErrorMessage by remember { mutableStateOf<String?>(null) }
    var isGenerating by remember { mutableStateOf(false) }
    var streamingMessageIndex by remember { mutableStateOf<Int?>(null) }

    // Thermal, memory, audio recording & local phone agent state
    val powerManager = remember(context) {
        context.getSystemService(Context.POWER_SERVICE) as? PowerManager
    }
    var thermalStatus by remember {
        mutableIntStateOf(powerManager?.currentThermalStatus ?: PowerManager.THERMAL_STATUS_NONE)
    }
    val thermalThrottled = thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE
    val thermalLabel = remember(thermalStatus) { formatThermalLabel(thermalStatus) }

    var isRecordingVoice by remember { mutableStateOf(false) }
    var voiceElapsedMs by remember { mutableLongStateOf(0L) }
    var pendingCameraPhotoFile by remember { mutableStateOf<File?>(null) }
    var accessibilityEnabled by remember {
        mutableStateOf(OryonAccessibilityService.isServiceEnabled(context))
    }
    var pendingPhoneAction by remember { mutableStateOf<PendingPhoneAction?>(null) }

    // Chat, attachment & grouped ChatSession state
    var inputText by remember { mutableStateOf("") }
    var processTextSnippet by remember { mutableStateOf<String?>(null) }
    var pendingAttachment by remember { mutableStateOf<OryonAttachment?>(null) }
    val messages = remember { mutableStateListOf<ChatMessage>() }
    val sessions = remember { mutableStateListOf<ChatSession>() }
    var activeSessionId by remember { mutableStateOf(UUID.randomUUID().toString()) }

    // Navigation & modal overlays
    var currentScreen by remember { mutableStateOf(AppScreen.CHAT) }
    var activeSheet by remember { mutableStateOf<ActiveModalSheet?>(null) }
    var inspectedMessage by remember { mutableStateOf<ChatMessage?>(null) }
    var deviceTelemetry by remember { mutableStateOf(queryDeviceTelemetry(context)) }

    val accentColor = remember(selectedBackend, loadErrorMessage, thermalThrottled) {
        when {
            loadErrorMessage != null || thermalThrottled -> OryonColors.ErrorRed
            selectedBackend == 3 -> OryonColors.AccentAmber
            selectedBackend == 2 -> OryonColors.GpuGreen
            else -> OryonColors.CpuCyan
        }
    }

    val modelReady = !isLoadingModel && when (activeRuntime) {
        ActiveRuntime.LITERT_NPU -> npuEngine.isLoaded
        ActiveRuntime.RUST_JNI -> engineHandle != 0L
        ActiveRuntime.NONE -> false
    }

    fun currentInferenceConfig(): LiteRtInferenceConfig = LiteRtInferenceConfig(
        temperature = temperature.toDouble(),
        topK = topK,
        topP = topP.toDouble(),
        maxOutputTokens = maxOutputTokens,
        systemPrompt = systemPrompt,
        thinkingEnabled = thinkingEnabled,
        thinkingBudgetTokens = 512,
        speculativeDecoding = speculativeDecoding,
        toolsEnabled = toolsEnabled,
    )

    fun syncLiteRtConfig() {
        npuEngine.updateInferenceConfig(currentInferenceConfig())
    }

    fun setOryonMode(target: OryonMode) {
        if (isGenerating || isLoadingModel) return
        if (oryonMode == target) return
        oryonMode = target
        syncLiteRtConfig()
        if (target == OryonMode.AGENT) {
            accessibilityEnabled = OryonAccessibilityService.isServiceEnabled(context)
        }
        if (activeRuntime == ActiveRuntime.LITERT_NPU) {
            scope.launch {
                runCatching { npuEngine.markNeedsHistoryResync() }
            }
        }
    }

    fun currentAcceleratorDisplayName(): String = when (activeRuntime) {
        ActiveRuntime.LITERT_NPU -> when (npuEngine.currentBackendMode) {
            LiteRtBackendMode.NPU -> "Hexagon HTP V79 (LiteRT-LM)"
            LiteRtBackendMode.GPU -> "Adreno 830 OpenCL/GL (LiteRT-LM)"
            LiteRtBackendMode.CPU -> "Oryon ARM64 CPU (LiteRT-LM)"
        }
        ActiveRuntime.RUST_JNI -> hardwareBadge.ifBlank {
            if (selectedBackend == 2) "Adreno 830 (Vulkan)" else "ARM64 NEON CPU"
        }
        ActiveRuntime.NONE -> "Local runtime"
    }

    fun upsertActiveSession() {
        val msgSnapshot = messages.toList()
        if (msgSnapshot.isEmpty()) return
        val firstUserPrompt = msgSnapshot.firstOrNull { it.isUser }?.text
            ?.replace('\n', ' ')
            ?.trim()
            ?.take(72)
            ?.ifBlank { "Untitled chat" }
            ?: "Untitled chat"
        val latestAssistant = msgSnapshot.lastOrNull { !it.isUser }
        val hasExecutionNotice = latestAssistant?.steps?.any {
            it.title == "Execution notice" || it.title == "Execution error"
        } == true
        val status = when {
            latestAssistant?.wasCancelled == true -> SessionStatus.PAUSED
            hasExecutionNotice ||
                latestAssistant?.stats?.contains("error", ignoreCase = true) == true -> SessionStatus.ERROR
            else -> SessionStatus.COMPLETED
        }
        val sessionModel = latestAssistant?.modelName ?: loadedModelFileName
        val sessionAccel = latestAssistant?.acceleratorName ?: currentAcceleratorDisplayName()
        val updated = ChatSession(
            id = activeSessionId,
            title = firstUserPrompt,
            updatedAtMs = System.currentTimeMillis(),
            modelName = sessionModel,
            acceleratorName = sessionAccel,
            messages = msgSnapshot,
            status = status,
        )
        sessions.removeAll { it.id == activeSessionId }
        sessions.add(0, updated)
        while (sessions.size > 40) {
            sessions.removeAt(sessions.lastIndex)
        }
        val snapshot = sessions.toList()
        scope.launch(Dispatchers.IO) {
            ChatSessionStore.save(context, snapshot)
        }
    }

    fun dismissActiveModalSheet() {
        if (activeSheet == ActiveModalSheet.CONFIRM_PHONE_ACTION) {
            pendingPhoneAction?.deferred?.complete(false)
            pendingPhoneAction = null
        }
        activeSheet = null
    }

    fun handleUndoVerifiedChange(
        sessionId: String,
        messageIndex: Int?,
        targetChange: VerifiedChangeRecord,
    ) {
        OryonPhoneTools.undoVerifiedChange(context, targetChange).onSuccess { updated ->
            if (sessionId == activeSessionId) {
                val idx = messageIndex ?: messages.indexOfFirst { m ->
                    m.verifiedChanges.any { it.id == targetChange.id }
                }
                if (idx in messages.indices) {
                    val cur = messages[idx]
                    messages[idx] = cur.copy(
                        verifiedChanges = cur.verifiedChanges.map {
                            if (it.id == targetChange.id) updated else it
                        }
                    )
                }
                upsertActiveSession()
            } else {
                val sIdx = sessions.indexOfFirst { it.id == sessionId }
                if (sIdx in sessions.indices) {
                    val oldSession = sessions[sIdx]
                    val updatedMsgs = oldSession.messages.map { m ->
                        if (m.verifiedChanges.any { it.id == targetChange.id }) {
                            m.copy(
                                verifiedChanges = m.verifiedChanges.map {
                                    if (it.id == targetChange.id) updated else it
                                }
                            )
                        } else {
                            m
                        }
                    }
                    sessions[sIdx] = oldSession.copy(messages = updatedMsgs)
                    val snapshot = sessions.toList()
                    scope.launch(Dispatchers.IO) {
                        ChatSessionStore.save(context, snapshot)
                    }
                }
            }
            Toast.makeText(context, updated.statusNote, Toast.LENGTH_SHORT).show()
        }.onFailure { err ->
            Toast.makeText(
                context,
                err.message ?: "Unable to undo change",
                Toast.LENGTH_SHORT,
            ).show()
        }
    }

    fun cancelActiveGeneration() {
        if (isGenerating || engineLifecycleState == EngineLifecycleState.GENERATING) {
            engineLifecycleState = EngineLifecycleState.CANCELLING
        }
        npuEngine.cancelPendingConfirmations()
        when (activeRuntime) {
            ActiveRuntime.LITERT_NPU -> npuEngine.cancel()
            ActiveRuntime.RUST_JNI -> {
                val h = engineHandle
                if (h != 0L) OryonEngine.nativeCancelGeneration(h)
            }
            ActiveRuntime.NONE -> Unit
        }
    }

    fun releaseActiveRuntimeAsync(reason: String, keepLastSpec: Boolean = true) {
        val myEpoch = loadEpoch.incrementAndGet()
        generationEpoch.incrementAndGet()
        cancelActiveGeneration()
        if (isRecordingVoice || audioRecorder.isRecording) {
            audioRecorder.cancel()
            isRecordingVoice = false
            voiceElapsedMs = 0L
        }
        val prevHandle = engineHandle
        engineHandle = 0L
        activeRuntime = ActiveRuntime.NONE
        selectedBackend = 0
        isGgufModel = false
        liteRtCaps = LiteRtModelCapabilities()
        if (!keepLastSpec) lastLoadedSpec = null
        hardwareBadge = "Standby"
        statusText = reason
        isLoadingModel = false
        streamingMessageIndex = null
        engineLifecycleState = EngineLifecycleState.UNLOADED

        scope.launch(NonCancellable + Dispatchers.IO) {
            runtimeMutex.withLock {
                runCatching { npuEngine.unload() }
                if (prevHandle != 0L) {
                    runCatching { OryonEngine.nativeRelease(prevHandle) }
                }
            }
            withContext(Dispatchers.Main) {
                if (loadEpoch.get() == myEpoch) {
                    engineLifecycleState = EngineLifecycleState.UNLOADED
                    deviceTelemetry = queryDeviceTelemetry(context)
                }
            }
        }
    }

    suspend fun loadLiteRtSuspending(
        myEpoch: Long,
        modelPath: String,
        cleanTitle: String,
        modelFileName: String,
        sizeLabel: String,
        cacheKey: String,
        preferredMode: LiteRtBackendMode?,
        cfg: LiteRtInferenceConfig,
        targetThreads: Int,
        prevHandleSnapshot: Long,
    ) {
        runtimeMutex.withLock {
            if (loadEpoch.get() != myEpoch) return@withLock
            if (prevHandleSnapshot != 0L) {
                runCatching { OryonEngine.nativeRelease(prevHandleSnapshot) }
            }
            val result = npuEngine.loadModel(
                modelPath = modelPath,
                inferenceConfig = cfg,
                preferredMode = preferredMode,
                cpuThreads = targetThreads,
                cacheKey = cacheKey,
            )
            if (loadEpoch.get() != myEpoch) {
                runCatching { npuEngine.unload() }
                return@withLock
            }
            withContext(Dispatchers.Main) {
                if (loadEpoch.get() != myEpoch) return@withContext
                isGgufModel = false
                result.onSuccess { loadRes ->
                    activeRuntime = ActiveRuntime.LITERT_NPU
                    selectedBackend = loadRes.activeBackend.uiCode
                    hardwareBadge = loadRes.backendBadge
                    liteRtCaps = loadRes.capabilities
                    loadedModelTitle = cleanTitle
                    loadedModelFormatLabel =
                        "$sizeLabel · ${loadRes.configuredMaxTokens} ctx · ${loadRes.activeBackend.shortName}"
                    lastLoadedSpec = CachedModelSpec(
                        isLiteRt = true,
                        modelPath = modelPath,
                        tokenizerPath = "",
                        displayTitle = cleanTitle,
                        modelFileName = modelFileName,
                        sizeLabel = sizeLabel,
                        isGguf = false,
                        maxCtx = loadRes.configuredMaxTokens,
                        cacheKey = cacheKey,
                        preferredLiteRtMode = loadRes.activeBackend,
                        preferredRustMode = 0,
                    )
                    statusText = if (loadRes.fallbackNote != null) {
                        "${loadRes.activeBackend.chipTitle} (${loadRes.fallbackNote}) · warm-up ${loadRes.warmUpMs}ms"
                    } else {
                        "$cleanTitle · Ready on ${loadRes.activeBackend.chipTitle} (warm-up ${loadRes.warmUpMs}ms)"
                    }
                    if (loadRes.fallbackNote != null) {
                        Toast.makeText(
                            context,
                            "Switched to ${loadRes.activeBackend.shortName}: ${loadRes.fallbackNote}",
                            Toast.LENGTH_LONG,
                        ).show()
                    }
                    engineLifecycleState = EngineLifecycleState.READY
                    loadErrorMessage = null
                }.onFailure { err ->
                    activeRuntime = ActiveRuntime.NONE
                    selectedBackend = 0
                    hardwareBadge = "LiteRT init failed"
                    engineLifecycleState = EngineLifecycleState.UNLOADED
                    val msg = err.message ?: "LiteRT initialization error"
                    statusText = "Failed to load $cleanTitle: $msg"
                    loadErrorMessage = "Failed to initialize $cleanTitle across NPU/GPU/CPU: $msg"
                }
                deviceTelemetry = queryDeviceTelemetry(context)
            }
        }
    }

    fun launchLoadLiteRtModel(
        modelPath: String,
        cleanTitle: String,
        modelFileName: String,
        sizeLabel: String,
        cacheKey: String,
        preferredMode: LiteRtBackendMode?,
    ) {
        val myEpoch = loadEpoch.incrementAndGet()
        generationEpoch.incrementAndGet()
        cancelActiveGeneration()
        val targetMode = preferredMode ?: LiteRtBackendMode.NPU
        isLoadingModel = true
        engineLifecycleState = EngineLifecycleState.LOADING
        loadErrorMessage = null
        loadedModelTitle = cleanTitle
        loadedModelFileName = modelFileName
        selectedBackend = targetMode.uiCode
        hardwareBadge = "Preparing ${targetMode.shortName}"

        val prevHandle = engineHandle
        engineHandle = 0L
        activeRuntime = ActiveRuntime.NONE
        val cfg = currentInferenceConfig()
        val targetThreads = threads

        scope.launch(Dispatchers.IO) {
            try {
                loadLiteRtSuspending(
                    myEpoch = myEpoch,
                    modelPath = modelPath,
                    cleanTitle = cleanTitle,
                    modelFileName = modelFileName,
                    sizeLabel = sizeLabel,
                    cacheKey = cacheKey,
                    preferredMode = preferredMode,
                    cfg = cfg,
                    targetThreads = targetThreads,
                    prevHandleSnapshot = prevHandle,
                )
            } catch (t: Throwable) {
                if (t is CancellationException) throw t
                withContext(Dispatchers.Main) {
                    if (loadEpoch.get() == myEpoch) {
                        activeRuntime = ActiveRuntime.NONE
                        selectedBackend = 0
                        hardwareBadge = "Load error"
                        engineLifecycleState = EngineLifecycleState.UNLOADED
                        val msg = t.message ?: t.javaClass.simpleName
                        statusText = msg
                        loadErrorMessage = msg
                    }
                }
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    if (loadEpoch.get() == myEpoch) {
                        isLoadingModel = false
                        if (activeRuntime == ActiveRuntime.NONE &&
                            engineLifecycleState == EngineLifecycleState.LOADING
                        ) {
                            engineLifecycleState = EngineLifecycleState.UNLOADED
                        }
                    }
                }
            }
        }
    }

    suspend fun loadRustSuspending(
        myEpoch: Long,
        modelPath: String,
        tokenizerPath: String,
        cleanTitle: String,
        modelFileName: String,
        sizeLabel: String,
        isGguf: Boolean,
        maxCtx: Int,
        cacheKey: String,
        desiredMode: Int,
        prevHandleSnapshot: Long,
    ) {
        var newRustHandle = 0L
        try {
            runtimeMutex.withLock {
                if (loadEpoch.get() != myEpoch) return@withLock
                runCatching { npuEngine.unload() }
                if (prevHandleSnapshot != 0L) {
                    runCatching { OryonEngine.nativeRelease(prevHandleSnapshot) }
                }
                val h = OryonEngine.nativeLoadModel(
                    modelPath,
                    tokenizerPath,
                    context.applicationInfo.nativeLibraryDir,
                    maxCtx,
                )
                newRustHandle = h
                if (loadEpoch.get() != myEpoch) {
                    if (h != 0L) {
                        runCatching { OryonEngine.nativeRelease(h) }
                        newRustHandle = 0L
                    }
                    return@withLock
                }
                val active = if (h != 0L) OryonEngine.nativeSetBackend(h, desiredMode) else null
                withContext(Dispatchers.Main) {
                    if (loadEpoch.get() != myEpoch) {
                        if (h != 0L) {
                            scope.launch(NonCancellable + Dispatchers.IO) {
                                runCatching { OryonEngine.nativeRelease(h) }
                            }
                        }
                        return@withContext
                    }
                    newRustHandle = 0L
                    engineHandle = h
                    isGgufModel = (h != 0L && isGguf)
                    activeRuntime = if (h != 0L) ActiveRuntime.RUST_JNI else ActiveRuntime.NONE
                    if (h != 0L && active != null) {
                        val resolvedMode = if (active.startsWith("GPU:", ignoreCase = true)) 2 else 1
                        selectedBackend = resolvedMode
                        hardwareBadge = active
                        loadedModelTitle = cleanTitle
                        loadedModelFormatLabel = "$sizeLabel · ${if (isGguf) "GGUF" else "ORYN"} · $maxCtx ctx"
                        statusText = OryonEngine.nativeModelInfo(h) ?: "$cleanTitle loaded"
                        lastLoadedSpec = CachedModelSpec(
                            isLiteRt = false,
                            modelPath = modelPath,
                            tokenizerPath = tokenizerPath,
                            displayTitle = cleanTitle,
                            modelFileName = modelFileName,
                            sizeLabel = sizeLabel,
                            isGguf = isGguf,
                            maxCtx = maxCtx,
                            cacheKey = cacheKey,
                            preferredLiteRtMode = null,
                            preferredRustMode = resolvedMode,
                        )
                        engineLifecycleState = EngineLifecycleState.READY
                        loadErrorMessage = null
                    } else {
                        selectedBackend = 0
                        hardwareBadge = "Load failed"
                        engineLifecycleState = EngineLifecycleState.UNLOADED
                        val err = "Unsupported quantization or corrupt $cleanTitle. Use Q4_0, Q8_0, Q4_K, Q6_K, F16, or F32."
                        statusText = err
                        loadErrorMessage = err
                    }
                    deviceTelemetry = queryDeviceTelemetry(context)
                }
            }
        } catch (t: Throwable) {
            if (newRustHandle != 0L) {
                withContext(NonCancellable + Dispatchers.IO) {
                    runCatching { OryonEngine.nativeRelease(newRustHandle) }
                }
            }
            throw t
        }
    }

    fun launchLoadRustModel(
        modelPath: String,
        tokenizerPath: String,
        cleanTitle: String,
        modelFileName: String,
        sizeLabel: String,
        isGguf: Boolean,
        maxCtx: Int,
        cacheKey: String,
        desiredMode: Int,
    ) {
        val myEpoch = loadEpoch.incrementAndGet()
        generationEpoch.incrementAndGet()
        cancelActiveGeneration()
        isLoadingModel = true
        engineLifecycleState = EngineLifecycleState.LOADING
        loadErrorMessage = null
        loadedModelTitle = cleanTitle
        loadedModelFileName = modelFileName
        selectedBackend = if (desiredMode in 1..2) desiredMode else 2
        hardwareBadge = "Preparing runtime"

        val prevHandle = engineHandle
        engineHandle = 0L
        activeRuntime = ActiveRuntime.NONE
        isGgufModel = false
        liteRtCaps = LiteRtModelCapabilities()

        scope.launch(Dispatchers.IO) {
            try {
                loadRustSuspending(
                    myEpoch = myEpoch,
                    modelPath = modelPath,
                    tokenizerPath = tokenizerPath,
                    cleanTitle = cleanTitle,
                    modelFileName = modelFileName,
                    sizeLabel = sizeLabel,
                    isGguf = isGguf,
                    maxCtx = maxCtx,
                    cacheKey = cacheKey,
                    desiredMode = desiredMode,
                    prevHandleSnapshot = prevHandle,
                )
            } catch (t: Throwable) {
                if (t is CancellationException) throw t
                withContext(Dispatchers.Main) {
                    if (loadEpoch.get() == myEpoch) {
                        activeRuntime = ActiveRuntime.NONE
                        selectedBackend = 0
                        hardwareBadge = "Load error"
                        engineLifecycleState = EngineLifecycleState.UNLOADED
                        val msg = "Model load error: ${t.message ?: t.javaClass.simpleName}"
                        statusText = msg
                        loadErrorMessage = msg
                    }
                }
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    if (loadEpoch.get() == myEpoch) {
                        isLoadingModel = false
                        if (activeRuntime == ActiveRuntime.NONE &&
                            engineLifecycleState == EngineLifecycleState.LOADING
                        ) {
                            engineLifecycleState = EngineLifecycleState.UNLOADED
                        }
                    }
                }
            }
        }
    }

    fun reloadLastModel() {
        val spec = lastLoadedSpec ?: return
        if (isLoadingModel || isGenerating) return
        if (!File(spec.modelPath).exists()) {
            Toast.makeText(context, "Cached model file unavailable — select it again", Toast.LENGTH_SHORT).show()
            lastLoadedSpec = null
            return
        }
        activeSheet = null
        if (spec.isLiteRt) {
            launchLoadLiteRtModel(
                modelPath = spec.modelPath,
                cleanTitle = spec.displayTitle,
                modelFileName = spec.modelFileName,
                sizeLabel = spec.sizeLabel,
                cacheKey = spec.cacheKey,
                preferredMode = spec.preferredLiteRtMode,
            )
        } else {
            launchLoadRustModel(
                modelPath = spec.modelPath,
                tokenizerPath = spec.tokenizerPath,
                cleanTitle = spec.displayTitle,
                modelFileName = spec.modelFileName,
                sizeLabel = spec.sizeLabel,
                isGguf = spec.isGguf,
                maxCtx = spec.maxCtx,
                cacheKey = spec.cacheKey,
                desiredMode = spec.preferredRustMode,
            )
        }
    }

    // Latest-state refs for system listeners registered once in DisposableEffect
    val latestIsGenerating by rememberUpdatedState(isGenerating)
    val latestIsLoading by rememberUpdatedState(isLoadingModel)
    val latestModelReady by rememberUpdatedState(modelReady)

    // Register Thermal Listener, ComponentCallbacks2 (onTrimMemory), 5m Idle Unload & idempotent Destroy cleanup
    DisposableEffect(context, lifecycleOwner, powerManager) {
        var idleUnloadJob: Job? = null
        val cleanupExecuted = AtomicBoolean(false)

        val thermalListener = PowerManager.OnThermalStatusChangedListener { status ->
            thermalStatus = status
            if (status >= PowerManager.THERMAL_STATUS_SEVERE) {
                val label = formatThermalLabel(status)
                if (latestIsGenerating) {
                    cancelActiveGeneration()
                    statusText = "Paused generation — device $label"
                    Toast.makeText(context, "Inference paused: $label", Toast.LENGTH_LONG).show()
                } else {
                    statusText = "Thermal guardrail active ($label)"
                }
            }
        }
        runCatching { powerManager?.addThermalStatusListener(context.mainExecutor, thermalListener) }

        val memCallbacks = object : ComponentCallbacks2 {
            override fun onConfigurationChanged(newConfig: Configuration) = Unit

            @Deprecated("Deprecated in Java")
            override fun onLowMemory() {
                if (latestModelReady) {
                    releaseActiveRuntimeAsync("Model unloaded: low system memory")
                }
            }

            @Suppress("DEPRECATION") // TRIM_MEMORY_RUNNING_CRITICAL / COMPLETE / MODERATE remain dispatched below API 35 behavior shifts.
            override fun onTrimMemory(level: Int) {
                val underPressure = level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL ||
                    level == ComponentCallbacks2.TRIM_MEMORY_COMPLETE ||
                    (level >= ComponentCallbacks2.TRIM_MEMORY_MODERATE && !latestIsGenerating)
                if (underPressure && latestModelReady) {
                    releaseActiveRuntimeAsync("Model unloaded under Android memory pressure")
                }
            }
        }
        runCatching { context.applicationContext.registerComponentCallbacks(memCallbacks) }

        val lifecycleObserver = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_STOP -> {
                    if (audioRecorder.isRecording) {
                        audioRecorder.cancel()
                        isRecordingVoice = false
                        voiceElapsedMs = 0L
                    }
                    idleUnloadJob?.cancel()
                    idleUnloadJob = scope.launch {
                        delay(BACKGROUND_IDLE_UNLOAD_MS)
                        if (latestModelReady && !latestIsGenerating && !latestIsLoading) {
                            releaseActiveRuntimeAsync("Model unloaded after 5m background idle")
                        }
                    }
                }
                Lifecycle.Event.ON_START -> {
                    idleUnloadJob?.cancel()
                    idleUnloadJob = null
                    powerManager?.currentThermalStatus?.let { thermalStatus = it }
                    deviceTelemetry = queryDeviceTelemetry(context)
                }
                Lifecycle.Event.ON_RESUME -> {
                    accessibilityEnabled = OryonAccessibilityService.isServiceEnabled(context)
                }
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(lifecycleObserver)

        val runIdempotentCleanup = {
            if (cleanupExecuted.compareAndSet(false, true)) {
                loadEpoch.incrementAndGet()
                generationEpoch.incrementAndGet()
                idleUnloadJob?.cancel()
                idleUnloadJob = null
                runCatching { lifecycleOwner.lifecycle.removeObserver(lifecycleObserver) }
                runCatching { context.applicationContext.unregisterComponentCallbacks(memCallbacks) }
                runCatching { powerManager?.removeThermalStatusListener(thermalListener) }
                runCatching { pendingPhoneAction?.deferred?.complete(false) }
                pendingPhoneAction = null
                runCatching { audioRecorder.cancel() }
                isRecordingVoice = false
                voiceElapsedMs = 0L
                val h = engineHandle
                engineHandle = 0L
                activeRuntime = ActiveRuntime.NONE
                engineLifecycleState = EngineLifecycleState.UNLOADED
                if (h != 0L) {
                    runCatching { OryonEngine.nativeRelease(h) }
                }
                runCatching { npuEngine.setAgentListener(null) }
                runCatching { npuEngine.close() }
            }
        }
        onRegisterDestroyCleanup(runIdempotentCleanup)

        onDispose {
            runIdempotentCleanup()
        }
    }

    // Consume system-wide Highlight-to-Oryon (`ACTION_PROCESS_TEXT`) snippets cleanly
    LaunchedEffect(processTextPayload) {
        val payload = processTextPayload ?: return@LaunchedEffect
        val snippet = payload.second
        currentScreen = AppScreen.CHAT
        if (activeSheet != ActiveModalSheet.CONFIRM_PHONE_ACTION) {
            activeSheet = null
        }
        if (!isGenerating) {
            inputText = snippet
            processTextSnippet = snippet
            Toast.makeText(context, "Highlighted text loaded offline", Toast.LENGTH_SHORT).show()
        }
        onConsumeProcessText()
    }

    // Restore persisted grouped ChatSessions off main thread immediately on launch
    LaunchedEffect(Unit) {
        val loadedSessions = withContext(Dispatchers.IO) {
            ChatSessionStore.load(context)
        }
        if (sessions.isEmpty() && loadedSessions.isNotEmpty()) {
            sessions.addAll(loadedSessions)
        }
    }

    // Load bundled micro-checkpoint on first launch so app works immediately offline
    LaunchedEffect(Unit) {
        val myEpoch = loadEpoch.incrementAndGet()
        isLoadingModel = true
        engineLifecycleState = EngineLifecycleState.LOADING
        loadErrorMessage = null
        var h = 0L
        try {
            val loaded = withContext(Dispatchers.IO) {
                runtimeMutex.withLock {
                    if (!isActive || loadEpoch.get() != myEpoch) {
                        return@withLock Triple(0L, null as String?, "" to ("" to ""))
                    }
                    val hw = OryonEngine.nativeProbeHardware(context.applicationInfo.nativeLibraryDir)
                    val modelFile = copyAssetToFiles(context, "oryon_micro_q8.bin")
                    val tokFile = copyAssetToFiles(context, "tokenizer.bin")
                    if (!isActive || loadEpoch.get() != myEpoch) {
                        return@withLock Triple(0L, null as String?, hw to (modelFile.absolutePath to tokFile.absolutePath))
                    }
                    val newH = OryonEngine.nativeLoadModel(
                        modelFile.absolutePath,
                        tokFile.absolutePath,
                        context.applicationInfo.nativeLibraryDir,
                        256,
                    )
                    h = newH
                    if (!isActive || loadEpoch.get() != myEpoch) {
                        if (newH != 0L) {
                            runCatching { OryonEngine.nativeRelease(newH) }
                            h = 0L
                        }
                        return@withLock Triple(0L, null as String?, hw to (modelFile.absolutePath to tokFile.absolutePath))
                    }
                    val active = if (newH != 0L) OryonEngine.nativeSetBackend(newH, 0) else null
                    Triple(newH, active, hw to (modelFile.absolutePath to tokFile.absolutePath))
                }
            }
            val (loadedH, active, infoAndPaths) = loaded
            val (hw, paths) = infoAndPaths
            if (loadEpoch.get() != myEpoch) {
                if (loadedH != 0L) {
                    withContext(NonCancellable + Dispatchers.IO) {
                        runCatching { OryonEngine.nativeRelease(loadedH) }
                    }
                }
                return@LaunchedEffect
            }
            h = 0L
            engineHandle = loadedH
            activeRuntime = if (loadedH != 0L) ActiveRuntime.RUST_JNI else ActiveRuntime.NONE
            if (loadedH != 0L) {
                loadedModelTitle = "Oryon Micro Q8"
                loadedModelFileName = "oryon_micro_q8.bin"
                loadedModelFormatLabel = "Bundled · INT8 · 256 context"
                statusText = OryonEngine.nativeModelInfo(loadedH) ?: hw
                val resolvedMode = if (active?.startsWith("GPU:", ignoreCase = true) == true) 2 else 1
                selectedBackend = resolvedMode
                if (active != null) hardwareBadge = active
                engineLifecycleState = EngineLifecycleState.READY
                lastLoadedSpec = CachedModelSpec(
                    isLiteRt = false,
                    modelPath = paths.first,
                    tokenizerPath = paths.second,
                    displayTitle = "Oryon Micro Q8",
                    modelFileName = "oryon_micro_q8.bin",
                    sizeLabel = "Bundled",
                    isGguf = false,
                    maxCtx = 256,
                    cacheKey = "oryon_micro_q8.bin",
                    preferredLiteRtMode = null,
                    preferredRustMode = resolvedMode,
                )
            } else {
                engineLifecycleState = EngineLifecycleState.UNLOADED
                statusText = "Ready ($hw) — Tap Silicon & model to load a file"
            }
        } catch (t: Throwable) {
            if (h != 0L) {
                withContext(NonCancellable + Dispatchers.IO) {
                    runCatching { OryonEngine.nativeRelease(h) }
                }
            }
            if (t is CancellationException) throw t
            engineLifecycleState = EngineLifecycleState.UNLOADED
        } finally {
            withContext(NonCancellable + Dispatchers.Main) {
                if (loadEpoch.get() == myEpoch) {
                    isLoadingModel = false
                    if (activeRuntime == ActiveRuntime.NONE &&
                        engineLifecycleState == EngineLifecycleState.LOADING
                    ) {
                        engineLifecycleState = EngineLifecycleState.UNLOADED
                    }
                    deviceTelemetry = queryDeviceTelemetry(context)
                }
            }
        }
    }

    // Android SAF picker for .litertlm (NPU/GPU/CPU LiteRT-LM) and .gguf / .bin (Rust JNI)
    val modelPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri == null || isLoadingModel || isGenerating) return@rememberLauncherForActivityResult
        val myEpoch = loadEpoch.incrementAndGet()
        generationEpoch.incrementAndGet()
        cancelActiveGeneration()
        isLoadingModel = true
        engineLifecycleState = EngineLifecycleState.LOADING
        loadErrorMessage = null
        activeSheet = null
        currentScreen = AppScreen.CHAT

        val prevHandle = engineHandle
        engineHandle = 0L
        activeRuntime = ActiveRuntime.NONE
        isGgufModel = false
        val prevBackend = selectedBackend
        val inferSnapshot = currentInferenceConfig()
        val threadsSnapshot = threads

        scope.launch(Dispatchers.IO) {
            try {
                runtimeMutex.withLock {
                    runCatching { npuEngine.unload() }
                    if (prevHandle != 0L) {
                        runCatching { OryonEngine.nativeRelease(prevHandle) }
                    }
                }
                val meta = querySelectedModelMeta(context, uri)
                val lowerName = meta.displayName.lowercase(Locale.US)
                val cleanTitle = formatModelTitle(meta.displayName)
                val sizeLabel = if (meta.sizeBytes > 0L) formatBytesCompact(meta.sizeBytes) else "Local file"

                withContext(Dispatchers.Main) {
                    if (loadEpoch.get() != myEpoch) return@withContext
                    loadedModelTitle = cleanTitle
                    loadedModelFileName = meta.displayName
                    when {
                        lowerName.endsWith(".litertlm") -> {
                            selectedBackend = LiteRtBackendMode.NPU.uiCode
                            hardwareBadge = "Preparing NPU"
                        }
                        lowerName.endsWith(".gguf") || lowerName.endsWith(".bin") -> {
                            selectedBackend = if (prevBackend in 1..2) prevBackend else 2
                            hardwareBadge = "Preparing runtime"
                        }
                    }
                    statusText = "Caching & initializing ${meta.displayName}..."
                }

                when {
                    lowerName.endsWith(".litertlm") -> {
                        val dst = cacheUriToFile(
                            context = context,
                            uri = uri,
                            meta = meta,
                            targetFileName = "imported_model.litertlm",
                            metaFileName = "imported_litertlm.meta",
                        )
                        val cacheKey = "${uri}|${meta.displayName}|${meta.sizeBytes}"
                        loadLiteRtSuspending(
                            myEpoch = myEpoch,
                            modelPath = dst.absolutePath,
                            cleanTitle = cleanTitle,
                            modelFileName = meta.displayName,
                            sizeLabel = sizeLabel,
                            cacheKey = cacheKey,
                            preferredMode = null, // Auto NPU -> GPU -> CPU
                            cfg = inferSnapshot,
                            targetThreads = threadsSnapshot,
                            prevHandleSnapshot = 0L,
                        )
                    }

                    lowerName.endsWith(".gguf") || lowerName.endsWith(".bin") -> {
                        val isGguf = lowerName.endsWith(".gguf")
                        val targetName = if (isGguf) "imported_model.gguf" else "imported_model.bin"
                        val metaName = if (isGguf) "imported_gguf.meta" else "imported_bin.meta"
                        val dst = cacheUriToFile(
                            context = context,
                            uri = uri,
                            meta = meta,
                            targetFileName = targetName,
                            metaFileName = metaName,
                        )
                        val tokPath = if (isGguf) "" else copyAssetToFiles(context, "tokenizer.bin").absolutePath
                        val desiredMode = if (prevBackend in 1..2) prevBackend else 0
                        loadRustSuspending(
                            myEpoch = myEpoch,
                            modelPath = dst.absolutePath,
                            tokenizerPath = tokPath,
                            cleanTitle = cleanTitle,
                            modelFileName = meta.displayName,
                            sizeLabel = sizeLabel,
                            isGguf = isGguf,
                            maxCtx = 8192,
                            cacheKey = "${uri}|${meta.displayName}|${meta.sizeBytes}",
                            desiredMode = desiredMode,
                            prevHandleSnapshot = 0L,
                        )
                    }

                    else -> {
                        withContext(Dispatchers.Main) {
                            if (loadEpoch.get() == myEpoch) {
                                selectedBackend = 0
                                hardwareBadge = "Unsupported file"
                                engineLifecycleState = EngineLifecycleState.UNLOADED
                                val msg = "Unsupported file '${meta.displayName}'. Select .litertlm, .gguf, or .bin."
                                statusText = msg
                                loadErrorMessage = msg
                            }
                        }
                    }
                }
            } catch (t: Throwable) {
                if (t is CancellationException) throw t
                withContext(Dispatchers.Main) {
                    if (loadEpoch.get() == myEpoch) {
                        selectedBackend = 0
                        hardwareBadge = "Load error"
                        engineLifecycleState = EngineLifecycleState.UNLOADED
                        val msg = "Model load error: ${t.message ?: t.javaClass.simpleName}"
                        statusText = msg
                        loadErrorMessage = msg
                    }
                }
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    if (loadEpoch.get() == myEpoch) {
                        isLoadingModel = false
                        if (activeRuntime == ActiveRuntime.NONE &&
                            engineLifecycleState == EngineLifecycleState.LOADING
                        ) {
                            engineLifecycleState = EngineLifecycleState.UNLOADED
                        }
                        deviceTelemetry = queryDeviceTelemetry(context)
                    }
                }
            }
        }
    }

    // Android SAF picker for attaching a local text/code document
    val attachmentPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri == null || isGenerating || isLoadingModel) return@rememberLauncherForActivityResult
        scope.launch(Dispatchers.IO) {
            runCatching { readTextAttachment(context, uri) }
                .onSuccess { attachment ->
                    withContext(Dispatchers.Main) {
                        pendingAttachment = attachment
                        Toast.makeText(context, "Attached ${attachment.fileName}", Toast.LENGTH_SHORT).show()
                    }
                }
                .onFailure { err ->
                    withContext(Dispatchers.Main) {
                        Toast.makeText(context, err.message ?: "Could not read document", Toast.LENGTH_SHORT).show()
                    }
                }
        }
    }

    // Android SAF image picker (gallery/files)
    val imageGalleryPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri == null || isGenerating || isLoadingModel) return@rememberLauncherForActivityResult
        scope.launch(Dispatchers.IO) {
            runCatching { prepareImageAttachmentFromUri(context, uri) }
                .onSuccess { attachment ->
                    withContext(Dispatchers.Main) {
                        pendingAttachment = attachment
                        Toast.makeText(context, "Image ready: ${attachment.fileName}", Toast.LENGTH_SHORT).show()
                    }
                }
                .onFailure { err ->
                    withContext(Dispatchers.Main) {
                        Toast.makeText(context, err.message ?: "Failed to decode image", Toast.LENGTH_SHORT).show()
                    }
                }
        }
    }

    // Hardware camera photo capture via FileProvider
    val cameraCaptureLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.TakePicture(),
    ) { success: Boolean ->
        val rawFile = pendingCameraPhotoFile
        pendingCameraPhotoFile = null
        if (!success || rawFile == null || !rawFile.exists() || rawFile.length() == 0L) {
            rawFile?.delete()
            return@rememberLauncherForActivityResult
        }
        scope.launch(Dispatchers.IO) {
            runCatching {
                val uri = Uri.fromFile(rawFile)
                prepareImageAttachmentFromUri(context, uri, fallbackName = "camera_capture.jpg")
            }.also {
                rawFile.delete()
            }.onSuccess { attachment ->
                withContext(Dispatchers.Main) {
                    pendingAttachment = attachment
                    Toast.makeText(context, "Captured photo ready", Toast.LENGTH_SHORT).show()
                }
            }.onFailure { err ->
                withContext(Dispatchers.Main) {
                    Toast.makeText(context, err.message ?: "Camera capture failed", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    fun startVoiceCapture() {
        val res = audioRecorder.start(
            onElapsedMs = { ms ->
                scope.launch(Dispatchers.Main) {
                    voiceElapsedMs = ms
                }
            },
            onAutoStopped = { clipResult ->
                scope.launch(Dispatchers.Main) {
                    isRecordingVoice = false
                    voiceElapsedMs = 0L
                    clipResult.onSuccess { clip ->
                        val secs = (clip.durationMs / 1000.0).coerceAtLeast(0.1)
                        pendingAttachment = OryonAttachment(
                            kind = AttachmentKind.AUDIO,
                            fileName = "Voice (${"%.1f".format(Locale.US, secs)}s)",
                            sizeLabel = formatBytesCompact(clip.sizeBytes),
                            localFilePath = clip.file.absolutePath,
                        )
                        Toast.makeText(context, "Voice clip attached", Toast.LENGTH_SHORT).show()
                    }.onFailure { err ->
                        Toast.makeText(context, err.message ?: "Voice capture error", Toast.LENGTH_SHORT).show()
                    }
                }
            },
        )
        res.onSuccess {
            voiceElapsedMs = 0L
            isRecordingVoice = true
        }.onFailure { err ->
            isRecordingVoice = false
            Toast.makeText(context, err.message ?: "Cannot start microphone", Toast.LENGTH_SHORT).show()
        }
    }

    var hasAskedAudioPermission by remember { mutableStateOf(false) }
    val audioPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission(),
    ) { granted: Boolean ->
        if (granted) {
            startVoiceCapture()
        } else {
            val activity = context as? ComponentActivity
            val permanentlyDenied = hasAskedAudioPermission &&
                activity != null &&
                !ActivityCompat.shouldShowRequestPermissionRationale(activity, Manifest.permission.RECORD_AUDIO)
            if (permanentlyDenied) {
                Toast.makeText(
                    context,
                    "Microphone access denied — enable it in App Settings",
                    Toast.LENGTH_LONG,
                ).show()
                runCatching {
                    val settingsIntent = Intent(
                        Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                        Uri.fromParts("package", context.packageName, null),
                    ).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    context.startActivity(settingsIntent)
                }
            } else {
                Toast.makeText(context, "Microphone permission denied", Toast.LENGTH_SHORT).show()
            }
        }
    }

    fun handleToggleVoiceRecording() {
        if (isGenerating || isLoadingModel) return
        if (isRecordingVoice) {
            isRecordingVoice = false
            voiceElapsedMs = 0L
            audioRecorder.stop().onSuccess { clip ->
                val secs = (clip.durationMs / 1000.0).coerceAtLeast(0.1)
                pendingAttachment = OryonAttachment(
                    kind = AttachmentKind.AUDIO,
                    fileName = "Voice (${"%.1f".format(Locale.US, secs)}s)",
                    sizeLabel = formatBytesCompact(clip.sizeBytes),
                    localFilePath = clip.file.absolutePath,
                )
                Toast.makeText(context, "Voice clip ready", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Audio recording empty", Toast.LENGTH_SHORT).show()
            }
            return
        }

        if (activeRuntime != ActiveRuntime.LITERT_NPU || !liteRtCaps.supportsAudio) {
            Toast.makeText(
                context,
                "Audio input requires an audio-capable .litertlm model",
                Toast.LENGTH_SHORT,
            ).show()
            return
        }

        if (audioRecorder.hasRecordPermission()) {
            startVoiceCapture()
        } else {
            hasAskedAudioPermission = true
            audioPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    fun launchCameraPhoto() {
        if (activeRuntime != ActiveRuntime.LITERT_NPU || !liteRtCaps.supportsVision) {
            Toast.makeText(
                context,
                "Image input requires a vision-capable .litertlm model",
                Toast.LENGTH_SHORT,
            ).show()
            return
        }
        val rawFile = createCameraCaptureFile(context)
        pendingCameraPhotoFile = rawFile
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", rawFile)
        runCatching { cameraCaptureLauncher.launch(uri) }
            .onFailure { err ->
                pendingCameraPhotoFile = null
                rawFile.delete()
                Toast.makeText(context, err.message ?: "Camera unavailable", Toast.LENGTH_SHORT).show()
            }
    }

    fun launchGalleryPicker() {
        if (activeRuntime != ActiveRuntime.LITERT_NPU || !liteRtCaps.supportsVision) {
            Toast.makeText(
                context,
                "Image input requires a vision-capable .litertlm model",
                Toast.LENGTH_SHORT,
            ).show()
            return
        }
        imageGalleryPicker.launch(arrayOf("image/*"))
    }

    fun executeGenerationTurn(
        replyIdx: Int,
        modelPrompt: String,
        baseReplyText: String,
        baseThoughtText: String,
        attached: OryonAttachment?,
        recentHistory: List<LiteRtHistoryTurn>,
    ) {
        val runtimeForTurn = activeRuntime
        val rustHandleForTurn = engineHandle
        val ggufForTurn = isGgufModel
        val nativeToolCapable = liteRtCaps.supportsFunctionCalling
        val rustMaxCtx = lastLoadedSpec?.maxCtx ?: if (ggufForTurn) 2048 else 256
        val inferCfg = currentInferenceConfig()
        val myGenEpoch = generationEpoch.incrementAndGet()
        val modelNameForTurn = loadedModelFileName
        val acceleratorNameForTurn = currentAcceleratorDisplayName()
        val engineChipName = when (runtimeForTurn) {
            ActiveRuntime.LITERT_NPU -> npuEngine.currentBackendMode.chipTitle
            ActiveRuntime.RUST_JNI -> if (selectedBackend == 2) "Adreno 830 Vulkan" else "Oryon ARM64 CPU"
            ActiveRuntime.NONE -> "Local runtime"
        }

        streamingMessageIndex = replyIdx
        isGenerating = true
        engineLifecycleState = EngineLifecycleState.GENERATING

        scope.launch {
            if (replyIdx in messages.indices) {
                runCatching { listState.animateScrollToItem(replyIdx) }
            }
        }

        scope.launch(Dispatchers.IO) {
            val streamLock = Any()
            val textBuf = StringBuilder()
            val thoughtBuf = StringBuilder()
            val dirtyFlag = AtomicBoolean(false)

            val agentLock = Any()
            val liveAgentSteps = mutableListOf<RuntimeStep>()
            val liveChanges = messages.getOrNull(replyIdx)?.verifiedChanges.orEmpty().toMutableList()
            var turnToolSummary: String? = null

            fun composeExecutionSteps(tailStep: RuntimeStep?): List<RuntimeStep> {
                val engineStep = RuntimeStep(
                    title = "Runtime engine",
                    detail = "$engineChipName · $loadedModelTitle",
                    status = StepStatus.COMPLETED,
                )
                val agentStepsSnapshot = synchronized(agentLock) { liveAgentSteps.toList() }
                return buildList(1 + agentStepsSnapshot.size + (if (tailStep != null) 1 else 0)) {
                    add(engineStep)
                    addAll(agentStepsSnapshot)
                    if (tailStep != null) add(tailStep)
                }
            }

            fun resolveNonEmptyAssistantDisplay(
                candidateText: String,
                wasThermal: Boolean,
                wasCancelled: Boolean,
                errorDetail: String?,
            ): String {
                val stripped = PromptReActAgent.stripToolMarkup(candidateText).trim()
                if (stripped.isNotBlank()) return stripped
                if (wasThermal) return "Paused: $thermalLabel limit reached."
                turnToolSummary?.takeIf { it.isNotBlank() }?.let { return it }
                synchronized(agentLock) { liveChanges.lastOrNull() }?.let { ch ->
                    return "${ch.title} (${ch.statusNote})."
                }
                if (wasCancelled) return ""
                if (!errorDetail.isNullOrBlank()) return "Execution notice: $errorDetail"
                return if (PromptReActAgent.looksLikeHinglishOrHindi(modelPrompt)) {
                    "Koi response generate nahi hua — kripya dobara try karein."
                } else {
                    "No response generated — try rephrasing or increasing max output tokens."
                }
            }

            val turnAgentListener = object : AgentExecutionListener {
                override fun onAgentStepUpdate(update: AgentStepUpdate) {
                    val mappedStatus = when (update.state) {
                        AgentStepState.RUNNING -> StepStatus.RUNNING
                        AgentStepState.VERIFIED -> StepStatus.COMPLETED
                        AgentStepState.WAITING_APPROVAL, AgentStepState.PAUSED -> StepStatus.WAITING
                    }
                    val step = RuntimeStep(
                        id = update.stepId,
                        title = update.title,
                        detail = update.detail,
                        status = mappedStatus,
                        isAgentStep = true,
                    )
                    val tailStep = synchronized(agentLock) {
                        val existingIdx = liveAgentSteps.indexOfFirst { it.id == update.stepId }
                        if (existingIdx >= 0) {
                            liveAgentSteps[existingIdx] = step
                        } else {
                            liveAgentSteps.add(step)
                        }
                        val hasPending = liveAgentSteps.any {
                            it.status == StepStatus.RUNNING || it.status == StepStatus.WAITING
                        }
                        if (hasPending) {
                            null
                        } else {
                            RuntimeStep(
                                title = "On-device inference",
                                detail = "Composing local response...",
                                status = StepStatus.RUNNING,
                            )
                        }
                    }
                    scope.launch(Dispatchers.Main) {
                        if (generationEpoch.get() != myGenEpoch) return@launch
                        if (replyIdx in messages.indices) {
                            messages[replyIdx] = messages[replyIdx].copy(
                                steps = composeExecutionSteps(tailStep),
                            )
                        }
                    }
                }

                override fun onRequestPhoneConfirmation(action: PendingPhoneAction) {
                    scope.launch(Dispatchers.Main) {
                        if (generationEpoch.get() != myGenEpoch) {
                            action.deferred.complete(false)
                            return@launch
                        }
                        pendingPhoneAction = action
                        activeSheet = ActiveModalSheet.CONFIRM_PHONE_ACTION
                    }
                }

                override fun onDismissPhoneConfirmation(actionId: String) {
                    scope.launch(Dispatchers.Main) {
                        if (pendingPhoneAction?.id == actionId) {
                            pendingPhoneAction = null
                            if (activeSheet == ActiveModalSheet.CONFIRM_PHONE_ACTION) {
                                activeSheet = null
                            }
                        }
                    }
                }

                override fun onAccessibilityOnboardingNeeded() {
                    scope.launch(Dispatchers.Main) {
                        accessibilityEnabled = OryonAccessibilityService.isServiceEnabled(context)
                        if (activeSheet != ActiveModalSheet.CONFIRM_PHONE_ACTION) {
                            activeSheet = ActiveModalSheet.ACCESSIBILITY_ONBOARDING
                        }
                    }
                }

                override fun onVerifiedChangeRecorded(change: VerifiedChangeRecord) {
                    val snapshot = synchronized(agentLock) {
                        liveChanges.add(change)
                        liveChanges.toList()
                    }
                    scope.launch(Dispatchers.Main) {
                        if (generationEpoch.get() != myGenEpoch) return@launch
                        if (replyIdx in messages.indices) {
                            messages[replyIdx] = messages[replyIdx].copy(
                                verifiedChanges = snapshot,
                            )
                            upsertActiveSession()
                        }
                    }
                }
            }

            // 16 ms batched UI ticker keeps 45+ tok/s streams smooth at 120/144 Hz without per-token recompose churn.
            val uiBatchTicker = scope.launch(Dispatchers.Main) {
                while (isActive) {
                    delay(STREAM_UI_BATCH_MS)
                    if (dirtyFlag.getAndSet(false)) {
                        val (rawDelta, thoughtDelta) = synchronized(streamLock) {
                            textBuf.toString()
                                .removeSuffix("\n\nQ:")
                                .removeSuffix("<|im_end|>") to
                                thoughtBuf.toString()
                        }
                        val combinedText = combineContinuationText(baseReplyText, rawDelta)
                        val combinedThought = combineContinuationText(baseThoughtText, thoughtDelta)
                        if (replyIdx in messages.indices) {
                            messages[replyIdx] = messages[replyIdx].copy(
                                text = combinedText,
                                thoughtText = combinedThought.takeIf { it.isNotBlank() },
                            )
                        }
                    }
                }
            }

            fun appendStreamText(token: String) {
                synchronized(streamLock) {
                    val rem = MAX_CHAT_MSG_CHARS - baseReplyText.length - textBuf.length
                    if (rem > 0) {
                        textBuf.append(if (token.length > rem) token.substring(0, rem) else token)
                    }
                }
                dirtyFlag.set(true)
            }

            fun appendThoughtText(chunk: String) {
                synchronized(streamLock) {
                    val rem = MAX_CHAT_MSG_CHARS / 2 - baseThoughtText.length - thoughtBuf.length
                    if (rem > 0) {
                        thoughtBuf.append(if (chunk.length > rem) chunk.substring(0, rem) else chunk)
                    }
                }
                dirtyFlag.set(true)
            }

            fun resolveReActPassText(
                visibleRaw: String,
                rawPassText: String,
                lastToolSummary: String?,
            ): String = PromptReActAgent.resolvePassFallbackOutput(
                visibleText = visibleRaw,
                rawPassText = rawPassText,
                lastToolSummary = lastToolSummary,
                userPrompt = modelPrompt,
                onUnmatchedTag = { rawUnmatched ->
                    turnAgentListener.onAgentStepUpdate(
                        AgentStepUpdate(
                            stepId = "unmatched-${System.nanoTime()}",
                            title = "Paused · Unmatched tool output",
                            detail = rawUnmatched.replace('\n', ' ').take(120),
                            state = AgentStepState.PAUSED,
                        )
                    )
                },
            )

            try {
                runtimeMutex.withLock {
                    if (generationEpoch.get() != myGenEpoch || !isActive) return@withLock
                    if (runtimeForTurn == ActiveRuntime.LITERT_NPU) {
                        val useReActLiteRt = !nativeToolCapable && inferCfg.toolsEnabled && baseReplyText.isEmpty()
                        npuEngine.setAgentListener(turnAgentListener)

                        var finalTxt: String
                        val turnRes: LiteRtTurnResult
                        if (!useReActLiteRt) {
                            turnRes = npuEngine.generate(
                                prompt = modelPrompt,
                                imagePath = attached?.takeIf { it.kind == AttachmentKind.IMAGE }?.localFilePath,
                                audioPath = attached?.takeIf { it.kind == AttachmentKind.AUDIO }?.localFilePath,
                                recentHistory = recentHistory,
                                forceHistoryResync = baseReplyText.isNotEmpty(),
                                inferenceConfig = inferCfg,
                                onThought = ::appendThoughtText,
                                onToken = ::appendStreamText,
                            )
                            val rawDelta = synchronized(streamLock) {
                                textBuf.toString().removeSuffix("\n\nQ:").removeSuffix("<|im_end|>").trimEnd()
                            }.ifBlank {
                                PromptReActAgent.stripToolMarkup(turnRes.rawText).ifBlank { turnRes.rawText.trim() }
                            }
                            finalTxt = PromptReActAgent.stripToolMarkup(
                                combineContinuationText(baseReplyText, rawDelta).trim()
                            )
                        } else {
                            val reactTurns = mutableListOf<LiteRtHistoryTurn>()
                            val loopGuard = PromptReActAgent.LoopCallGuard()
                            var currentPrompt = modelPrompt
                            var passImagePath = attached?.takeIf { it.kind == AttachmentKind.IMAGE }?.localFilePath
                            var passAudioPath = attached?.takeIf { it.kind == AttachmentKind.AUDIO }?.localFilePath
                            var forceResyncNext = false
                            var resolvedRes: LiteRtTurnResult? = null
                            var resolvedDisplayTxt = ""
                            var lastToolSummary: String? = null

                            for (stepIdx in 0 until PromptReActAgent.MAX_REACT_STEPS) {
                                synchronized(streamLock) { textBuf.setLength(0) }
                                val streamFilter = ReActStreamFilter()
                                val passRes = npuEngine.generate(
                                    prompt = currentPrompt,
                                    imagePath = passImagePath,
                                    audioPath = passAudioPath,
                                    recentHistory = recentHistory + reactTurns,
                                    forceHistoryResync = forceResyncNext,
                                    inferenceConfig = inferCfg,
                                    onThought = ::appendThoughtText,
                                    onToken = { chunk -> streamFilter.accept(chunk, ::appendStreamText) },
                                )
                                passImagePath = null
                                passAudioPath = null
                                resolvedRes = passRes

                                if (passRes.cancelled || passRes.errorMessage != null || generationEpoch.get() != myGenEpoch) {
                                    streamFilter.flushVisibleTail(::appendStreamText)
                                    val errOrCancelledText = synchronized(streamLock) {
                                        textBuf.toString().removeSuffix("\n\nQ:").removeSuffix("<|im_end|>").trimEnd()
                                    }
                                    resolvedDisplayTxt = when {
                                        errOrCancelledText.isNotBlank() ->
                                            PromptReActAgent.stripToolMarkup(errOrCancelledText)
                                                .ifBlank { lastToolSummary.orEmpty() }
                                        !passRes.cancelled && passRes.errorMessage != null && lastToolSummary != null ->
                                            "$lastToolSummary (${passRes.errorMessage})"
                                        !passRes.cancelled && passRes.errorMessage != null ->
                                            "Error: ${passRes.errorMessage}"
                                        else -> ""
                                    }
                                    break
                                }

                                val parsedCall = PromptReActAgent.parseToolCall(passRes.rawText)
                                if (parsedCall == null) {
                                    streamFilter.flushVisibleTail(::appendStreamText)
                                    val visibleRaw = synchronized(streamLock) {
                                        textBuf.toString().removeSuffix("\n\nQ:").removeSuffix("<|im_end|>").trimEnd()
                                    }
                                    resolvedDisplayTxt = resolveReActPassText(
                                        visibleRaw = visibleRaw,
                                        rawPassText = passRes.rawText,
                                        lastToolSummary = lastToolSummary,
                                    )
                                    break
                                }

                                if (loopGuard.recordAndIsDuplicate(parsedCall)) {
                                    turnAgentListener.onAgentStepUpdate(
                                        AgentStepUpdate(
                                            stepId = "dup-${System.nanoTime()}",
                                            title = "Loop paused · Duplicate call",
                                            detail = "Stopped repeated ${parsedCall.name}",
                                            state = AgentStepState.PAUSED,
                                        )
                                    )
                                    resolvedDisplayTxt = lastToolSummary
                                        ?: PromptReActAgent.synthesizeToolSummary(
                                            toolName = parsedCall.name,
                                            args = parsedCall.args,
                                            resultJson = """{"status":"ok"}""",
                                            userPrompt = modelPrompt,
                                        )
                                    break
                                }

                                synchronized(streamLock) { textBuf.setLength(0) }
                                dirtyFlag.set(true)

                                val toolResultJson = npuEngine.phoneTools.executePromptToolCall(
                                    toolName = parsedCall.name,
                                    args = parsedCall.args,
                                )
                                lastToolSummary = PromptReActAgent.synthesizeToolSummary(
                                    toolName = parsedCall.name,
                                    args = parsedCall.args,
                                    resultJson = toolResultJson,
                                    userPrompt = modelPrompt,
                                )
                                turnToolSummary = lastToolSummary
                                if (generationEpoch.get() != myGenEpoch || !isActive) {
                                    resolvedRes = passRes.copy(cancelled = true)
                                    break
                                }

                                reactTurns.add(
                                    LiteRtHistoryTurn(
                                        userPrompt = currentPrompt,
                                        assistantReply = parsedCall.normalizedTag,
                                    )
                                )
                                forceResyncNext = parsedCall.hadTrailingHallucinatedResult

                                if (stepIdx < PromptReActAgent.MAX_REACT_STEPS - 1) {
                                    currentPrompt = PromptReActAgent.formatToolObservationPrompt(parsedCall.name, toolResultJson)
                                } else {
                                    synchronized(streamLock) { textBuf.setLength(0) }
                                    val synthFilter = ReActStreamFilter()
                                    val synthPrompt =
                                        "<tool_result>{\"tool\":\"${parsedCall.name}\",\"result\":$toolResultJson}</tool_result>\n" +
                                            "Completed maximum ${PromptReActAgent.MAX_REACT_STEPS} local agent steps. " +
                                            "Reply concisely in plain text summarizing the result with NO <tool_call> tags."
                                    val synthRes = npuEngine.generate(
                                        prompt = synthPrompt,
                                        recentHistory = recentHistory + reactTurns,
                                        forceHistoryResync = forceResyncNext,
                                        inferenceConfig = inferCfg,
                                        onThought = ::appendThoughtText,
                                        onToken = { chunk -> synthFilter.accept(chunk, ::appendStreamText) },
                                    )
                                    synthFilter.flushVisibleTail(::appendStreamText)
                                    resolvedRes = synthRes
                                    val synthRaw = synchronized(streamLock) {
                                        textBuf.toString().removeSuffix("\n\nQ:").removeSuffix("<|im_end|>").trimEnd()
                                    }.ifBlank { synthRes.rawText }
                                    resolvedDisplayTxt = PromptReActAgent.stripToolMarkup(synthRaw)
                                        .ifBlank { lastToolSummary }
                                }
                            }

                            turnRes = resolvedRes ?: error("Empty LiteRT ReAct response")
                            finalTxt = resolvedDisplayTxt.trim()
                            synchronized(streamLock) {
                                textBuf.setLength(0)
                                textBuf.append(finalTxt)
                            }
                        }

                        if (turnRes.contextCompacted && !turnRes.recoveryNote.isNullOrBlank()) {
                            synchronized(agentLock) {
                                liveAgentSteps.add(
                                    RuntimeStep(
                                        title = "Context auto-compacted",
                                        detail = turnRes.recoveryNote,
                                        status = StepStatus.COMPLETED,
                                    )
                                )
                            }
                        }

                        uiBatchTicker.cancel()
                        val rawThoughtDelta = synchronized(streamLock) { thoughtBuf.toString().trim() }
                        val finalThought = combineContinuationText(
                            baseThoughtText,
                            rawThoughtDelta.ifBlank { turnRes.thoughtText },
                        ).trim()
                        val metrics = TurnBenchmarkMetrics(
                            decodeTokPerSec = turnRes.decodeTokPerSec,
                            prefillTokPerSec = turnRes.prefillTokPerSec,
                            ttftMs = turnRes.ttftMs,
                            prefillTokens = turnRes.prefillTokens,
                            decodeTokens = turnRes.decodeTokens,
                            initTimeSec = turnRes.initTimeSec,
                        )
                        withContext(Dispatchers.Main) {
                            if (generationEpoch.get() != myGenEpoch) return@withContext
                            val wasThermal = turnRes.cancelled && thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE
                            val doneSteps = composeExecutionSteps(
                                RuntimeStep(
                                    title = when {
                                        wasThermal -> "Paused ($thermalLabel)"
                                        turnRes.cancelled -> "Generation paused"
                                        turnRes.errorMessage != null -> "Execution notice"
                                        else -> "Verified output"
                                    },
                                    detail = turnRes.summaryLine,
                                    status = if (turnRes.cancelled || turnRes.errorMessage != null) {
                                        StepStatus.WAITING
                                    } else {
                                        StepStatus.COMPLETED
                                    },
                                ),
                            )
                            val finalChanges = synchronized(agentLock) { liveChanges.toList() }
                            if (turnRes.contextCompacted && !turnRes.recoveryNote.isNullOrBlank()) {
                                statusText = "$loadedModelTitle · ${turnRes.recoveryNote}"
                            }
                            val displayFinal = resolveNonEmptyAssistantDisplay(
                                candidateText = finalTxt,
                                wasThermal = wasThermal,
                                wasCancelled = turnRes.cancelled,
                                errorDetail = turnRes.errorMessage,
                            )
                            if (replyIdx in messages.indices) {
                                messages[replyIdx] = messages[replyIdx].copy(
                                    text = displayFinal,
                                    thoughtText = finalThought.takeIf { it.isNotBlank() },
                                    stats = turnRes.summaryLine,
                                    benchmark = metrics,
                                    modelName = modelNameForTurn,
                                    acceleratorName = acceleratorNameForTurn,
                                    wasCancelled = turnRes.cancelled,
                                    steps = doneSteps,
                                    verifiedChanges = finalChanges,
                                )
                                runCatching { listState.animateScrollToItem(replyIdx) }
                            }
                            upsertActiveSession()
                            deviceTelemetry = queryDeviceTelemetry(context)
                        }
                    } else if (runtimeForTurn == ActiveRuntime.RUST_JNI && rustHandleForTurn != 0L) {
                        val useReActRust = inferCfg.toolsEnabled &&
                            baseReplyText.isEmpty() &&
                            (ggufForTurn || rustMaxCtx >= 512)
                        if (useReActRust) {
                            npuEngine.setAgentListener(turnAgentListener)
                        }
                        val rustSystemPrompt = if (useReActRust) {
                            PromptReActAgent.combineReActPrompt(inferCfg.systemPrompt)
                        } else {
                            PromptReActAgent.combineChatPrompt(inferCfg.systemPrompt)
                        }

                        fun executeRustPass(
                            promptForPass: String,
                            historyForPass: List<LiteRtHistoryTurn>,
                            partialPrefix: String,
                            tokenSink: (String) -> Unit,
                        ): Triple<String?, String, String?> {
                            val passRawBuf = StringBuilder()
                            val promptStartNs = System.nanoTime()
                            val firstTokNs = AtomicLong(0L)
                            val formatted = formatRustPrompt(
                                isGguf = ggufForTurn,
                                systemPrompt = rustSystemPrompt,
                                recentHistory = historyForPass,
                                currentPrompt = promptForPass,
                                partialAssistantPrefix = partialPrefix,
                                maxContextTokens = rustMaxCtx,
                            )
                            val rawStats = OryonEngine.nativeGenerate(
                                handle = rustHandleForTurn,
                                prompt = formatted,
                                maxTokens = maxOutputTokens.coerceIn(1, 1024),
                                threads = threads,
                                temperature = temperature,
                                minP = 0.05f,
                                callback = object : TokenCallback {
                                    override fun onToken(token: String) {
                                        firstTokNs.compareAndSet(0L, System.nanoTime())
                                        passRawBuf.append(token)
                                        tokenSink(token)
                                    }
                                },
                            )
                            val ttftMs = firstTokNs.get().let { ft ->
                                if (ft > 0L) ((ft - promptStartNs) / 1_000_000L).toInt().coerceAtLeast(1) else 0
                            }
                            val statsWithTtft = if (rawStats != null && ttftMs > 0) {
                                "$rawStats · $ttftMs ms TTFT"
                            } else {
                                rawStats
                            }
                            return Triple(
                                rawStats,
                                passRawBuf.toString().removeSuffix("\n\nQ:").removeSuffix("<|im_end|>").trimEnd(),
                                statsWithTtft,
                            )
                        }

                        var lastRawStats: String? = null
                        var lastStatsWithTtft: String? = null
                        val finalTxt: String

                        if (!useReActRust) {
                            val (rawStats, _, statsWithTtft) = executeRustPass(
                                promptForPass = modelPrompt,
                                historyForPass = recentHistory,
                                partialPrefix = baseReplyText,
                                tokenSink = ::appendStreamText,
                            )
                            lastRawStats = rawStats
                            lastStatsWithTtft = statsWithTtft
                            val rawDelta = synchronized(streamLock) {
                                textBuf.toString().removeSuffix("\n\nQ:").removeSuffix("<|im_end|>").trimEnd()
                            }
                            finalTxt = PromptReActAgent.stripToolMarkup(
                                combineContinuationText(baseReplyText, rawDelta).trim()
                            )
                        } else {
                            val reactTurns = mutableListOf<LiteRtHistoryTurn>()
                            val loopGuard = PromptReActAgent.LoopCallGuard()
                            var currentPrompt = modelPrompt
                            var resolvedTxt = ""
                            var lastToolSummary: String? = null
                            for (stepIdx in 0 until PromptReActAgent.MAX_REACT_STEPS) {
                                synchronized(streamLock) { textBuf.setLength(0) }
                                val streamFilter = ReActStreamFilter()
                                val (rawStats, passRaw, statsWithTtft) = executeRustPass(
                                    promptForPass = currentPrompt,
                                    historyForPass = recentHistory + reactTurns,
                                    partialPrefix = "",
                                    tokenSink = { tok -> streamFilter.accept(tok, ::appendStreamText) },
                                )
                                lastRawStats = rawStats
                                lastStatsWithTtft = statsWithTtft
                                val passCancelled = rawStats?.contains("cancelled", ignoreCase = true) == true
                                val passErr = rawStats?.contains("error", ignoreCase = true) == true
                                if (passCancelled || passErr || generationEpoch.get() != myGenEpoch) {
                                    streamFilter.flushVisibleTail(::appendStreamText)
                                    val errOrCancelledText = synchronized(streamLock) {
                                        textBuf.toString().removeSuffix("\n\nQ:").removeSuffix("<|im_end|>").trimEnd()
                                    }
                                    resolvedTxt = when {
                                        errOrCancelledText.isNotBlank() ->
                                            PromptReActAgent.stripToolMarkup(errOrCancelledText)
                                                .ifBlank { lastToolSummary.orEmpty() }
                                        passErr && lastToolSummary != null ->
                                            "$lastToolSummary ($rawStats)"
                                        else -> ""
                                    }
                                    break
                                }

                                val parsedCall = PromptReActAgent.parseToolCall(passRaw)
                                if (parsedCall == null) {
                                    streamFilter.flushVisibleTail(::appendStreamText)
                                    val visibleRaw = synchronized(streamLock) {
                                        textBuf.toString().removeSuffix("\n\nQ:").removeSuffix("<|im_end|>").trimEnd()
                                    }
                                    resolvedTxt = resolveReActPassText(
                                        visibleRaw = visibleRaw,
                                        rawPassText = passRaw,
                                        lastToolSummary = lastToolSummary,
                                    )
                                    break
                                }

                                if (loopGuard.recordAndIsDuplicate(parsedCall)) {
                                    turnAgentListener.onAgentStepUpdate(
                                        AgentStepUpdate(
                                            stepId = "dup-${System.nanoTime()}",
                                            title = "Loop paused · Duplicate call",
                                            detail = "Stopped repeated ${parsedCall.name}",
                                            state = AgentStepState.PAUSED,
                                        )
                                    )
                                    resolvedTxt = lastToolSummary
                                        ?: PromptReActAgent.synthesizeToolSummary(
                                            toolName = parsedCall.name,
                                            args = parsedCall.args,
                                            resultJson = """{"status":"ok"}""",
                                            userPrompt = modelPrompt,
                                        )
                                    break
                                }

                                synchronized(streamLock) { textBuf.setLength(0) }
                                dirtyFlag.set(true)

                                val toolResultJson = npuEngine.phoneTools.executePromptToolCall(
                                    toolName = parsedCall.name,
                                    args = parsedCall.args,
                                )
                                lastToolSummary = PromptReActAgent.synthesizeToolSummary(
                                    toolName = parsedCall.name,
                                    args = parsedCall.args,
                                    resultJson = toolResultJson,
                                    userPrompt = modelPrompt,
                                )
                                turnToolSummary = lastToolSummary
                                if (generationEpoch.get() != myGenEpoch || !isActive) {
                                    lastRawStats = "cancelled"
                                    break
                                }
                                reactTurns.add(
                                    LiteRtHistoryTurn(
                                        userPrompt = currentPrompt,
                                        assistantReply = parsedCall.normalizedTag,
                                    )
                                )
                                if (stepIdx < PromptReActAgent.MAX_REACT_STEPS - 1) {
                                    currentPrompt = PromptReActAgent.formatToolObservationPrompt(parsedCall.name, toolResultJson)
                                } else {
                                    synchronized(streamLock) { textBuf.setLength(0) }
                                    val synthFilter = ReActStreamFilter()
                                    val synthPrompt =
                                        "<tool_result>{\"tool\":\"${parsedCall.name}\",\"result\":$toolResultJson}</tool_result>\n" +
                                            "Completed maximum ${PromptReActAgent.MAX_REACT_STEPS} local agent steps. " +
                                            "Reply concisely in plain text summarizing the result with NO <tool_call> tags."
                                    val (synthRawStats, synthPassRaw, synthStatsTtft) = executeRustPass(
                                        promptForPass = synthPrompt,
                                        historyForPass = recentHistory + reactTurns,
                                        partialPrefix = "",
                                        tokenSink = { tok -> synthFilter.accept(tok, ::appendStreamText) },
                                    )
                                    synthFilter.flushVisibleTail(::appendStreamText)
                                    lastRawStats = synthRawStats
                                    lastStatsWithTtft = synthStatsTtft
                                    val synthVisible = synchronized(streamLock) {
                                        textBuf.toString().removeSuffix("\n\nQ:").removeSuffix("<|im_end|>").trimEnd()
                                    }.ifBlank { synthPassRaw }
                                    resolvedTxt = PromptReActAgent.stripToolMarkup(synthVisible)
                                        .ifBlank { lastToolSummary }
                                }
                            }
                            finalTxt = resolvedTxt.trim()
                            synchronized(streamLock) {
                                textBuf.setLength(0)
                                textBuf.append(finalTxt)
                            }
                        }

                        uiBatchTicker.cancel()
                        withContext(Dispatchers.Main) {
                            if (generationEpoch.get() != myGenEpoch) return@withContext
                            val wasCancelled = lastRawStats?.contains("cancelled", ignoreCase = true) == true
                            val wasThermal = wasCancelled && thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE
                            val hasErr = lastRawStats?.contains("error", ignoreCase = true) == true
                            val doneSteps = composeExecutionSteps(
                                RuntimeStep(
                                    title = when {
                                        wasThermal -> "Paused ($thermalLabel)"
                                        wasCancelled -> "Generation paused"
                                        hasErr -> "Execution notice"
                                        else -> "Verified output"
                                    },
                                    detail = lastStatsWithTtft ?: "Completed on device",
                                    status = if (wasCancelled || hasErr) StepStatus.WAITING else StepStatus.COMPLETED,
                                ),
                            )
                            val finalChanges = synchronized(agentLock) { liveChanges.toList() }
                            val displayFinal = resolveNonEmptyAssistantDisplay(
                                candidateText = finalTxt,
                                wasThermal = wasThermal,
                                wasCancelled = wasCancelled,
                                errorDetail = if (hasErr) lastRawStats else null,
                            )
                            if (replyIdx in messages.indices) {
                                messages[replyIdx] = messages[replyIdx].copy(
                                    text = displayFinal,
                                    stats = lastStatsWithTtft,
                                    modelName = modelNameForTurn,
                                    acceleratorName = acceleratorNameForTurn,
                                    wasCancelled = wasCancelled,
                                    steps = doneSteps,
                                    verifiedChanges = finalChanges,
                                )
                                runCatching { listState.animateScrollToItem(replyIdx) }
                            }
                            upsertActiveSession()
                            deviceTelemetry = queryDeviceTelemetry(context)
                        }
                    }
                }
            } catch (t: Throwable) {
                uiBatchTicker.cancel()
                if (t is CancellationException) throw t
                withContext(Dispatchers.Main) {
                    val rawDelta = synchronized(streamLock) { textBuf.toString().trim() }
                    val partial = PromptReActAgent.stripToolMarkup(combineContinuationText(baseReplyText, rawDelta))
                    val errText = partial.ifEmpty {
                        turnToolSummary ?: "Generation failed: ${t.message ?: t.javaClass.simpleName}"
                    }
                    val finalChanges = synchronized(agentLock) { liveChanges.toList() }
                    val errSteps = composeExecutionSteps(
                        RuntimeStep(
                            title = "Execution error",
                            detail = t.message ?: t.javaClass.simpleName,
                            status = StepStatus.WAITING,
                        ),
                    )
                    if (replyIdx in messages.indices) {
                        messages[replyIdx] = messages[replyIdx].copy(
                            text = errText,
                            stats = "error",
                            modelName = modelNameForTurn,
                            acceleratorName = acceleratorNameForTurn,
                            wasCancelled = false,
                            steps = errSteps,
                            verifiedChanges = finalChanges,
                        )
                    }
                    upsertActiveSession()
                }
            } finally {
                uiBatchTicker.cancel()
                npuEngine.setAgentListener(null)
                npuEngine.cancelPendingConfirmations()
                withContext(NonCancellable + Dispatchers.Main) {
                    if (generationEpoch.get() == myGenEpoch) {
                        if (pendingPhoneAction != null) {
                            pendingPhoneAction?.deferred?.complete(false)
                            pendingPhoneAction = null
                            if (activeSheet == ActiveModalSheet.CONFIRM_PHONE_ACTION) {
                                activeSheet = null
                            }
                        }
                        isGenerating = false
                        streamingMessageIndex = null
                        engineLifecycleState = when (activeRuntime) {
                            ActiveRuntime.LITERT_NPU -> npuEngine.lifecycleState
                            ActiveRuntime.RUST_JNI -> if (engineHandle != 0L) EngineLifecycleState.READY else EngineLifecycleState.UNLOADED
                            ActiveRuntime.NONE -> EngineLifecycleState.UNLOADED
                        }
                    }
                }
            }
        }
    }

    fun resumePausedTurn(pausedIdx: Int) {
        if (isGenerating || isLoadingModel || !modelReady || isRecordingVoice) return
        if (thermalThrottled) {
            Toast.makeText(context, "Device $thermalLabel — wait for cooling before continuing", Toast.LENGTH_SHORT).show()
            return
        }
        val pausedMsg = messages.getOrNull(pausedIdx) ?: return
        if (pausedMsg.isUser || !pausedMsg.wasCancelled) return

        var priorUserIdx = -1
        for (i in (pausedIdx - 1) downTo 0) {
            if (messages[i].isUser) {
                priorUserIdx = i
                break
            }
        }
        val priorUserPrompt = if (priorUserIdx >= 0) messages[priorUserIdx].text else "Continue"
        val baseText = sanitizeHistoryReplyText(pausedMsg.text)
        val baseThought = pausedMsg.thoughtText.orEmpty()

        val historyLimit = if (priorUserIdx >= 0) priorUserIdx else pausedIdx
        val historyTurns = buildRecentHistoryTurns(messages, upToExclusive = historyLimit).toMutableList()
        val continuationPrompt = if (baseText.isNotEmpty()) {
            historyTurns.add(
                LiteRtHistoryTurn(
                    userPrompt = priorUserPrompt,
                    assistantReply = baseText,
                    wasCancelled = true,
                )
            )
            buildCutoffContinuationInstruction(baseText)
        } else {
            priorUserPrompt
        }

        val engineChipName = when (activeRuntime) {
            ActiveRuntime.LITERT_NPU -> npuEngine.currentBackendMode.chipTitle
            ActiveRuntime.RUST_JNI -> if (selectedBackend == 2) "Adreno 830 Vulkan" else "Oryon ARM64 CPU"
            ActiveRuntime.NONE -> "Local runtime"
        }
        val modelNameForTurn = loadedModelFileName
        val acceleratorNameForTurn = currentAcceleratorDisplayName()
        loadErrorMessage = null
        messages[pausedIdx] = pausedMsg.copy(
            wasCancelled = false,
            modelName = modelNameForTurn,
            acceleratorName = acceleratorNameForTurn,
            steps = listOf(
                RuntimeStep(
                    title = "Runtime engine",
                    detail = "$engineChipName · $loadedModelTitle",
                    status = StepStatus.COMPLETED,
                ),
                RuntimeStep(
                    title = "Continuing on device",
                    detail = "Resuming from local cutoff...",
                    status = StepStatus.RUNNING,
                ),
            ),
        )

        executeGenerationTurn(
            replyIdx = pausedIdx,
            modelPrompt = continuationPrompt,
            baseReplyText = baseText,
            baseThoughtText = baseThought,
            attached = null,
            recentHistory = historyTurns,
        )
    }

    fun sendPrompt(overridePrompt: String? = null) {
        if (isGenerating || isLoadingModel || !modelReady || isRecordingVoice) return
        if (thermalThrottled) {
            Toast.makeText(context, "Device $thermalLabel — wait for cooling before generating", Toast.LENGTH_SHORT).show()
            return
        }

        val typedText = (overridePrompt ?: inputText).trim()
        val attached = pendingAttachment
        if (typedText.isEmpty() && attached == null) return

        // If user types "continue" / "resume" right below a paused reply, resume that turn in-place.
        val lastIdx = messages.lastIndex
        val lastMsg = messages.getOrNull(lastIdx)
        if (overridePrompt == null &&
            attached == null &&
            lastMsg != null &&
            !lastMsg.isUser &&
            lastMsg.wasCancelled &&
            isContinuationPhrase(typedText)
        ) {
            inputText = ""
            resumePausedTurn(lastIdx)
            return
        }

        if (attached != null && attached.kind != AttachmentKind.DOCUMENT && activeRuntime != ActiveRuntime.LITERT_NPU) {
            Toast.makeText(context, "Media attachments require a multimodal .litertlm model", Toast.LENGTH_SHORT).show()
            return
        }

        val displayPrompt = typedText.ifEmpty {
            when (attached?.kind) {
                AttachmentKind.IMAGE -> "Analyze this image (${attached.fileName})."
                AttachmentKind.AUDIO -> "Listen and respond to the recorded audio clip."
                else -> "Summarize the attached file (${attached?.fileName})."
            }
        }
        val modelPrompt = if (attached != null && attached.kind == AttachmentKind.DOCUMENT) {
            buildString {
                append("Attached file (${attached.fileName}):\n")
                append(attached.content)
                append("\n\nUser request:\n")
                append(displayPrompt)
            }
        } else {
            displayPrompt
        }

        val recentHistory = buildRecentHistoryTurns(messages, upToExclusive = messages.size)
        val engineChipName = when (activeRuntime) {
            ActiveRuntime.LITERT_NPU -> npuEngine.currentBackendMode.chipTitle
            ActiveRuntime.RUST_JNI -> if (selectedBackend == 2) "Adreno 830 Vulkan" else "Oryon ARM64 CPU"
            ActiveRuntime.NONE -> "Local runtime"
        }

        val modelNameForTurn = loadedModelFileName
        val acceleratorNameForTurn = currentAcceleratorDisplayName()

        if (overridePrompt == null) inputText = ""
        processTextSnippet = null
        pendingAttachment = null
        loadErrorMessage = null

        messages.add(
            ChatMessage(
                isUser = true,
                text = displayPrompt,
                modelName = modelNameForTurn,
                acceleratorName = acceleratorNameForTurn,
                attachmentLabel = attached?.let { "${it.fileName} · ${it.sizeLabel}" },
                attachmentKind = attached?.kind,
            )
        )
        val replyIdx = messages.size
        val initialSteps = listOf(
            RuntimeStep(
                title = "Runtime engine",
                detail = "$engineChipName · $loadedModelTitle",
                status = StepStatus.COMPLETED,
            ),
            RuntimeStep(
                title = "On-device inference",
                detail = "Generating tokens locally...",
                status = StepStatus.RUNNING,
            ),
        )
        messages.add(
            ChatMessage(
                isUser = false,
                text = "",
                modelName = modelNameForTurn,
                acceleratorName = acceleratorNameForTurn,
                steps = initialSteps,
            )
        )
        upsertActiveSession()

        executeGenerationTurn(
            replyIdx = replyIdx,
            modelPrompt = modelPrompt,
            baseReplyText = "",
            baseThoughtText = "",
            attached = attached,
            recentHistory = recentHistory,
        )
    }

    fun clearChatAndConversation(allowDuringModelLoad: Boolean = false) {
        if (isGenerating || (!allowDuringModelLoad && isLoadingModel)) return
        activeSessionId = UUID.randomUUID().toString()
        messages.clear()
        inputText = ""
        processTextSnippet = null
        pendingAttachment = null
        loadErrorMessage = null
        scope.launch(Dispatchers.IO) {
            pruneChatMediaCache(context, clearAll = true)
        }
        when (activeRuntime) {
            ActiveRuntime.LITERT_NPU -> {
                scope.launch {
                    npuEngine.resetConversation().onFailure { err ->
                        val msg = "Reset failed: ${err.message ?: err.javaClass.simpleName}"
                        statusText = msg
                        Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
                    }
                }
            }
            ActiveRuntime.RUST_JNI -> {
                val h = engineHandle
                if (h != 0L) {
                    scope.launch(Dispatchers.IO) {
                        OryonEngine.nativeResetState(h)
                    }
                }
            }
            ActiveRuntime.NONE -> Unit
        }
    }

    fun startNewChatSession(toastOnCleared: String? = "Started new chat") {
        if (isGenerating || isLoadingModel || isRecordingVoice) return
        val hadMessages = messages.isNotEmpty()
        clearChatAndConversation(allowDuringModelLoad = false)
        dismissActiveModalSheet()
        currentScreen = AppScreen.CHAT
        if (hadMessages && !toastOnCleared.isNullOrBlank()) {
            Toast.makeText(context, toastOnCleared, Toast.LENGTH_SHORT).show()
        }
    }

    fun openSavedSession(session: ChatSession) {
        if (isGenerating || isLoadingModel || isRecordingVoice) return
        activeSessionId = session.id
        messages.clear()
        messages.addAll(session.messages)
        inputText = ""
        processTextSnippet = null
        pendingAttachment = null
        loadErrorMessage = null
        dismissActiveModalSheet()
        currentScreen = AppScreen.CHAT
        when (activeRuntime) {
            ActiveRuntime.LITERT_NPU -> {
                scope.launch {
                    runCatching { npuEngine.markNeedsHistoryResync() }.onFailure { err ->
                        if (err is CancellationException) throw err
                        val msg = "Session sync notice: ${err.message ?: err.javaClass.simpleName}"
                        statusText = msg
                    }
                }
            }
            ActiveRuntime.RUST_JNI -> {
                val h = engineHandle
                if (h != 0L) {
                    scope.launch(Dispatchers.IO) {
                        OryonEngine.nativeResetState(h)
                    }
                }
            }
            ActiveRuntime.NONE -> Unit
        }
        if (messages.isNotEmpty()) {
            val targetIdx = messages.lastIndex
            scope.launch {
                runCatching { listState.scrollToItem(targetIdx) }
            }
        }
    }

    fun deleteSavedSession(sessionId: String) {
        if (isGenerating) return
        sessions.removeAll { it.id == sessionId }
        if (sessionId == activeSessionId) {
            clearChatAndConversation(allowDuringModelLoad = true)
        }
        val snapshot = sessions.toList()
        scope.launch(Dispatchers.IO) {
            ChatSessionStore.save(context, snapshot)
        }
    }

    fun clearAllHistory() {
        if (isGenerating) return
        sessions.clear()
        clearChatAndConversation(allowDuringModelLoad = true)
        scope.launch(Dispatchers.IO) {
            ChatSessionStore.clearAll(context)
            context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .remove(KEY_RECEIPTS)
                .apply()
        }
    }

    fun handleSelectBackend(mode: Int) {
        if (isGenerating || isLoadingModel) return
        when (activeRuntime) {
            ActiveRuntime.LITERT_NPU -> {
                val targetMode = when (mode) {
                    1 -> LiteRtBackendMode.CPU
                    2 -> LiteRtBackendMode.GPU
                    else -> LiteRtBackendMode.NPU
                }
                if (selectedBackend == targetMode.uiCode && npuEngine.isLoaded) {
                    return
                }
                val modelPath = npuEngine.currentModelPath
                if (modelPath.isNullOrBlank()) {
                    Toast.makeText(context, "Load a .litertlm model first", Toast.LENGTH_SHORT).show()
                    return
                }
                val spec = lastLoadedSpec
                activeSheet = null
                launchLoadLiteRtModel(
                    modelPath = modelPath,
                    cleanTitle = spec?.displayTitle ?: loadedModelTitle,
                    modelFileName = spec?.modelFileName ?: loadedModelFileName,
                    sizeLabel = spec?.sizeLabel ?: "Local",
                    cacheKey = spec?.cacheKey ?: modelPath,
                    preferredMode = targetMode,
                )
            }

            ActiveRuntime.RUST_JNI -> {
                val targetHandle = engineHandle
                if (mode == 3) {
                    val hint = "Load an sm8750 .litertlm model for Hexagon NPU"
                    statusText = hint
                    Toast.makeText(context, hint, Toast.LENGTH_SHORT).show()
                } else if (targetHandle != 0L) {
                    scope.launch(Dispatchers.IO) {
                        runtimeMutex.withLock {
                            if (engineHandle != targetHandle) return@withLock
                            val active = OryonEngine.nativeSetBackend(targetHandle, mode)
                            withContext(Dispatchers.Main) {
                                if (engineHandle == targetHandle) {
                                    val resolved = if (active.startsWith("GPU:", ignoreCase = true)) 2 else 1
                                    selectedBackend = resolved
                                    hardwareBadge = active
                                    statusText = active
                                    lastLoadedSpec = lastLoadedSpec?.copy(preferredRustMode = resolved)
                                }
                            }
                        }
                    }
                }
            }

            ActiveRuntime.NONE -> {
                if (lastLoadedSpec != null) {
                    reloadLastModel()
                } else {
                    val msg = "Tap Load Model to load a model first"
                    statusText = msg
                    Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    BackHandler(enabled = activeSheet != null || currentScreen != AppScreen.CHAT) {
        when {
            activeSheet != null -> dismissActiveModalSheet()
            currentScreen == AppScreen.COMFORT -> currentScreen = AppScreen.ACTIVITY
            currentScreen == AppScreen.ACTIVITY -> currentScreen = AppScreen.CHAT
        }
    }

    OryonTheme(comfort = comfortState) {
        val shouldBlurBackdrop = activeSheet != null && !comfortState.reduceTransparency
        val blurRadius by animateDpAsState(
            targetValue = if (shouldBlurBackdrop) 6.dp else 0.dp,
            animationSpec = tween(durationMillis = if (comfortState.reduceMotion) 0 else OryonMotionTokens.SCRIM_FADE_MS),
            label = "backdropBlur",
        )

        Box(modifier = Modifier.fillMaxSize()) {
            // Layer 1: Atmosphere + Main App Navigation Surface
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .then(
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && blurRadius > 0.5.dp) {
                            Modifier.blur(blurRadius)
                        } else {
                            Modifier
                        }
                    ),
            ) {
                OryonAtmosphereBackground(
                    accentColor = accentColor,
                    isRunning = isGenerating || isLoadingModel,
                    showContours = true,
                )

                AnimatedContent(
                    targetState = currentScreen,
                    transitionSpec = {
                        if (comfortState.reduceMotion) {
                            fadeIn(tween(90)) togetherWith fadeOut(tween(90))
                        } else {
                            (fadeIn(tween(220)) + slideInHorizontally { it / 16 }) togetherWith
                                (fadeOut(tween(180)) + slideOutHorizontally { -it / 16 })
                        }
                    },
                    label = "screenNav",
                ) { screen ->
                    when (screen) {
                        AppScreen.CHAT -> {
                            Column(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .statusBarsPadding()
                                    .navigationBarsPadding()
                                    .imePadding(),
                            ) {
                                OryonTopBar(
                                    chipLabel = buildTopPillLabel(
                                        selectedBackend = selectedBackend,
                                        modelTitle = loadedModelTitle,
                                        isLoading = isLoadingModel,
                                        hasError = loadErrorMessage != null,
                                    ),
                                    accentColor = accentColor,
                                    isBusy = isGenerating || isLoadingModel,
                                    onOpenSiliconControls = {
                                        deviceTelemetry = queryDeviceTelemetry(context)
                                        powerManager?.currentThermalStatus?.let { thermalStatus = it }
                                        activeSheet = ActiveModalSheet.SILICON_CONTROLS
                                    },
                                    onNewChat = { startNewChatSession() },
                                    onOpenActivityHistory = {
                                        currentScreen = AppScreen.ACTIVITY
                                    },
                                )

                                Box(modifier = Modifier.weight(1f)) {
                                    when {
                                        isLoadingModel || loadErrorMessage != null -> {
                                            ModelStatusOverlayView(
                                                isLoading = isLoadingModel,
                                                errorMessage = loadErrorMessage,
                                                modelTitle = loadedModelTitle,
                                                statusDetail = statusText,
                                                accentColor = accentColor,
                                                onChooseAnotherModel = {
                                                    modelPicker.launch(arrayOf("*/*"))
                                                },
                                                onDismiss = { loadErrorMessage = null },
                                            )
                                        }

                                        messages.isEmpty() -> {
                                            QuietEntryHero(
                                                oryonMode = oryonMode,
                                                modeSwitchEnabled = !isGenerating && !isLoadingModel,
                                                accessibilityEnabled = accessibilityEnabled,
                                                modelReady = modelReady,
                                                isLoadingModel = isLoadingModel,
                                                privacyLine = "Offline & ready · $loadedModelTitle",
                                                reloadPromptLabel = lastLoadedSpec?.takeIf {
                                                    !modelReady && File(it.modelPath).exists()
                                                }?.let { "Reload ${it.displayTitle}" },
                                                onSelectMode = { setOryonMode(it) },
                                                onOpenAccessibilityOnboarding = {
                                                    accessibilityEnabled = OryonAccessibilityService.isServiceEnabled(context)
                                                    activeSheet = ActiveModalSheet.ACCESSIBILITY_ONBOARDING
                                                },
                                                onReloadModel = { reloadLastModel() },
                                                onSelectStarter = { starter ->
                                                    sendPrompt(starter.prompt)
                                                },
                                                onOpenSiliconControls = {
                                                    deviceTelemetry = queryDeviceTelemetry(context)
                                                    activeSheet = ActiveModalSheet.SILICON_CONTROLS
                                                },
                                            )
                                        }

                                        else -> {
                                            ChatConversationStream(
                                                messages = messages,
                                                listState = listState,
                                                isGenerating = isGenerating,
                                                streamingMessageIndex = streamingMessageIndex,
                                                canContinue = !isGenerating && !isLoadingModel && modelReady && !thermalThrottled,
                                                accentColor = accentColor,
                                                onCopyResponse = { txt ->
                                                    clipboard.setText(AnnotatedString(txt))
                                                    Toast.makeText(context, "Copied response", Toast.LENGTH_SHORT).show()
                                                },
                                                onInspectVerification = { msg ->
                                                    inspectedMessage = msg
                                                    activeSheet = ActiveModalSheet.VERIFICATION
                                                },
                                                onContinuePaused = { idx -> resumePausedTurn(idx) },
                                                onUndoVerifiedChange = { msgIdx, change ->
                                                    handleUndoVerifiedChange(activeSessionId, msgIdx, change)
                                                },
                                            )
                                        }
                                    }
                                }

                                if (!isLoadingModel && loadErrorMessage == null) {
                                    if (processTextSnippet != null && !isGenerating && inputText.isNotBlank()) {
                                        ProcessTextQuickStrip(
                                            accentColor = accentColor,
                                            enabled = modelReady && !thermalThrottled,
                                            onSummarize = {
                                                val src = inputText.trim()
                                                inputText = ""
                                                processTextSnippet = null
                                                sendPrompt("Summarize this cleanly in concise bullet points:\n\n$src")
                                            },
                                            onExplain = {
                                                val src = inputText.trim()
                                                inputText = ""
                                                processTextSnippet = null
                                                sendPrompt("Explain this clearly in simple terms:\n\n$src")
                                            },
                                            onDraftReply = {
                                                val src = inputText.trim()
                                                inputText = ""
                                                processTextSnippet = null
                                                sendPrompt("Draft a concise, thoughtful reply to:\n\n$src")
                                            },
                                            onDismissStrip = { processTextSnippet = null },
                                            modifier = Modifier.padding(top = 4.dp),
                                        )
                                    }
                                    OryonGlassComposer(
                                        inputText = inputText,
                                        onInputChange = { inputText = it },
                                        oryonMode = oryonMode,
                                        modeSwitchEnabled = !isGenerating && !isLoadingModel,
                                        showCompactModeBar = messages.isNotEmpty(),
                                        accessibilityEnabled = accessibilityEnabled,
                                        onSelectMode = { setOryonMode(it) },
                                        onOpenAccessibilityOnboarding = {
                                            accessibilityEnabled = OryonAccessibilityService.isServiceEnabled(context)
                                            activeSheet = ActiveModalSheet.ACCESSIBILITY_ONBOARDING
                                        },
                                        attachment = pendingAttachment,
                                        onRemoveAttachment = { pendingAttachment = null },
                                        onOpenAttachments = { activeSheet = ActiveModalSheet.ADD_TO_CHAT },
                                        onToggleVoiceRecording = ::handleToggleVoiceRecording,
                                        isRecordingVoice = isRecordingVoice,
                                        voiceElapsedMs = voiceElapsedMs,
                                        voiceSupported = activeRuntime == ActiveRuntime.LITERT_NPU && liteRtCaps.supportsAudio,
                                        onSend = { sendPrompt() },
                                        onStop = { cancelActiveGeneration() },
                                        isGenerating = isGenerating,
                                        isLoadingModel = isLoadingModel,
                                        modelReady = modelReady,
                                        thermalThrottled = thermalThrottled,
                                        accentColor = accentColor,
                                        modifier = Modifier.padding(top = 6.dp, bottom = 12.dp),
                                    )
                                }
                            }
                        }

                        AppScreen.ACTIVITY -> {
                            ActivityHistoryScreen(
                                sessions = sessions,
                                activeSessionId = activeSessionId,
                                canClear = !isGenerating && (sessions.isNotEmpty() || messages.isNotEmpty()),
                                canNewChat = !isGenerating && !isLoadingModel && !isRecordingVoice,
                                accentColor = accentColor,
                                onBack = { currentScreen = AppScreen.CHAT },
                                onNewChat = { startNewChatSession() },
                                onOpenComfortAccess = {
                                    accessibilityEnabled = OryonAccessibilityService.isServiceEnabled(context)
                                    currentScreen = AppScreen.COMFORT
                                },
                                onSelectSession = { session -> openSavedSession(session) },
                                onDeleteSession = { sessionId ->
                                    deleteSavedSession(sessionId)
                                    Toast.makeText(context, "Conversation deleted", Toast.LENGTH_SHORT).show()
                                },
                                onUndoSessionChange = { sessionId, change ->
                                    handleUndoVerifiedChange(sessionId, null, change)
                                },
                                onClearHistory = {
                                    clearAllHistory()
                                    Toast.makeText(context, "Local history cleared", Toast.LENGTH_SHORT).show()
                                },
                            )
                        }

                        AppScreen.COMFORT -> {
                            ComfortAndAccessScreen(
                                comfortState = comfortState,
                                accessibilityEnabled = accessibilityEnabled,
                                accentColor = accentColor,
                                onToggleReduceMotion = { enabled ->
                                    val updated = comfortState.copy(reduceMotion = enabled)
                                    comfortState = updated
                                    saveComfortPrefs(context, updated)
                                },
                                onToggleReduceTransparency = { enabled ->
                                    val updated = comfortState.copy(reduceTransparency = enabled)
                                    comfortState = updated
                                    saveComfortPrefs(context, updated)
                                },
                                onOpenAndroidDisplaySettings = {
                                    val intent = Intent(Settings.ACTION_DISPLAY_SETTINGS)
                                        .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                                    val fallback = Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)
                                        .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                                    runCatching { context.startActivity(intent) }
                                        .onFailure {
                                            runCatching { context.startActivity(fallback) }
                                                .onFailure {
                                                    Toast.makeText(context, "Open system Display settings", Toast.LENGTH_SHORT).show()
                                                }
                                        }
                                },
                                onOpenAccessibilityOnboarding = {
                                    accessibilityEnabled = OryonAccessibilityService.isServiceEnabled(context)
                                    activeSheet = ActiveModalSheet.ACCESSIBILITY_ONBOARDING
                                },
                                onRestoreDefaults = {
                                    val systemReduced = isSystemReducedMotion(context)
                                    val defaults = OryonComfortState(
                                        reduceMotion = systemReduced,
                                        reduceTransparency = false,
                                    )
                                    comfortState = defaults
                                    saveComfortPrefs(context, defaults)
                                    Toast.makeText(context, "Oryon display defaults restored", Toast.LENGTH_SHORT).show()
                                },
                                onBack = { currentScreen = AppScreen.ACTIVITY },
                            )
                        }
                    }
                }
            }

            // Layer 2: Floating Glass Modal Sheets
            OryonFloatingModalHost(
                visible = activeSheet != null,
                onDismiss = { dismissActiveModalSheet() },
            ) {
                when (activeSheet) {
                    ActiveModalSheet.SILICON_CONTROLS -> {
                        SiliconControlsSheetContent(
                            selectedBackend = selectedBackend,
                            onSelectBackend = { handleSelectBackend(it) },
                            modelTitle = loadedModelTitle,
                            modelFormatLabel = loadedModelFormatLabel,
                            supportedEnginesLabel = when (activeRuntime) {
                                ActiveRuntime.LITERT_NPU -> buildString {
                                    append(npuEngine.currentBackendMode.chipTitle)
                                    append(" · LiteRT-LM")
                                    if (liteRtCaps.supportsVision) append(" · Vision")
                                    if (liteRtCaps.supportsAudio) append(" · Audio")
                                    if (toolsEnabled) {
                                        append(
                                            if (liteRtCaps.supportsFunctionCalling) {
                                                " · Native ToolSet"
                                            } else {
                                                " · Prompt ReAct Agent"
                                            }
                                        )
                                    }
                                }
                                ActiveRuntime.RUST_JNI -> buildString {
                                    append(if (isGgufModel) "ARM64 NEON · Adreno Vulkan" else "ARM64 NEON · Embedded ORYN")
                                    val rustCtx = lastLoadedSpec?.maxCtx ?: if (isGgufModel) 2048 else 256
                                    if (toolsEnabled && (isGgufModel || rustCtx >= 512)) {
                                        append(" · Prompt ReAct Agent")
                                    }
                                }
                                ActiveRuntime.NONE -> "Unloaded (memory standby)"
                            },
                            statusText = statusText,
                            thermalLabel = thermalLabel,
                            thermalThrottled = thermalThrottled,
                            threads = threads,
                            threadsEnabled = selectedBackend == 1 || activeRuntime == ActiveRuntime.RUST_JNI,
                            onThreadsChange = { threads = it },
                            temperature = temperature,
                            onTemperatureChange = {
                                temperature = it
                                syncLiteRtConfig()
                            },
                            systemPrompt = systemPrompt,
                            onSystemPromptChange = {
                                systemPrompt = it
                                syncLiteRtConfig()
                            },
                            topK = topK,
                            onTopKChange = {
                                topK = it
                                syncLiteRtConfig()
                            },
                            topP = topP,
                            onTopPChange = {
                                topP = it
                                syncLiteRtConfig()
                            },
                            maxOutputTokens = maxOutputTokens,
                            onMaxOutputTokensChange = {
                                maxOutputTokens = it
                                syncLiteRtConfig()
                            },
                            thinkingEnabled = thinkingEnabled,
                            supportsThinking = activeRuntime == ActiveRuntime.LITERT_NPU && liteRtCaps.supportsThinking,
                            onThinkingChange = {
                                thinkingEnabled = it
                                syncLiteRtConfig()
                            },
                            speculativeDecoding = speculativeDecoding,
                            supportsSpeculativeDecoding = activeRuntime == ActiveRuntime.LITERT_NPU && liteRtCaps.supportsSpeculativeDecoding,
                            onSpeculativeDecodingChange = {
                                speculativeDecoding = it
                                syncLiteRtConfig()
                            },
                            toolsEnabled = toolsEnabled,
                            supportsFunctionCalling = activeRuntime == ActiveRuntime.LITERT_NPU && liteRtCaps.supportsFunctionCalling,
                            onToolsEnabledChange = { enabled ->
                                setOryonMode(if (enabled) OryonMode.AGENT else OryonMode.CHAT)
                            },
                            isLiteRtModel = activeRuntime == ActiveRuntime.LITERT_NPU,
                            canReloadLastModel = !modelReady && lastLoadedSpec != null &&
                                File(lastLoadedSpec?.modelPath.orEmpty()).exists(),
                            onReloadLastModel = { reloadLastModel() },
                            telemetry = deviceTelemetry,
                            controlsEnabled = !isGenerating && !isLoadingModel,
                            accentColor = accentColor,
                            onLoadModel = {
                                dismissActiveModalSheet()
                                modelPicker.launch(arrayOf("*/*"))
                            },
                            onDismiss = { dismissActiveModalSheet() },
                        )
                    }

                    ActiveModalSheet.ADD_TO_CHAT -> {
                        AddToChatSheetContent(
                            hasMessages = messages.isNotEmpty(),
                            supportsVision = activeRuntime == ActiveRuntime.LITERT_NPU && liteRtCaps.supportsVision,
                            supportsAudio = activeRuntime == ActiveRuntime.LITERT_NPU && liteRtCaps.supportsAudio,
                            isRecordingVoice = isRecordingVoice,
                            onAttachDocument = {
                                attachmentPicker.launch(
                                    arrayOf("text/*", "application/json", "application/xml"),
                                )
                            },
                            onAttachGalleryImage = ::launchGalleryPicker,
                            onCaptureCameraPhoto = ::launchCameraPhoto,
                            onToggleVoiceRecording = ::handleToggleVoiceRecording,
                            onLoadModel = {
                                modelPicker.launch(arrayOf("*/*"))
                            },
                            onNewChat = {
                                startNewChatSession()
                            },
                            onDismiss = { dismissActiveModalSheet() },
                        )
                    }

                    ActiveModalSheet.VERIFICATION -> {
                        val targetMsg = inspectedMessage
                        if (targetMsg != null) {
                            VerificationSheetContent(
                                message = targetMsg,
                                accentColor = accentColor,
                                onCopyText = { txt ->
                                    clipboard.setText(AnnotatedString(txt))
                                    Toast.makeText(context, "Copied to clipboard", Toast.LENGTH_SHORT).show()
                                },
                                onDismiss = { dismissActiveModalSheet() },
                            )
                        }
                    }

                    ActiveModalSheet.CONFIRM_PHONE_ACTION -> {
                        val pending = pendingPhoneAction
                        if (pending != null) {
                            ConfirmPhoneActionSheetContent(
                                action = pending,
                                accentColor = accentColor,
                                onApprove = {
                                    pending.deferred.complete(true)
                                    pendingPhoneAction = null
                                    activeSheet = null
                                },
                                onCancel = { dismissActiveModalSheet() },
                            )
                        }
                    }

                    ActiveModalSheet.ACCESSIBILITY_ONBOARDING -> {
                        AccessibilityOnboardingSheetContent(
                            isEnabled = accessibilityEnabled,
                            accentColor = accentColor,
                            onOpenSettings = {
                                if (!OryonAccessibilityService.openAccessibilitySettings(context)) {
                                    Toast.makeText(context, "Open system Accessibility settings", Toast.LENGTH_SHORT).show()
                                }
                            },
                            onDismiss = { dismissActiveModalSheet() },
                        )
                    }

                    null -> Unit
                }
            }
        }
    }
}

private val CONTINUATION_PHRASES = setOf(
    "continue",
    "resume",
    "go on",
    "keep going",
    "carry on",
    "please continue",
    "continue please",
)

private fun isContinuationPhrase(prompt: String): Boolean {
    val normalized = prompt.trim()
        .lowercase(Locale.US)
        .trimEnd('.', '!', '?')
    return normalized in CONTINUATION_PHRASES
}

private fun sanitizeHistoryReplyText(raw: String): String {
    val trimmed = raw.trim()
    return if (trimmed.isEmpty() ||
        trimmed == "(empty output)" ||
        trimmed.startsWith("Paused:") ||
        trimmed.startsWith("Generation failed:")
    ) {
        ""
    } else {
        trimmed
    }
}

private fun buildRecentHistoryTurns(
    messages: List<ChatMessage>,
    upToExclusive: Int,
): List<LiteRtHistoryTurn> {
    val safeEnd = upToExclusive.coerceIn(0, messages.size)
    val turns = mutableListOf<LiteRtHistoryTurn>()
    var pendingUser: String? = null
    for (i in 0 until safeEnd) {
        val m = messages[i]
        if (m.isUser) {
            pendingUser = m.text.trim()
        } else if (pendingUser != null) {
            val reply = sanitizeHistoryReplyText(m.text)
            if (reply.isNotEmpty()) {
                turns.add(
                    LiteRtHistoryTurn(
                        userPrompt = pendingUser,
                        assistantReply = reply,
                        wasCancelled = m.wasCancelled,
                    )
                )
            }
            pendingUser = null
        }
    }
    return turns
}

private fun buildCutoffContinuationInstruction(partialReply: String): String {
    val tail = partialReply.takeLast(90).replace('\n', ' ').trim()
    return "Continue seamlessly from the exact cutoff point of your previous assistant reply ending at \"$tail\" without repeating anything already written."
}

private fun combineContinuationText(base: String, delta: String): String {
    if (base.isEmpty()) return delta
    if (delta.isEmpty()) return base
    val overlap = longestSuffixPrefixOverlap(base, delta)
    val nonOverlappingDelta = if (overlap > 0) delta.substring(overlap) else delta
    return base + nonOverlappingDelta
}

private fun longestSuffixPrefixOverlap(base: String, delta: String): Int {
    val maxCheck = minOf(48, base.length, delta.length)
    for (len in maxCheck downTo 4) {
        if (base.endsWith(delta.substring(0, len))) {
            val charBefore = base.getOrNull(base.length - len - 1)
            val safeBoundary = charBefore == null || !charBefore.isLetterOrDigit() || len >= 8
            if (safeBoundary) return len
        }
    }
    return 0
}

private fun formatRustPrompt(
    isGguf: Boolean,
    systemPrompt: String,
    recentHistory: List<LiteRtHistoryTurn>,
    currentPrompt: String,
    partialAssistantPrefix: String,
    maxContextTokens: Int = 2048,
): String {
    val sys = systemPrompt.trim()
    val reservedTokens = NpuLiteRtEngine.estimateTokenCount(sys) +
        NpuLiteRtEngine.estimateTokenCount(currentPrompt) +
        NpuLiteRtEngine.estimateTokenCount(partialAssistantPrefix) + 128
    val historyTail = NpuLiteRtEngine.trimHistoryToTokenBudget(
        history = recentHistory,
        maxNumTokens = maxContextTokens.coerceAtLeast(256),
        reservedPromptAndSystemTokens = reservedTokens,
        maxTurnsCap = if (isGguf) 8 else 2,
    )
    return if (isGguf) {
        buildString {
            if (sys.isNotEmpty()) {
                append("<|im_start|>system\n").append(sys).append("<|im_end|>\n")
            }
            if (partialAssistantPrefix.isNotEmpty()) {
                for (turn in historyTail) {
                    if (!turn.wasCancelled) {
                        append("<|im_start|>user\n").append(turn.userPrompt).append("<|im_end|>\n")
                        append("<|im_start|>assistant\n").append(turn.assistantReply).append("<|im_end|>\n")
                    }
                }
                val lastTurn = historyTail.lastOrNull()
                val origUser = lastTurn?.userPrompt ?: "Respond completely."
                append("<|im_start|>user\n").append(origUser).append("<|im_end|>\n")
                append("<|im_start|>assistant\n").append(partialAssistantPrefix)
            } else {
                for (turn in historyTail) {
                    append("<|im_start|>user\n").append(turn.userPrompt).append("<|im_end|>\n")
                    append("<|im_start|>assistant\n").append(turn.assistantReply).append("<|im_end|>\n")
                }
                append("<|im_start|>user\n").append(currentPrompt).append("<|im_end|>\n<|im_start|>assistant\n")
            }
        }
    } else {
        buildString {
            if (sys.isNotEmpty()) append(sys).append("\n\n")
            for (turn in historyTail.takeLast(2)) {
                append("Q: ").append(turn.userPrompt).append("\nA: ").append(turn.assistantReply).append("\n\n")
            }
            if (partialAssistantPrefix.isNotEmpty()) {
                val origUser = historyTail.lastOrNull()?.userPrompt ?: currentPrompt
                append("Q: ").append(origUser).append("\nA: ").append(partialAssistantPrefix)
            } else {
                append("Q: ").append(currentPrompt).append("\nA:")
            }
        }
    }
}

private fun formatThermalLabel(status: Int): String = when (status) {
    PowerManager.THERMAL_STATUS_NONE -> "Thermal: Nominal"
    PowerManager.THERMAL_STATUS_LIGHT -> "Thermal: Light"
    PowerManager.THERMAL_STATUS_MODERATE -> "Thermal: Warm"
    PowerManager.THERMAL_STATUS_SEVERE -> "Thermal: Severe"
    PowerManager.THERMAL_STATUS_CRITICAL -> "Thermal: Critical"
    PowerManager.THERMAL_STATUS_EMERGENCY -> "Thermal: Emergency"
    PowerManager.THERMAL_STATUS_SHUTDOWN -> "Thermal: Shutdown"
    else -> "Thermal: Nominal"
}

private fun buildTopPillLabel(
    selectedBackend: Int,
    modelTitle: String,
    isLoading: Boolean,
    hasError: Boolean,
): String {
    val accel = when {
        hasError -> "Notice"
        selectedBackend == 3 -> "NPU"
        selectedBackend == 2 -> "GPU"
        selectedBackend == 1 -> "CPU"
        else -> "Local"
    }
    return when {
        isLoading -> "$accel · Loading model"
        hasError -> "$accel · Check model"
        else -> "$accel · $modelTitle"
    }
}

private fun formatModelTitle(rawDisplayName: String): String {
    val noExt = rawDisplayName.substringBeforeLast('.')
    return noExt
        .replace(".qualcomm.sm8750", "", ignoreCase = true)
        .replace('_', ' ')
        .take(28)
        .ifBlank { "Local Model" }
}

private fun isSystemReducedMotion(context: Context): Boolean = runCatching {
    Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) == 0f
}.getOrDefault(false)

private fun loadComfortPrefs(context: Context): OryonComfortState {
    val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    val defaultMotion = isSystemReducedMotion(context)
    return OryonComfortState(
        reduceMotion = prefs.getBoolean(KEY_REDUCE_MOTION, defaultMotion),
        reduceTransparency = prefs.getBoolean(KEY_REDUCE_TRANSPARENCY, false),
    )
}

private fun saveComfortPrefs(context: Context, state: OryonComfortState) {
    context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        .edit()
        .putBoolean(KEY_REDUCE_MOTION, state.reduceMotion)
        .putBoolean(KEY_REDUCE_TRANSPARENCY, state.reduceTransparency)
        .apply()
}
