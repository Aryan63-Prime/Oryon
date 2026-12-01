package com.oryon.ai

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.StatFs
import android.provider.OpenableColumns
import android.provider.Settings
import android.widget.Toast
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
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.blur
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.unit.dp
import com.oryon.ai.ui.components.ChatConversationStream
import com.oryon.ai.ui.components.ChatMessage
import com.oryon.ai.ui.components.OryonAtmosphereBackground
import com.oryon.ai.ui.components.OryonAttachment
import com.oryon.ai.ui.components.OryonGlassComposer
import com.oryon.ai.ui.components.OryonTopBar
import com.oryon.ai.ui.components.QuietEntryHero
import com.oryon.ai.ui.components.RuntimeStep
import com.oryon.ai.ui.components.StepStatus
import com.oryon.ai.ui.screens.ActivityHistoryScreen
import com.oryon.ai.ui.screens.ActivityReceipt
import com.oryon.ai.ui.screens.ActivityReceiptStatus
import com.oryon.ai.ui.screens.ComfortAndAccessScreen
import com.oryon.ai.ui.sheets.ActiveModalSheet
import com.oryon.ai.ui.sheets.AddToChatSheetContent
import com.oryon.ai.ui.sheets.DeviceTelemetrySnapshot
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
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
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

private data class SelectedModelMeta(
    val displayName: String,
    val sizeBytes: Long,
)

private const val NPU_GGUF_HINT = "Load an sm8750 .litertlm model for Hexagon NPU"
private const val MAX_MODEL_FILE_BYTES = 10L * 1024L * 1024L * 1024L
private const val MAX_CHAT_MSG_CHARS = 256 * 1024
private const val MAX_ATTACHMENT_CHARS = 16 * 1024
private const val MAX_SAVED_RECEIPTS = 40
private const val STREAM_UI_THROTTLE_NS = 33_000_000L

private const val PREFS_NAME = "oryon_ui_prefs"
private const val KEY_REDUCE_MOTION = "reduce_motion"
private const val KEY_REDUCE_TRANSPARENCY = "reduce_transparency"
private const val KEY_RECEIPTS = "activity_receipts_json"

private val IMPORTED_MODEL_FILES = listOf(
    "imported_model.litertlm" to "imported_litertlm.meta",
    "imported_model.gguf" to "imported_gguf.meta",
    "imported_model.bin" to "imported_bin.meta",
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
        )
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            window.isNavigationBarContrastEnforced = false
        }
        super.onCreate(savedInstanceState)
        setContent {
            OryonApp()
        }
    }
}

@Composable
fun OryonApp() {
    val context = LocalContext.current
    val clipboard = LocalClipboardManager.current
    val scope = rememberCoroutineScope()
    val listState = rememberLazyListState()
    val npuEngine = remember(context) { NpuLiteRtEngine(context.applicationContext) }
    val loadEpoch = remember { AtomicLong(0L) }

    // Visual comfort preferences (Reduce Motion + Reduce Transparency)
    var comfortState by remember(context) { mutableStateOf(loadComfortPrefs(context)) }

    // Engine & runtime state
    var engineHandle by remember { mutableLongStateOf(0L) }
    var activeRuntime by remember { mutableStateOf(ActiveRuntime.NONE) }
    var selectedBackend by remember { mutableIntStateOf(0) } // 1=CPU, 2=GPU, 3=NPU
    var threads by remember { mutableIntStateOf(6) }
    var temperature by remember { mutableFloatStateOf(0.6f) }
    var isGgufModel by remember { mutableStateOf(false) }

    var loadedModelTitle by remember { mutableStateOf("Oryon Micro Q8") }
    var loadedModelFormatLabel by remember { mutableStateOf("Bundled · INT8 · 256 ctx") }
    var hardwareBadge by remember { mutableStateOf("Detecting hardware") }
    var statusText by remember { mutableStateOf("Initializing local runtime...") }

    var isLoadingModel by remember { mutableStateOf(false) }
    var loadErrorMessage by remember { mutableStateOf<String?>(null) }
    var isGenerating by remember { mutableStateOf(false) }

    // Chat, attachment & receipt state
    var inputText by remember { mutableStateOf("") }
    var pendingAttachment by remember { mutableStateOf<OryonAttachment?>(null) }
    val messages = remember { mutableStateListOf<ChatMessage>() }
    val receipts = remember {
        mutableStateListOf<ActivityReceipt>().apply {
            addAll(loadSavedReceipts(context))
        }
    }

    // Navigation & modal overlays
    var currentScreen by remember { mutableStateOf(AppScreen.CHAT) }
    var activeSheet by remember { mutableStateOf<ActiveModalSheet?>(null) }
    var inspectedMessage by remember { mutableStateOf<ChatMessage?>(null) }
    var deviceTelemetry by remember { mutableStateOf(queryDeviceTelemetry(context)) }

    val accentColor = remember(selectedBackend, loadErrorMessage) {
        when {
            loadErrorMessage != null -> OryonColors.ErrorRed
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

    // Load bundled micro-checkpoint on first launch so app works immediately offline
    LaunchedEffect(Unit) {
        val myEpoch = loadEpoch.incrementAndGet()
        isLoadingModel = true
        loadErrorMessage = null
        var h = 0L
        try {
            val loaded = withContext(Dispatchers.IO) {
                val hw = OryonEngine.nativeProbeHardware(context.applicationInfo.nativeLibraryDir)
                val modelFile = copyAssetToFiles(context, "oryon_micro_q8.bin")
                val tokFile = copyAssetToFiles(context, "tokenizer.bin")
                if (!isActive || loadEpoch.get() != myEpoch) {
                    return@withContext Triple(0L, null as String?, hw)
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
                        OryonEngine.nativeRelease(newH)
                        h = 0L
                    }
                    return@withContext Triple(0L, null as String?, hw)
                }
                val active = if (newH != 0L) OryonEngine.nativeSetBackend(newH, 0) else null
                Triple(newH, active, hw)
            }
            val (loadedH, active, hw) = loaded
            if (loadEpoch.get() != myEpoch) {
                if (loadedH != 0L) {
                    withContext(NonCancellable + Dispatchers.IO) {
                        OryonEngine.nativeRelease(loadedH)
                    }
                    h = 0L
                }
                return@LaunchedEffect
            }
            h = 0L
            engineHandle = loadedH
            activeRuntime = if (loadedH != 0L) ActiveRuntime.RUST_JNI else ActiveRuntime.NONE
            if (loadedH != 0L) {
                loadedModelTitle = "Oryon Micro Q8"
                loadedModelFormatLabel = "Bundled · INT8 · 256 context"
                statusText = OryonEngine.nativeModelInfo(loadedH) ?: hw
            } else {
                statusText = "Ready ($hw) — Tap Silicon & model to load a file"
            }
            if (active != null) {
                selectedBackend = if (active.startsWith("GPU:", ignoreCase = true)) 2 else 1
                hardwareBadge = active
            }
        } catch (t: Throwable) {
            if (h != 0L) {
                withContext(NonCancellable + Dispatchers.IO) {
                    OryonEngine.nativeRelease(h)
                }
            }
            if (t is CancellationException) throw t
        } finally {
            withContext(NonCancellable + Dispatchers.Main) {
                if (loadEpoch.get() == myEpoch) {
                    isLoadingModel = false
                    deviceTelemetry = queryDeviceTelemetry(context)
                }
            }
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            loadEpoch.incrementAndGet()
            val h = engineHandle
            engineHandle = 0L
            if (h != 0L) {
                OryonEngine.nativeRelease(h)
            }
            npuEngine.close()
        }
    }

    // Android SAF picker for .litertlm (Hexagon NPU) and .gguf / .bin (Rust JNI)
    val modelPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri == null || isLoadingModel || isGenerating) return@rememberLauncherForActivityResult
        val myEpoch = loadEpoch.incrementAndGet()
        isLoadingModel = true
        loadErrorMessage = null
        activeSheet = null
        currentScreen = AppScreen.CHAT

        val prevHandle = engineHandle
        engineHandle = 0L
        activeRuntime = ActiveRuntime.NONE
        isGgufModel = false
        val currentTemp = temperature.toDouble()
        val prevBackend = selectedBackend

        scope.launch(Dispatchers.IO) {
            var newRustHandle = 0L
            try {
                npuEngine.unload()
                if (prevHandle != 0L) {
                    OryonEngine.nativeRelease(prevHandle)
                }

                val meta = querySelectedModelMeta(context, uri)
                val lowerName = meta.displayName.lowercase(Locale.US)
                val cleanTitle = formatModelTitle(meta.displayName)
                val sizeLabel = if (meta.sizeBytes > 0L) formatBytesCompact(meta.sizeBytes) else "Local file"

                withContext(Dispatchers.Main) {
                    loadedModelTitle = cleanTitle
                    statusText = "Caching & initializing ${meta.displayName}..."
                }

                when {
                    lowerName.endsWith(".litertlm") -> {
                        pruneInactiveModelFiles(context, keepTargetName = "imported_model.litertlm")
                        val dst = cacheUriToFile(
                            context = context,
                            uri = uri,
                            meta = meta,
                            targetFileName = "imported_model.litertlm",
                            metaFileName = "imported_litertlm.meta",
                        )
                        val cacheKey = "${uri}|${meta.displayName}|${meta.sizeBytes}"
                        val loadResult = npuEngine.loadModel(dst.absolutePath, currentTemp, cacheKey)
                        if (loadEpoch.get() != myEpoch) {
                            npuEngine.unload()
                            return@launch
                        }
                        withContext(Dispatchers.Main) {
                            if (loadEpoch.get() != myEpoch) return@withContext
                            engineHandle = 0L
                            isGgufModel = false
                            isLoadingModel = false
                            loadResult.onSuccess { badge ->
                                activeRuntime = ActiveRuntime.LITERT_NPU
                                selectedBackend = 3
                                hardwareBadge = badge
                                loadedModelTitle = cleanTitle
                                loadedModelFormatLabel = "$sizeLabel · AOT · SM8750 LiteRT-LM"
                                statusText = "$cleanTitle · Ready on Hexagon NPU"
                                loadErrorMessage = null
                            }.onFailure { err ->
                                activeRuntime = ActiveRuntime.NONE
                                selectedBackend = 0
                                hardwareBadge = "NPU init failed"
                                val msg = err.message ?: "NPU init error"
                                statusText = "Failed to load ${meta.displayName}: $msg"
                                loadErrorMessage = "Failed to initialize ${meta.displayName} on Hexagon NPU: $msg"
                            }
                            deviceTelemetry = queryDeviceTelemetry(context)
                        }
                    }

                    lowerName.endsWith(".gguf") || lowerName.endsWith(".bin") -> {
                        val isGguf = lowerName.endsWith(".gguf")
                        val targetName = if (isGguf) "imported_model.gguf" else "imported_model.bin"
                        val metaName = if (isGguf) "imported_gguf.meta" else "imported_bin.meta"
                        pruneInactiveModelFiles(context, keepTargetName = targetName)
                        val dst = cacheUriToFile(
                            context = context,
                            uri = uri,
                            meta = meta,
                            targetFileName = targetName,
                            metaFileName = metaName,
                        )
                        val tokPath = if (isGguf) "" else copyAssetToFiles(context, "tokenizer.bin").absolutePath
                        val h = OryonEngine.nativeLoadModel(
                            dst.absolutePath,
                            tokPath,
                            context.applicationInfo.nativeLibraryDir,
                            8192,
                        )
                        newRustHandle = h
                        if (!isActive || loadEpoch.get() != myEpoch) {
                            if (h != 0L) {
                                OryonEngine.nativeRelease(h)
                                newRustHandle = 0L
                            }
                            return@launch
                        }
                        val desiredMode = if (prevBackend in 1..2) prevBackend else 0
                        val active = if (h != 0L) OryonEngine.nativeSetBackend(h, desiredMode) else null
                        withContext(Dispatchers.Main) {
                            if (loadEpoch.get() != myEpoch) {
                                if (h != 0L) {
                                    withContext(NonCancellable + Dispatchers.IO) {
                                        OryonEngine.nativeRelease(h)
                                    }
                                    newRustHandle = 0L
                                }
                                return@withContext
                            }
                            newRustHandle = 0L
                            engineHandle = h
                            isGgufModel = (h != 0L && isGguf)
                            activeRuntime = if (h != 0L) ActiveRuntime.RUST_JNI else ActiveRuntime.NONE
                            isLoadingModel = false
                            if (h != 0L && active != null) {
                                selectedBackend = if (active.startsWith("GPU:", ignoreCase = true)) 2 else 1
                                hardwareBadge = active
                                loadedModelTitle = cleanTitle
                                loadedModelFormatLabel = "$sizeLabel · ${if (isGguf) "GGUF" else "ORYN"} · 8K context"
                                statusText = OryonEngine.nativeModelInfo(h) ?: "$cleanTitle loaded"
                                loadErrorMessage = null
                            } else {
                                selectedBackend = 0
                                hardwareBadge = "Load failed"
                                val err = "Unsupported quantization or corrupt ${meta.displayName}. Use Q4_0, Q8_0, Q4_K, Q6_K, F16, or F32."
                                statusText = err
                                loadErrorMessage = err
                            }
                            deviceTelemetry = queryDeviceTelemetry(context)
                        }
                    }

                    else -> {
                        withContext(Dispatchers.Main) {
                            if (loadEpoch.get() == myEpoch) {
                                selectedBackend = 0
                                hardwareBadge = "Unsupported file"
                                isLoadingModel = false
                                val msg = "Unsupported file '${meta.displayName}'. Select .litertlm, .gguf, or .bin."
                                statusText = msg
                                loadErrorMessage = msg
                            }
                        }
                    }
                }
            } catch (t: Throwable) {
                if (newRustHandle != 0L) {
                    withContext(NonCancellable + Dispatchers.IO) {
                        OryonEngine.nativeRelease(newRustHandle)
                    }
                }
                if (t is CancellationException) throw t
                withContext(Dispatchers.Main) {
                    if (loadEpoch.get() == myEpoch) {
                        engineHandle = 0L
                        isGgufModel = false
                        activeRuntime = ActiveRuntime.NONE
                        selectedBackend = 0
                        hardwareBadge = "Load error"
                        isLoadingModel = false
                        val msg = "Model load error: ${t.message ?: t.javaClass.simpleName}"
                        statusText = msg
                        loadErrorMessage = msg
                    }
                }
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    if (loadEpoch.get() == myEpoch) {
                        isLoadingModel = false
                    }
                }
            }
        }
    }

    // Android SAF picker for attaching a local text/code document into chat context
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
                        Toast.makeText(
                            context,
                            err.message ?: "Could not read selected document",
                            Toast.LENGTH_SHORT,
                        ).show()
                    }
                }
        }
    }

    fun sendPrompt(overridePrompt: String? = null) {
        if (isGenerating || isLoadingModel || !modelReady) return
        val typedText = (overridePrompt ?: inputText).trim()
        val attached = pendingAttachment
        if (typedText.isEmpty() && attached == null) return

        val displayPrompt = typedText.ifEmpty { "Summarize the attached file (${attached?.fileName})." }
        val modelPrompt = if (attached != null) {
            buildString {
                append("Attached file (${attached.fileName}):\n")
                append(attached.content)
                append("\n\nUser request:\n")
                append(displayPrompt)
            }
        } else {
            displayPrompt
        }

        val runtimeForTurn = activeRuntime
        val rustHandleForTurn = engineHandle
        val ggufForTurn = isGgufModel
        val engineChipName = when (runtimeForTurn) {
            ActiveRuntime.LITERT_NPU -> "Hexagon HTP V79"
            ActiveRuntime.RUST_JNI -> if (selectedBackend == 2) "Adreno 830 Vulkan" else "Oryon ARM64 CPU"
            ActiveRuntime.NONE -> "Local runtime"
        }

        if (overridePrompt == null) inputText = ""
        pendingAttachment = null
        loadErrorMessage = null

        messages.add(
            ChatMessage(
                isUser = true,
                text = displayPrompt,
                attachmentLabel = attached?.let { "${it.fileName} · ${it.sizeLabel}" },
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
                steps = initialSteps,
            )
        )
        isGenerating = true

        scope.launch {
            runCatching { listState.animateScrollToItem(messages.lastIndex) }
        }

        scope.launch(Dispatchers.IO) {
            val sb = StringBuilder()
            val lastUiPushNs = AtomicLong(0L)

            fun pushTokenToUi(token: String) {
                val rem = MAX_CHAT_MSG_CHARS - sb.length
                if (rem > 0) {
                    sb.append(if (token.length > rem) token.substring(0, rem) else token)
                }
                val now = System.nanoTime()
                val prev = lastUiPushNs.get()
                if (now - prev >= STREAM_UI_THROTTLE_NS && lastUiPushNs.compareAndSet(prev, now)) {
                    val snapshot = sb.toString()
                        .removeSuffix("\n\nQ:")
                        .removeSuffix("<|im_end|>")
                    scope.launch(Dispatchers.Main) {
                        if (replyIdx in messages.indices) {
                            messages[replyIdx] = messages[replyIdx].copy(text = snapshot)
                        }
                    }
                }
            }

            try {
                val stats = if (runtimeForTurn == ActiveRuntime.LITERT_NPU) {
                    npuEngine.setTemperature(temperature.toDouble())
                    npuEngine.generate(modelPrompt) { token -> pushTokenToUi(token) }
                } else {
                    val formatted = if (ggufForTurn) {
                        "<|im_start|>user\n$modelPrompt<|im_end|>\n<|im_start|>assistant\n"
                    } else {
                        "Q: $modelPrompt\nA:"
                    }
                    OryonEngine.nativeGenerate(
                        handle = rustHandleForTurn,
                        prompt = formatted,
                        maxTokens = 256,
                        threads = threads,
                        temperature = temperature,
                        minP = 0.05f,
                        callback = object : TokenCallback {
                            override fun onToken(token: String) {
                                pushTokenToUi(token)
                            }
                        },
                    )
                }

                withContext(Dispatchers.Main) {
                    val finalTxt = sb.toString()
                        .removeSuffix("\n\nQ:")
                        .removeSuffix("<|im_end|>")
                        .trim()
                    val wasCancelled = stats?.contains("cancelled", ignoreCase = true) == true
                    val hasErr = stats?.contains("error", ignoreCase = true) == true
                    val doneSteps = listOf(
                        RuntimeStep(
                            title = "Runtime engine",
                            detail = "$engineChipName · $loadedModelTitle",
                            status = StepStatus.COMPLETED,
                        ),
                        RuntimeStep(
                            title = if (wasCancelled) "Generation paused" else "Verified output",
                            detail = stats ?: "Completed on device",
                            status = if (wasCancelled) StepStatus.WAITING else StepStatus.COMPLETED,
                        ),
                    )
                    if (replyIdx in messages.indices) {
                        messages[replyIdx] = messages[replyIdx].copy(
                            text = finalTxt.ifEmpty { "(empty output)" },
                            stats = stats,
                            steps = doneSteps,
                        )
                        listState.animateScrollToItem(messages.size - 1)
                    }

                    val newReceipt = ActivityReceipt(
                        id = UUID.randomUUID().toString(),
                        title = displayPrompt.replace('\n', ' ').take(100),
                        timeLabel = currentTimeHm(),
                        status = when {
                            hasErr -> ActivityReceiptStatus.CANCELLED
                            wasCancelled -> ActivityReceiptStatus.INTERRUPTED
                            else -> ActivityReceiptStatus.COMPLETED
                        },
                        summary = finalTxt.ifEmpty { "Stopped before token output." }.replace('\n', ' '),
                        telemetry = stats ?: engineChipName,
                    )
                    receipts.add(0, newReceipt)
                    while (receipts.size > MAX_SAVED_RECEIPTS) {
                        receipts.removeAt(receipts.lastIndex)
                    }
                    saveReceipts(context, receipts)
                    deviceTelemetry = queryDeviceTelemetry(context)
                }
            } catch (t: Throwable) {
                if (t is CancellationException) throw t
                withContext(Dispatchers.Main) {
                    val partial = sb.toString().trim()
                    val errText = partial.ifEmpty {
                        "Generation failed: ${t.message ?: t.javaClass.simpleName}"
                    }
                    if (replyIdx in messages.indices) {
                        messages[replyIdx] = messages[replyIdx].copy(
                            text = errText,
                            stats = "error",
                            steps = listOf(
                                RuntimeStep(
                                    title = "Runtime engine",
                                    detail = engineChipName,
                                    status = StepStatus.COMPLETED,
                                ),
                                RuntimeStep(
                                    title = "Execution error",
                                    detail = t.message ?: t.javaClass.simpleName,
                                    status = StepStatus.WAITING,
                                ),
                            ),
                        )
                    }
                    receipts.add(
                        0,
                        ActivityReceipt(
                            id = UUID.randomUUID().toString(),
                            title = displayPrompt.replace('\n', ' ').take(100),
                            timeLabel = currentTimeHm(),
                            status = ActivityReceiptStatus.CANCELLED,
                            summary = errText.replace('\n', ' '),
                            telemetry = "error · $engineChipName",
                        ),
                    )
                    saveReceipts(context, receipts)
                }
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    isGenerating = false
                }
            }
        }
    }

    fun clearChatAndConversation() {
        if (isGenerating || isLoadingModel) return
        messages.clear()
        inputText = ""
        pendingAttachment = null
        loadErrorMessage = null
        if (activeRuntime == ActiveRuntime.LITERT_NPU) {
            scope.launch {
                npuEngine.resetConversation().onFailure { err ->
                    val msg = "Reset failed: ${err.message ?: err.javaClass.simpleName}"
                    statusText = msg
                    Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    fun handleSelectBackend(mode: Int) {
        if (isGenerating || isLoadingModel) return
        when (activeRuntime) {
            ActiveRuntime.LITERT_NPU -> {
                if (mode == 3) {
                    selectedBackend = 3
                    hardwareBadge = NpuLiteRtEngine.BACKEND_LABEL
                    statusText = NpuLiteRtEngine.BACKEND_LABEL
                } else {
                    val label = if (mode == 2) "GPU" else "CPU"
                    val msg = "Hexagon NPU active for .litertlm — load a .gguf/.bin model for $label"
                    statusText = msg
                    Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
                }
            }
            ActiveRuntime.RUST_JNI -> {
                val targetHandle = engineHandle
                if (mode == 3) {
                    statusText = NPU_GGUF_HINT
                    Toast.makeText(context, NPU_GGUF_HINT, Toast.LENGTH_SHORT).show()
                } else if (targetHandle != 0L) {
                    scope.launch(Dispatchers.IO) {
                        val active = OryonEngine.nativeSetBackend(targetHandle, mode)
                        withContext(Dispatchers.Main) {
                            if (engineHandle == targetHandle) {
                                selectedBackend = mode
                                hardwareBadge = active
                                statusText = active
                            }
                        }
                    }
                }
            }
            ActiveRuntime.NONE -> {
                val msg = if (mode == 3) NPU_GGUF_HINT else "Tap Load Model to load a model first"
                statusText = msg
                Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
            }
        }
    }

    BackHandler(enabled = activeSheet != null || currentScreen != AppScreen.CHAT) {
        when {
            activeSheet != null -> activeSheet = null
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
            // Layer 1: Atmosphere + Main App Navigation Surface (blurred behind modal sheets on Android 12+)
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
                                        activeSheet = ActiveModalSheet.SILICON_CONTROLS
                                    },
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
                                                modelReady = modelReady,
                                                isLoadingModel = isLoadingModel,
                                                privacyLine = "Offline & ready · $loadedModelTitle",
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
                                                accentColor = accentColor,
                                                onCopyResponse = { txt ->
                                                    clipboard.setText(AnnotatedString(txt))
                                                    Toast.makeText(context, "Copied response", Toast.LENGTH_SHORT).show()
                                                },
                                                onInspectVerification = { msg ->
                                                    inspectedMessage = msg
                                                    activeSheet = ActiveModalSheet.VERIFICATION
                                                },
                                            )
                                        }
                                    }
                                }

                                if (!isLoadingModel && loadErrorMessage == null) {
                                    OryonGlassComposer(
                                        inputText = inputText,
                                        onInputChange = { inputText = it },
                                        attachment = pendingAttachment,
                                        onRemoveAttachment = { pendingAttachment = null },
                                        onOpenAttachments = { activeSheet = ActiveModalSheet.ADD_TO_CHAT },
                                        onSend = { sendPrompt() },
                                        onStop = {
                                            when (activeRuntime) {
                                                ActiveRuntime.LITERT_NPU -> npuEngine.cancel()
                                                ActiveRuntime.RUST_JNI -> {
                                                    val h = engineHandle
                                                    if (h != 0L) OryonEngine.nativeCancelGeneration(h)
                                                }
                                                ActiveRuntime.NONE -> Unit
                                            }
                                        },
                                        isGenerating = isGenerating,
                                        isLoadingModel = isLoadingModel,
                                        modelReady = modelReady,
                                        accentColor = accentColor,
                                        modifier = Modifier.padding(top = 6.dp, bottom = 12.dp),
                                    )
                                }
                            }
                        }

                        AppScreen.ACTIVITY -> {
                            ActivityHistoryScreen(
                                receipts = receipts,
                                canClear = !isGenerating && !isLoadingModel && (receipts.isNotEmpty() || messages.isNotEmpty()),
                                accentColor = accentColor,
                                onBack = { currentScreen = AppScreen.CHAT },
                                onOpenComfortAccess = { currentScreen = AppScreen.COMFORT },
                                onSelectReceipt = { r ->
                                    inspectedMessage = ChatMessage(
                                        isUser = false,
                                        text = "${r.title}\n\n${r.summary}",
                                        stats = "${r.timeLabel} · ${r.telemetry}",
                                    )
                                    activeSheet = ActiveModalSheet.VERIFICATION
                                },
                                onClearHistory = {
                                    receipts.clear()
                                    saveReceipts(context, emptyList())
                                    clearChatAndConversation()
                                    Toast.makeText(context, "Local history cleared", Toast.LENGTH_SHORT).show()
                                },
                            )
                        }

                        AppScreen.COMFORT -> {
                            ComfortAndAccessScreen(
                                comfortState = comfortState,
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
                                    val intent = Intent(Settings.ACTION_DISPLAY_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                                    val fallback = Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                                    runCatching { context.startActivity(intent) }
                                        .onFailure {
                                            runCatching { context.startActivity(fallback) }
                                                .onFailure {
                                                    Toast.makeText(context, "Open system Display settings", Toast.LENGTH_SHORT).show()
                                                }
                                        }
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

            // Layer 2: Floating Glass Modal Sheets (`04 · Silicon controls`, `14 · Add to chat`, `03/05 · Verified`)
            OryonFloatingModalHost(
                visible = activeSheet != null,
                onDismiss = { activeSheet = null },
            ) {
                when (activeSheet) {
                    ActiveModalSheet.SILICON_CONTROLS -> {
                        SiliconControlsSheetContent(
                            selectedBackend = selectedBackend,
                            onSelectBackend = { handleSelectBackend(it) },
                            modelTitle = loadedModelTitle,
                            modelFormatLabel = loadedModelFormatLabel,
                            supportedEnginesLabel = when (activeRuntime) {
                                ActiveRuntime.LITERT_NPU -> "Hexagon V79 NPU · LiteRT-LM"
                                ActiveRuntime.RUST_JNI -> if (isGgufModel) "ARM64 NEON · Adreno Vulkan" else "ARM64 NEON · Embedded ORYN"
                                ActiveRuntime.NONE -> "No model currently loaded"
                            },
                            statusText = statusText,
                            threads = threads,
                            threadsEnabled = activeRuntime != ActiveRuntime.LITERT_NPU,
                            onThreadsChange = { threads = it },
                            temperature = temperature,
                            onTemperatureChange = {
                                temperature = it
                                npuEngine.setTemperature(it.toDouble())
                            },
                            telemetry = deviceTelemetry,
                            controlsEnabled = !isGenerating && !isLoadingModel,
                            accentColor = accentColor,
                            onLoadModel = {
                                activeSheet = null
                                modelPicker.launch(arrayOf("*/*"))
                            },
                            onDismiss = { activeSheet = null },
                        )
                    }

                    ActiveModalSheet.ADD_TO_CHAT -> {
                        AddToChatSheetContent(
                            hasMessages = messages.isNotEmpty(),
                            onAttachDocument = {
                                attachmentPicker.launch(
                                    arrayOf("text/*", "application/json", "application/xml"),
                                )
                            },
                            onLoadModel = {
                                modelPicker.launch(arrayOf("*/*"))
                            },
                            onClearChat = {
                                clearChatAndConversation()
                                Toast.makeText(context, "Conversation cleared", Toast.LENGTH_SHORT).show()
                            },
                            onDismiss = { activeSheet = null },
                        )
                    }

                    ActiveModalSheet.VERIFICATION -> {
                        val targetMsg = inspectedMessage
                        if (targetMsg != null) {
                            VerificationSheetContent(
                                message = targetMsg,
                                modelTitle = loadedModelTitle,
                                hardwareBadge = hardwareBadge,
                                accentColor = accentColor,
                                onCopyText = { txt ->
                                    clipboard.setText(AnnotatedString(txt))
                                    Toast.makeText(context, "Copied to clipboard", Toast.LENGTH_SHORT).show()
                                },
                                onDismiss = { activeSheet = null },
                            )
                        }
                    }

                    null -> Unit
                }
            }
        }
    }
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

private fun formatBytesCompact(bytes: Long): String {
    val gb = bytes / (1024.0 * 1024.0 * 1024.0)
    return if (gb >= 0.1) {
        "%.2f GB".format(Locale.US, gb)
    } else {
        val mb = bytes / (1024.0 * 1024.0)
        "%.1f MB".format(Locale.US, mb.coerceAtLeast(0.1))
    }
}

private fun currentTimeHm(): String =
    SimpleDateFormat("HH:mm", Locale.getDefault()).format(Date())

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

private fun loadSavedReceipts(context: Context): List<ActivityReceipt> {
    val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    val raw = prefs.getString(KEY_RECEIPTS, null) ?: return emptyList()
    return runCatching {
        val arr = JSONArray(raw)
        buildList(arr.length()) {
            for (i in 0 until arr.length()) {
                val obj = arr.getJSONObject(i)
                add(
                    ActivityReceipt(
                        id = obj.getString("id"),
                        title = obj.getString("title"),
                        timeLabel = obj.getString("time"),
                        status = runCatching {
                            ActivityReceiptStatus.valueOf(obj.getString("status"))
                        }.getOrDefault(ActivityReceiptStatus.COMPLETED),
                        summary = obj.getString("summary"),
                        telemetry = obj.optString("telemetry", ""),
                    )
                )
            }
        }
    }.getOrDefault(emptyList())
}

private fun saveReceipts(context: Context, items: List<ActivityReceipt>) {
    val arr = JSONArray()
    items.take(MAX_SAVED_RECEIPTS).forEach { r ->
        arr.put(
            JSONObject().apply {
                put("id", r.id)
                put("title", r.title)
                put("time", r.timeLabel)
                put("status", r.status.name)
                put("summary", r.summary.take(240))
                put("telemetry", r.telemetry)
            }
        )
    }
    context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        .edit()
        .putString(KEY_RECEIPTS, arr.toString())
        .apply()
}

private fun queryDeviceTelemetry(context: Context): DeviceTelemetrySnapshot {
    val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
    val memInfo = ActivityManager.MemoryInfo()
    am?.getMemoryInfo(memInfo)
    val totalGb = (memInfo.totalMem / (1024.0 * 1024.0 * 1024.0)).toFloat().coerceAtLeast(1f)
    val availGb = (memInfo.availMem / (1024.0 * 1024.0 * 1024.0)).toFloat()
    val usedGb = (totalGb - availGb).coerceIn(0.4f, totalGb)

    val stat = runCatching { StatFs(context.filesDir.absolutePath) }.getOrNull()
    val freeStorageGb = if (stat != null) {
        (stat.availableBytes / (1024.0 * 1024.0 * 1024.0)).toFloat()
    } else {
        0f
    }
    return DeviceTelemetrySnapshot(
        usedRamGb = usedGb,
        totalRamGb = totalGb,
        freeStorageGb = freeStorageGb,
    )
}

private fun readTextAttachment(context: Context, uri: Uri): OryonAttachment {
    val meta = querySelectedModelMeta(context, uri)
    val text = context.contentResolver.openInputStream(uri)?.bufferedReader()?.use { reader ->
        val buf = CharArray(MAX_ATTACHMENT_CHARS)
        val n = reader.read(buf)
        if (n > 0) String(buf, 0, n) else ""
    } ?: error("Cannot read selected file")
    if (text.isBlank()) error("Selected file is empty")
    val kb = ((meta.sizeBytes.takeIf { it > 0 } ?: text.length.toLong()) / 1024.0).coerceAtLeast(0.1)
    return OryonAttachment(
        fileName = meta.displayName,
        sizeLabel = "%.1f KB".format(Locale.US, kb),
        content = text.trim(),
    )
}

private fun pruneInactiveModelFiles(context: Context, keepTargetName: String) {
    for ((fileName, metaName) in IMPORTED_MODEL_FILES) {
        if (fileName == keepTargetName) continue
        File(context.filesDir, fileName).delete()
        File(context.filesDir, "$fileName.part").delete()
        File(context.filesDir, metaName).delete()
    }
}

private fun querySelectedModelMeta(context: Context, uri: Uri): SelectedModelMeta {
    var displayName: String? = null
    var sizeBytes = -1L

    context.contentResolver.query(
        uri,
        arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE),
        null,
        null,
        null,
    )?.use { cursor ->
        if (cursor.moveToFirst()) {
            val nameIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (nameIdx >= 0 && !cursor.isNull(nameIdx)) {
                displayName = cursor.getString(nameIdx)
            }
            val sizeIdx = cursor.getColumnIndex(OpenableColumns.SIZE)
            if (sizeIdx >= 0 && !cursor.isNull(sizeIdx)) {
                sizeBytes = cursor.getLong(sizeIdx)
            }
        }
    }

    if (sizeBytes < 0L) {
        sizeBytes = runCatching {
            context.contentResolver.openAssetFileDescriptor(uri, "r")?.use { it.length } ?: -1L
        }.getOrDefault(-1L)
    }

    val resolvedName = displayName?.takeIf { it.isNotBlank() }
        ?: uri.lastPathSegment?.substringAfterLast('/')?.takeIf { it.isNotBlank() }
        ?: "imported_model"
    return SelectedModelMeta(displayName = resolvedName, sizeBytes = sizeBytes)
}

private fun cacheUriToFile(
    context: Context,
    uri: Uri,
    meta: SelectedModelMeta,
    targetFileName: String,
    metaFileName: String,
): File {
    if (meta.sizeBytes > MAX_MODEL_FILE_BYTES) {
        error("Model exceeds 10 GiB safety limit (${meta.sizeBytes} bytes)")
    }
    val dst = File(context.filesDir, targetFileName)
    val metaFile = File(context.filesDir, metaFileName)
    val expectedSignature = "${uri}|${meta.displayName}|${meta.sizeBytes}"

    val cacheMatches = dst.exists() &&
        meta.sizeBytes > 0L &&
        dst.length() == meta.sizeBytes &&
        metaFile.exists() &&
        runCatching { metaFile.readText() == expectedSignature }.getOrDefault(false)

    if (!cacheMatches) {
        val partFile = File(context.filesDir, "$targetFileName.part")
        if (meta.sizeBytes > 0L && context.filesDir.usableSpace in 1 until meta.sizeBytes) {
            error("Insufficient device storage for ${meta.displayName}")
        }
        try {
            var totalCopied = 0L
            val buf = ByteArray(64 * 1024)
            context.contentResolver.openInputStream(uri)?.use { input ->
                partFile.outputStream().use { output ->
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        totalCopied += n
                        if (totalCopied > MAX_MODEL_FILE_BYTES) {
                            error("Model stream exceeded 10 GiB limit")
                        }
                        if (meta.sizeBytes > 0L && totalCopied > meta.sizeBytes) {
                            error("Model stream exceeded advertised size (${meta.sizeBytes} bytes)")
                        }
                        output.write(buf, 0, n)
                    }
                    output.flush()
                }
            } ?: error("Unable to open selected model stream")

            if (meta.sizeBytes > 0L && totalCopied != meta.sizeBytes) {
                error("Truncated model copy ($totalCopied of ${meta.sizeBytes} bytes)")
            }
            if (dst.exists() && !dst.delete()) {
                error("Failed to remove previous cached model file")
            }
            if (!partFile.renameTo(dst)) {
                partFile.copyTo(dst, overwrite = true)
            }
            metaFile.writeText(expectedSignature)
        } finally {
            if (partFile.exists()) {
                partFile.delete()
            }
        }
    }
    return dst
}

private fun copyAssetToFiles(context: Context, name: String): File {
    val outFile = File(context.filesDir, name)
    val partFile = File(context.filesDir, "$name.part")
    val expectedSize = runCatching {
        context.assets.openFd(name).use { it.length }
    }.getOrDefault(-1L)

    if (outFile.exists() && (expectedSize <= 0L || outFile.length() == expectedSize)) {
        return outFile
    }
    try {
        context.assets.open(name).use { input ->
            partFile.outputStream().use { output -> input.copyTo(output) }
        }
        if (expectedSize > 0L && partFile.length() != expectedSize) {
            error("Bundled asset $name copy size mismatch")
        }
        if (outFile.exists()) {
            outFile.delete()
        }
        if (!partFile.renameTo(outFile)) {
            partFile.copyTo(outFile, overwrite = true)
        }
    } finally {
        if (partFile.exists()) {
            partFile.delete()
        }
    }
    return outFile
}
