@file:Suppress("FunctionName")

package com.oryon.ai.agent

import android.app.ActivityManager
import android.app.NotificationManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.Process
import android.os.StatFs
import android.provider.AlarmClock
import android.provider.Settings
import com.google.ai.edge.litertlm.Tool
import com.google.ai.edge.litertlm.ToolParam
import com.google.ai.edge.litertlm.ToolSet
import com.oryon.ai.memory.SecondBrainRuntime
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * LiteRT-LM [ToolSet] exposing deterministic local device tools with strict
 * confirmation gates before external actions and reversible receipts for local changes.
 */
class OryonPhoneTools(private val context: Context) : ToolSet {

    private val uiActionVerifier: UiActionVerifier by lazy {
        UiActionVerifier(OryonDecisionEngine(SecondBrainRuntime.getEmbedder(context.applicationContext)))
    }

    companion object {
        private const val CONFIRM_TIMEOUT_MS = 60_000L
        private const val TOOL_EXECUTION_TIMEOUT_MS = 10_000L

        private val toolExecutionExecutor = Executors.newCachedThreadPool { runnable ->
            Thread(runnable, "oryon-phone-tool").apply { isDaemon = true }
        }

        val KNOWN_TOOL_NAMES = setOf(
            "read_active_screen",
            "capture_annotated_screen",
            "click_element",
            "type_text",
            "scroll_screen",
            "press_back",
            "press_home",
            "toggle_flashlight",
            "open_app",
            "set_alarm",
            "set_do_not_disturb",
            "prepare_sms_draft",
            "get_device_status",
            "calculate_math",
        )

        fun dndFilterLabel(filter: Int): String = when (filter) {
            NotificationManager.INTERRUPTION_FILTER_ALL -> "All notifications"
            NotificationManager.INTERRUPTION_FILTER_PRIORITY -> "Priority only"
            NotificationManager.INTERRUPTION_FILTER_NONE -> "Total silence"
            NotificationManager.INTERRUPTION_FILTER_ALARMS -> "Alarms only"
            else -> "Unknown"
        }

        fun openNotificationPolicySettings(context: Context): Boolean = runCatching {
            val intent = Intent(Settings.ACTION_NOTIFICATION_POLICY_ACCESS_SETTINGS).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(intent)
            true
        }.recoverCatching {
            val fallback = Intent(Settings.ACTION_SETTINGS).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(fallback)
            true
        }.getOrDefault(false)

        fun undoVerifiedChange(
            context: Context,
            record: VerifiedChangeRecord,
        ): Result<VerifiedChangeRecord> {
            if (record.undone || !record.canUndo) {
                return Result.success(record)
            }
            val nowHm = SimpleDateFormat("HH:mm", Locale.getDefault()).format(Date())
            return when (record.kind) {
                UndoableChangeKind.DND -> {
                    val prev = record.previousDndFilter
                        ?: return Result.failure(IllegalStateException("Previous DND filter missing"))
                    val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
                        ?: return Result.failure(IllegalStateException("NotificationManager unavailable"))
                    if (!nm.isNotificationPolicyAccessGranted) {
                        openNotificationPolicySettings(context)
                        return Result.failure(IllegalStateException("Grant Do Not Disturb access to undo"))
                    }
                    nm.setInterruptionFilter(prev)
                    Result.success(
                        record.copy(
                            undone = true,
                            undoneAtLabel = nowHm,
                            statusNote = "Undone · Restored ${dndFilterLabel(prev)}",
                        )
                    )
                }

                UndoableChangeKind.ALARM -> {
                    val hour = record.alarmHour
                    val minute = record.alarmMinute
                    if (hour == null || minute == null) {
                        return Result.failure(IllegalStateException("Alarm time metadata missing"))
                    }
                    val dismissIntent = Intent(AlarmClock.ACTION_DISMISS_ALARM).apply {
                        putExtra(AlarmClock.EXTRA_ALARM_SEARCH_MODE, AlarmClock.ALARM_SEARCH_MODE_TIME)
                        putExtra(AlarmClock.EXTRA_HOUR, hour)
                        putExtra(AlarmClock.EXTRA_MINUTES, minute)
                        if (!record.alarmLabel.isNullOrBlank()) {
                            putExtra(AlarmClock.EXTRA_MESSAGE, record.alarmLabel)
                        }
                        putExtra(AlarmClock.EXTRA_SKIP_UI, true)
                        addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    }
                    val silentDismiss = dismissIntent.resolveActivity(context.packageManager) != null &&
                        runCatching { context.startActivity(dismissIntent) }.isSuccess

                    if (!silentDismiss) {
                        val showIntent = Intent(AlarmClock.ACTION_SHOW_ALARMS).apply {
                            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                        }
                        val fallbackOpened = showIntent.resolveActivity(context.packageManager) != null &&
                            runCatching { context.startActivity(showIntent) }.isSuccess
                        if (!fallbackOpened) {
                            return Result.failure(IllegalStateException("Unable to open system Clock app"))
                        }
                    }
                    val timeStr = String.format(Locale.US, "%02d:%02d", hour, minute)
                    Result.success(
                        record.copy(
                            undone = true,
                            undoneAtLabel = nowHm,
                            statusNote = if (silentDismiss) {
                                "Undone · Dismissed $timeStr alarm"
                            } else {
                                "Undone · Opened Clock for $timeStr"
                            },
                        )
                    )
                }

                UndoableChangeKind.FLASHLIGHT -> {
                    val camId = record.flashlightCameraId
                    val prevTorch = record.previousTorchEnabled
                    if (camId.isNullOrBlank() || prevTorch == null) {
                        return Result.failure(IllegalStateException("Flashlight camera metadata missing"))
                    }
                    val cm = context.getSystemService(Context.CAMERA_SERVICE) as? CameraManager
                        ?: return Result.failure(IllegalStateException("CameraManager unavailable"))
                    return runCatching {
                        cm.setTorchMode(camId, prevTorch)
                        record.copy(
                            undone = true,
                            undoneAtLabel = nowHm,
                            statusNote = if (prevTorch) {
                                "Undone · Restored Flashlight On"
                            } else {
                                "Undone · Turned Flashlight Off"
                            },
                        )
                    }
                }

                UndoableChangeKind.SMS_DRAFT -> Result.success(record)
            }
        }
    }

    @Volatile
    private var activeListener: AgentExecutionListener? = null

    private val pendingConfirmations = ConcurrentHashMap<String, PendingPhoneAction>()
    private val batchApprovedExternalTools = ThreadLocal<MutableList<String>?>()

    /**
     * Scopes a single user-approved workflow batch so individual external tools listed in the
     * confirmed workflow do not pop redundant confirmation sheets after batch approval.
     */
    fun <T> runWithBatchWorkflowApproval(approvedExternalTools: List<String>, block: () -> T): T {
        val prev = batchApprovedExternalTools.get()
        batchApprovedExternalTools.set(approvedExternalTools.toMutableList())
        return try {
            block()
        } finally {
            batchApprovedExternalTools.set(prev)
        }
    }

    private fun consumeBatchExternalApproval(canonicalTool: String): Boolean {
        val list = batchApprovedExternalTools.get() ?: return false
        val idx = list.indexOfFirst { it.equals(canonicalTool, ignoreCase = true) }
        if (idx < 0) return false
        list.removeAt(idx)
        return true
    }

    fun setTurnListener(listener: AgentExecutionListener?) {
        activeListener = listener
    }

    fun cancelAllPendingConfirmations() {
        val entries = pendingConfirmations.values.toList()
        for (pending in entries) {
            pending.deferred.complete(false)
        }
    }

    @Tool(
        description = "Read the indexed visible UI elements of the active foreground Android screen offline, automatically skipping password and secure fields."
    )
    fun read_active_screen(): Map<String, Any?> {
        val stepId = UUID.randomUUID().toString()
        val startNs = System.nanoTime()
        emitStep(
            stepId = stepId,
            title = "Reading active screen",
            detail = "Inspecting local accessibility tree...",
            state = AgentStepState.RUNNING,
        )

        val snapshot = OryonAccessibilityService.readActiveScreenSnapshot(context)
        val latencyMs = elapsedMsSince(startNs)

        if (!snapshot.enabled) {
            emitStep(
                stepId = stepId,
                title = "Waiting for your approval",
                detail = "Enable Oryon Screen Assistant in Accessibility settings",
                state = AgentStepState.WAITING_APPROVAL,
                latencyMs = latencyMs,
            )
            activeListener?.onAccessibilityOnboardingNeeded()
            return mapOf(
                "status" to "accessibility_disabled",
                "message" to "Oryon Screen Assistant accessibility service is disabled. Prompted the onboarding sheet so the user can turn it on.",
            )
        }

        if (!snapshot.protectedWindowNotice.isNullOrBlank()) {
            emitStep(
                stepId = stepId,
                title = "Screen read skipped",
                detail = "${snapshot.protectedWindowNotice} · ${latencyMs} ms",
                state = AgentStepState.PAUSED,
                latencyMs = latencyMs,
            )
            return mapOf(
                "status" to "protected_window",
                "message" to snapshot.protectedWindowNotice,
            )
        }

        val pkgLabel = snapshot.packageName.ifBlank { "foreground app" }
        val sanitizedSnapshot = UntrustedObservationSanitizer.wrap(
            sourceLabel = "screen:$pkgLabel",
            rawText = snapshot.toCompactPromptText(),
        )
        emitStep(
            stepId = stepId,
            title = "Verified · Screen snapshot",
            detail = "${snapshot.nodes.size} element(s) in $pkgLabel · ${latencyMs} ms",
            state = AgentStepState.VERIFIED,
            latencyMs = latencyMs,
        )
        activeListener?.onVerifiedToolExecuted(ToolDispatchSpec("read_active_screen"))
        return mapOf(
            "status" to "ok",
            "package_name" to pkgLabel,
            "element_count" to snapshot.nodes.size,
            "screen_snapshot" to sanitizedSnapshot,
        )
    }

    @Tool(
        description = "Capture a privacy-masked Set-of-Mark annotated screenshot of the active screen with numbered UI element badges for vision reasoning."
    )
    fun capture_annotated_screen(): Map<String, Any?> {
        val stepId = UUID.randomUUID().toString()
        val startNs = System.nanoTime()
        emitStep(
            stepId = stepId,
            title = "Capturing Dual-Eyes screen",
            detail = "Masking sensitive fields and rendering SoM badges...",
            state = AgentStepState.RUNNING,
        )

        val capture = OryonAccessibilityService.captureAnnotatedScreen(context)
        val latencyMs = elapsedMsSince(startNs)

        when (capture.status) {
            "accessibility_disabled" -> {
                emitStep(
                    stepId = stepId,
                    title = "Waiting for your approval",
                    detail = "Enable Oryon Screen Assistant in Accessibility settings",
                    state = AgentStepState.WAITING_APPROVAL,
                    latencyMs = latencyMs,
                )
                activeListener?.onAccessibilityOnboardingNeeded()
                return mapOf(
                    "status" to "accessibility_disabled",
                    "message" to "Oryon Screen Assistant accessibility service is disabled. Prompted onboarding so the user can enable it.",
                )
            }
            "protected_window" -> {
                emitStep(
                    stepId = stepId,
                    title = "Dual-Eyes capture blocked",
                    detail = "${capture.message} · ${latencyMs} ms",
                    state = AgentStepState.PAUSED,
                    latencyMs = latencyMs,
                )
                return mapOf(
                    "status" to "protected_window",
                    "message" to capture.message,
                )
            }
            "ok" -> {
                val pkgLabel = capture.snapshot.packageName.ifBlank { "foreground app" }
                val sanitizedSnapshot = UntrustedObservationSanitizer.wrap(
                    sourceLabel = "screen:$pkgLabel",
                    rawText = capture.snapshot.toCompactPromptText(),
                )
                emitStep(
                    stepId = stepId,
                    title = "Verified · Dual-Eyes SoM ready",
                    detail = "${capture.snapshot.nodes.size} UI badges · ${capture.redactedSensitiveCount} masked · ${latencyMs} ms",
                    state = AgentStepState.VERIFIED,
                    latencyMs = latencyMs,
                )
                activeListener?.onVerifiedToolExecuted(ToolDispatchSpec("capture_annotated_screen"))
                return mapOf(
                    "status" to "ok",
                    "package_name" to pkgLabel,
                    "element_count" to capture.snapshot.nodes.size,
                    "redacted_count" to capture.redactedSensitiveCount,
                    "image_path" to capture.imagePath.orEmpty(),
                    "screen_snapshot" to sanitizedSnapshot,
                    "message" to capture.message,
                )
            }
            else -> {
                emitStep(
                    stepId = stepId,
                    title = "Dual-Eyes capture unavailable",
                    detail = "${capture.message} · ${latencyMs} ms",
                    state = AgentStepState.PAUSED,
                    latencyMs = latencyMs,
                )
                return mapOf(
                    "status" to capture.status,
                    "message" to capture.message,
                )
            }
        }
    }

    @Tool(
        description = "Set a local alarm in Android Clock for the requested 24-hour time (hour 0-23, minute 0-59) and label."
    )
    fun set_alarm(
        @ToolParam(description = "Hour of day in 24-hour format (0 to 23).") hour: Int,
        @ToolParam(description = "Minute of hour (0 to 59).") minute: Int,
        @ToolParam(description = "Short alarm label; pass empty string for default.") label: String = "Oryon Alarm",
    ): Map<String, Any?> {
        val cleanHour = hour.coerceIn(0, 23)
        val cleanMinute = minute.coerceIn(0, 59)
        val cleanLabel = label.trim().take(60).ifBlank { "Oryon Alarm" }
        val timeLabel = String.format(Locale.US, "%02d:%02d", cleanHour, cleanMinute)

        val stepId = UUID.randomUUID().toString()
        val startNs = System.nanoTime()
        emitStep(
            stepId = stepId,
            title = "Setting local alarm",
            detail = "$timeLabel · $cleanLabel",
            state = AgentStepState.RUNNING,
        )

        val silentIntent = Intent(AlarmClock.ACTION_SET_ALARM).apply {
            putExtra(AlarmClock.EXTRA_HOUR, cleanHour)
            putExtra(AlarmClock.EXTRA_MINUTES, cleanMinute)
            putExtra(AlarmClock.EXTRA_MESSAGE, cleanLabel)
            putExtra(AlarmClock.EXTRA_SKIP_UI, true)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        val (silentOk, silentErr) = launchExternalActivityVerified(
            intent = silentIntent,
            expectForegroundTransition = false,
            settleMs = 0L,
        )

        val uiFallbackOk: Boolean
        val finalErr: String?
        if (silentOk) {
            uiFallbackOk = false
            finalErr = null
        } else {
            val uiIntent = Intent(AlarmClock.ACTION_SET_ALARM).apply {
                putExtra(AlarmClock.EXTRA_HOUR, cleanHour)
                putExtra(AlarmClock.EXTRA_MINUTES, cleanMinute)
                putExtra(AlarmClock.EXTRA_MESSAGE, cleanLabel)
                putExtra(AlarmClock.EXTRA_SKIP_UI, false)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            val (uiOk, uiErr) = launchExternalActivityVerified(
                intent = uiIntent,
                expectForegroundTransition = true,
                settleMs = 250L,
            )
            uiFallbackOk = uiOk
            finalErr = uiErr ?: silentErr
        }

        val finalOk = silentOk || uiFallbackOk
        val latencyMs = elapsedMsSince(startNs)
        if (!finalOk) {
            val msg = finalErr ?: "Could not open Android Clock to set an alarm."
            emitStep(
                stepId = stepId,
                title = "Paused / Not attempted",
                detail = "$msg · ${latencyMs} ms",
                state = AgentStepState.PAUSED,
                latencyMs = latencyMs,
            )
            return mapOf(
                "status" to "error",
                "message" to msg,
            )
        }

        val change = VerifiedChangeRecord(
            id = UUID.randomUUID().toString(),
            kind = UndoableChangeKind.ALARM,
            title = "Alarm · $timeLabel",
            detail = "Label: $cleanLabel",
            statusNote = if (silentOk) "Applied via Clock" else "Opened Clock confirmation",
            canUndo = true,
            alarmHour = cleanHour,
            alarmMinute = cleanMinute,
            alarmLabel = cleanLabel,
        )
        activeListener?.onVerifiedChangeRecorded(change)
        emitStep(
            stepId = stepId,
            title = if (silentOk) "Verified · Alarm set" else "Opened Clock confirmation",
            detail = "$timeLabel ($cleanLabel) · ${latencyMs} ms",
            state = AgentStepState.VERIFIED,
            latencyMs = latencyMs,
        )
        activeListener?.onVerifiedToolExecuted(
            ToolDispatchSpec(
                "set_alarm",
                mapOf(
                    "hour" to cleanHour.toString(),
                    "minute" to cleanMinute.toString(),
                    "label" to cleanLabel,
                ),
            )
        )
        return mapOf(
            "status" to "ok",
            "time" to timeLabel,
            "hour" to cleanHour,
            "minute" to cleanMinute,
            "label" to cleanLabel,
        )
    }

    @Tool(
        description = "Enable (true) or disable (false) Do Not Disturb mode on this Android device cleanly while saving the prior mode for Undo."
    )
    fun set_do_not_disturb(
        @ToolParam(description = "True to turn on Priority Do Not Disturb, false to restore all notifications.") enabled: Boolean,
    ): Map<String, Any?> {
        val stepId = UUID.randomUUID().toString()
        val startNs = System.nanoTime()
        emitStep(
            stepId = stepId,
            title = "Updating Do Not Disturb",
            detail = if (enabled) "Switching to Priority only..." else "Restoring All notifications...",
            state = AgentStepState.RUNNING,
        )

        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
        if (nm == null) {
            val latencyMs = elapsedMsSince(startNs)
            emitStep(
                stepId = stepId,
                title = "Paused / Not attempted",
                detail = "NotificationManager unavailable · ${latencyMs} ms",
                state = AgentStepState.PAUSED,
                latencyMs = latencyMs,
            )
            return mapOf("status" to "error", "message" to "NotificationManager is unavailable.")
        }

        if (!nm.isNotificationPolicyAccessGranted) {
            val latencyMs = elapsedMsSince(startNs)
            emitStep(
                stepId = stepId,
                title = "Waiting for your approval",
                detail = "Grant Do Not Disturb access in Android settings",
                state = AgentStepState.WAITING_APPROVAL,
                latencyMs = latencyMs,
            )
            openNotificationPolicySettings(context)
            return mapOf(
                "status" to "permission_required",
                "message" to "Do Not Disturb access is not granted yet. Opened Android Notification Policy settings for the user.",
            )
        }

        val previousFilter = nm.currentInterruptionFilter
        val targetFilter = if (enabled) {
            NotificationManager.INTERRUPTION_FILTER_PRIORITY
        } else {
            NotificationManager.INTERRUPTION_FILTER_ALL
        }

        val applied = runCatching {
            nm.setInterruptionFilter(targetFilter)
        }.isSuccess
        val latencyMs = elapsedMsSince(startNs)

        if (!applied) {
            emitStep(
                stepId = stepId,
                title = "Paused / Not attempted",
                detail = "Failed updating interruption filter · ${latencyMs} ms",
                state = AgentStepState.PAUSED,
                latencyMs = latencyMs,
            )
            return mapOf("status" to "error", "message" to "Android denied changing Do Not Disturb filter.")
        }

        val prevLabel = dndFilterLabel(previousFilter)
        val currLabel = dndFilterLabel(targetFilter)
        val change = VerifiedChangeRecord(
            id = UUID.randomUUID().toString(),
            kind = UndoableChangeKind.DND,
            title = if (enabled) "Do Not Disturb: Priority only" else "Do Not Disturb: Off",
            detail = "Previous: $prevLabel",
            statusNote = "Applied locally",
            canUndo = previousFilter != targetFilter,
            previousDndFilter = previousFilter,
        )
        activeListener?.onVerifiedChangeRecorded(change)
        emitStep(
            stepId = stepId,
            title = "Verified · Do Not Disturb",
            detail = "$currLabel · ${latencyMs} ms",
            state = AgentStepState.VERIFIED,
            latencyMs = latencyMs,
        )
        activeListener?.onVerifiedToolExecuted(
            ToolDispatchSpec("set_do_not_disturb", mapOf("enabled" to enabled.toString()))
        )
        return mapOf(
            "status" to "ok",
            "dnd_enabled" to enabled,
            "previous_filter" to prevLabel,
            "current_filter" to currLabel,
        )
    }

    @Tool(
        description = "Prepare an SMS message draft for a recipient and request explicit user confirmation in the Confirm Phone Action sheet before handing off to Messages. Never sends automatically."
    )
    fun prepare_sms_draft(
        @ToolParam(description = "Recipient phone number or contact name.") recipient: String,
        @ToolParam(description = "SMS message body text to prepare.") message: String,
    ): Map<String, Any?> {
        val cleanRecipient = recipient.trim().take(120)
        val cleanMessage = message.trim().take(1000)
        if (cleanRecipient.isEmpty() || cleanMessage.isEmpty()) {
            return mapOf(
                "status" to "invalid_arguments",
                "message" to "Both recipient and message are required to prepare an SMS draft.",
            )
        }

        val stepId = UUID.randomUUID().toString()
        val startNs = System.nanoTime()
        val approved = consumeBatchExternalApproval("prepare_sms_draft") || requestUserConfirmation(
            stepId = stepId,
            action = "Send SMS",
            recipient = cleanRecipient,
            message = cleanMessage,
            risk = "External",
            waitingDetail = "Confirm SMS draft to $cleanRecipient",
        )

        val latencyMs = elapsedMsSince(startNs)
        if (!approved) {
            emitStep(
                stepId = stepId,
                title = "Paused / Not attempted",
                detail = "Cancelled or dismissed SMS draft · ${latencyMs} ms",
                state = AgentStepState.PAUSED,
                latencyMs = latencyMs,
            )
            activeListener?.onVerifiedChangeRecorded(
                VerifiedChangeRecord(
                    id = UUID.randomUUID().toString(),
                    kind = UndoableChangeKind.SMS_DRAFT,
                    title = "SMS to $cleanRecipient",
                    detail = cleanMessage.take(120),
                    statusNote = "Paused / Not attempted",
                    canUndo = false,
                )
            )
            return mapOf(
                "status" to "paused_not_attempted",
                "recipient" to cleanRecipient,
                "message" to "Action paused and not attempted because user did not approve it.",
            )
        }

        val smsIntent = Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:${Uri.encode(cleanRecipient)}")).apply {
            putExtra("sms_body", cleanMessage)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        val (handoffOk, handoffErr) = launchExternalActivityVerified(
            intent = smsIntent,
            expectForegroundTransition = true,
            settleMs = 250L,
        )

        val finalLatencyMs = elapsedMsSince(startNs)
        if (!handoffOk) {
            val detailMsg = handoffErr ?: "Approved, but target Messages app was closed or unavailable."
            emitStep(
                stepId = stepId,
                title = "Paused / Not attempted",
                detail = "$detailMsg · ${finalLatencyMs} ms",
                state = AgentStepState.PAUSED,
                latencyMs = finalLatencyMs,
            )
            activeListener?.onVerifiedChangeRecorded(
                VerifiedChangeRecord(
                    id = UUID.randomUUID().toString(),
                    kind = UndoableChangeKind.SMS_DRAFT,
                    title = "SMS to $cleanRecipient",
                    detail = cleanMessage.take(120),
                    statusNote = "Paused / Not attempted",
                    canUndo = false,
                )
            )
            return mapOf(
                "status" to "paused_not_attempted",
                "message" to detailMsg,
            )
        }

        activeListener?.onVerifiedChangeRecorded(
            VerifiedChangeRecord(
                id = UUID.randomUUID().toString(),
                kind = UndoableChangeKind.SMS_DRAFT,
                title = "SMS draft · $cleanRecipient",
                detail = cleanMessage.take(120),
                statusNote = "Approved · Opened in Messages",
                canUndo = false,
            )
        )
        emitStep(
            stepId = stepId,
            title = "Verified · SMS draft opened",
            detail = "Handed off to Messages · ${finalLatencyMs} ms",
            state = AgentStepState.VERIFIED,
            latencyMs = finalLatencyMs,
        )
        activeListener?.onVerifiedToolExecuted(
            ToolDispatchSpec(
                "prepare_sms_draft",
                mapOf("recipient" to cleanRecipient, "message" to cleanMessage),
            )
        )
        return mapOf(
            "status" to "ok",
            "recipient" to cleanRecipient,
            "message" to "Draft approved by user and opened in Android Messages.",
        )
    }

    @Tool(
        description = "Read exact local device telemetry: current local date and time, battery percentage and charging state, free/total RAM, free storage, thermal status, DND mode, and Accessibility service status."
    )
    fun get_device_status(): Map<String, Any?> {
        val stepId = UUID.randomUUID().toString()
        val startNs = System.nanoTime()
        emitStep(
            stepId = stepId,
            title = "Reading device status",
            detail = "Checking battery, RAM, thermal & local clock...",
            state = AgentStepState.RUNNING,
        )

        val now = Date()
        val localTime = SimpleDateFormat("HH:mm:ss", Locale.getDefault()).format(now)
        val localDate = SimpleDateFormat("EEE, yyyy-MM-dd", Locale.getDefault()).format(now)
        val tzName = TimeZone.getDefault().id

        val battIntent = runCatching {
            context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        }.getOrNull()
        val level = battIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = battIntent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val bm = context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
        val batteryPct = if (level >= 0 && scale > 0) {
            (level * 100) / scale
        } else {
            bm?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY) ?: -1
        }
        val battStatus = battIntent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val chargingState = when (battStatus) {
            BatteryManager.BATTERY_STATUS_CHARGING -> "Charging"
            BatteryManager.BATTERY_STATUS_FULL -> "Full"
            BatteryManager.BATTERY_STATUS_DISCHARGING -> "Discharging"
            BatteryManager.BATTERY_STATUS_NOT_CHARGING -> "Not charging"
            else -> "Unknown"
        }
        val battTempTenths = battIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1
        val battTempC = if (battTempTenths > 0) battTempTenths / 10.0 else null

        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(memInfo)
        val totalRamGb = memInfo.totalMem / (1024.0 * 1024.0 * 1024.0)
        val availRamGb = memInfo.availMem / (1024.0 * 1024.0 * 1024.0)
        val usedRamGb = (totalRamGb - availRamGb).coerceAtLeast(0.0)

        val stat = StatFs(context.filesDir.absolutePath)
        val freeStorageGb = (stat.availableBlocksLong * stat.blockSizeLong) / (1024.0 * 1024.0 * 1024.0)

        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val thermalLabel = when (pm?.currentThermalStatus ?: PowerManager.THERMAL_STATUS_NONE) {
            PowerManager.THERMAL_STATUS_LIGHT -> "Light"
            PowerManager.THERMAL_STATUS_MODERATE -> "Moderate"
            PowerManager.THERMAL_STATUS_SEVERE -> "Severe"
            PowerManager.THERMAL_STATUS_CRITICAL -> "Critical"
            PowerManager.THERMAL_STATUS_EMERGENCY -> "Emergency"
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "Shutdown"
            else -> "Nominal"
        }

        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
        val dndLabel = nm?.currentInterruptionFilter?.let(::dndFilterLabel) ?: "Unknown"
        val accessibilityEnabled = OryonAccessibilityService.isServiceEnabled(context)

        val latencyMs = elapsedMsSince(startNs)
        emitStep(
            stepId = stepId,
            title = "Verified · Device status",
            detail = "${batteryPct}% ($chargingState) · $localTime · ${latencyMs} ms",
            state = AgentStepState.VERIFIED,
            latencyMs = latencyMs,
        )
        activeListener?.onVerifiedToolExecuted(ToolDispatchSpec("get_device_status"))

        return mapOf(
            "local_date" to localDate,
            "local_time" to localTime,
            "timezone" to tzName,
            "battery_percent" to batteryPct,
            "charging_status" to chargingState,
            "battery_temp_celsius" to battTempC,
            "used_ram_gb" to String.format(Locale.US, "%.2f", usedRamGb),
            "available_ram_gb" to String.format(Locale.US, "%.2f", availRamGb),
            "total_ram_gb" to String.format(Locale.US, "%.2f", totalRamGb),
            "free_storage_gb" to String.format(Locale.US, "%.1f", freeStorageGb),
            "thermal_status" to thermalLabel,
            "dnd_mode" to dndLabel,
            "accessibility_enabled" to accessibilityEnabled,
        )
    }

    @Tool(
        description = "Deterministically evaluate arithmetic or percentage math expressions such as '(2450 * 0.18)', '18% of 2450', or 'sqrt(144) + 3^2'."
    )
    fun calculate_math(
        @ToolParam(description = "Mathematical expression to evaluate.") expression: String,
    ): Map<String, Any?> {
        val stepId = UUID.randomUUID().toString()
        val startNs = System.nanoTime()
        emitStep(
            stepId = stepId,
            title = "Computing deterministic math",
            detail = expression.trim().take(60),
            state = AgentStepState.RUNNING,
        )

        return try {
            val value = SafeMathEvaluator.evaluate(expression)
            val formatted = SafeMathEvaluator.formatNumber(value)
            val latencyMs = elapsedMsSince(startNs)
            emitStep(
                stepId = stepId,
                title = "Verified · Math check",
                detail = "= $formatted · ${latencyMs} ms",
                state = AgentStepState.VERIFIED,
                latencyMs = latencyMs,
            )
            activeListener?.onVerifiedToolExecuted(
                ToolDispatchSpec("calculate_math", mapOf("expression" to expression.trim()))
            )
            mapOf(
                "status" to "ok",
                "expression" to expression.trim(),
                "result" to formatted,
                "numeric_value" to value,
            )
        } catch (t: Throwable) {
            val latencyMs = elapsedMsSince(startNs)
            emitStep(
                stepId = stepId,
                title = "Paused / Not attempted",
                detail = "Invalid expression · ${latencyMs} ms",
                state = AgentStepState.PAUSED,
                latencyMs = latencyMs,
            )
            mapOf(
                "status" to "error",
                "expression" to expression.trim(),
                "message" to (t.message ?: "Unable to evaluate expression"),
            )
        }
    }

    @Tool(
        description = "Turn the device camera flashlight (torch) on (true) or off (false) with an Undo receipt."
    )
    fun toggle_flashlight(
        @ToolParam(description = "True to turn the flashlight on, false to turn it off.") enabled: Boolean,
    ): Map<String, Any?> {
        val stepId = UUID.randomUUID().toString()
        val startNs = System.nanoTime()
        emitStep(
            stepId = stepId,
            title = if (enabled) "Turning flashlight on" else "Turning flashlight off",
            detail = "Accessing local CameraManager torch...",
            state = AgentStepState.RUNNING,
        )

        val cm = context.getSystemService(Context.CAMERA_SERVICE) as? CameraManager
        if (cm == null) {
            val latencyMs = elapsedMsSince(startNs)
            emitStep(stepId, "Paused / Not attempted", "CameraManager unavailable · ${latencyMs} ms", AgentStepState.PAUSED, latencyMs)
            return mapOf("status" to "error", "message" to "CameraManager unavailable on this device.")
        }

        val cameraId = try {
            val ids = cm.cameraIdList
            ids.firstOrNull { id ->
                val ch = cm.getCameraCharacteristics(id)
                ch.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true &&
                    ch.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
            } ?: ids.firstOrNull { id ->
                cm.getCameraCharacteristics(id).get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
            }
        } catch (e: CameraAccessException) {
            val latencyMs = elapsedMsSince(startNs)
            val errMsg = "Camera access failed: ${e.message ?: "reason ${e.reason}"}"
            emitStep(stepId, "Paused / Not attempted", "$errMsg · ${latencyMs} ms", AgentStepState.PAUSED, latencyMs)
            return mapOf("status" to "error", "message" to errMsg)
        } catch (t: Throwable) {
            val latencyMs = elapsedMsSince(startNs)
            val errMsg = t.message ?: t.javaClass.simpleName
            emitStep(stepId, "Paused / Not attempted", "$errMsg · ${latencyMs} ms", AgentStepState.PAUSED, latencyMs)
            return mapOf("status" to "error", "message" to errMsg)
        }

        if (cameraId == null) {
            val latencyMs = elapsedMsSince(startNs)
            emitStep(stepId, "Paused / Not attempted", "No hardware flash unit found · ${latencyMs} ms", AgentStepState.PAUSED, latencyMs)
            return mapOf("status" to "error", "message" to "No hardware flashlight available.")
        }

        val torchError: String? = try {
            cm.setTorchMode(cameraId, enabled)
            null
        } catch (e: CameraAccessException) {
            when (e.reason) {
                CameraAccessException.CAMERA_IN_USE -> "Flashlight unavailable: camera is in use by another app."
                CameraAccessException.MAX_CAMERAS_IN_USE -> "Flashlight unavailable: maximum active cameras reached."
                CameraAccessException.CAMERA_DISABLED -> "Flashlight disabled by device policy."
                CameraAccessException.CAMERA_DISCONNECTED -> "Camera flash unit disconnected."
                else -> "CameraAccessException (${e.reason}): ${e.message ?: "Torch unavailable"}"
            }
        } catch (e: SecurityException) {
            e.message ?: "SecurityException: camera torch permission denied."
        } catch (e: IllegalArgumentException) {
            e.message ?: "Torch not supported on camera $cameraId."
        } catch (t: Throwable) {
            t.message ?: t.javaClass.simpleName
        }

        val latencyMs = elapsedMsSince(startNs)
        if (torchError != null) {
            emitStep(stepId, "Paused / Not attempted", "$torchError · ${latencyMs} ms", AgentStepState.PAUSED, latencyMs)
            return mapOf("status" to "error", "message" to torchError)
        }

        activeListener?.onVerifiedChangeRecorded(
            VerifiedChangeRecord(
                id = UUID.randomUUID().toString(),
                kind = UndoableChangeKind.FLASHLIGHT,
                title = if (enabled) "Flashlight: On" else "Flashlight: Off",
                detail = "Hardware torch (camera $cameraId)",
                statusNote = "Applied locally",
                canUndo = true,
                flashlightCameraId = cameraId,
                previousTorchEnabled = !enabled,
            )
        )
        emitStep(
            stepId = stepId,
            title = "Verified · Flashlight ${if (enabled) "on" else "off"}",
            detail = "Torch set via CameraManager · ${latencyMs} ms",
            state = AgentStepState.VERIFIED,
            latencyMs = latencyMs,
        )
        activeListener?.onVerifiedToolExecuted(
            ToolDispatchSpec("toggle_flashlight", mapOf("enabled" to enabled.toString()))
        )
        return mapOf(
            "status" to "ok",
            "flashlight_enabled" to enabled,
            "camera_id" to cameraId,
        )
    }

    private data class LaunchAppCandidate(
        val label: String,
        val packageName: String,
        val activityName: String,
        val score: Int,
    )

    private fun resolveBestLaunchableApp(cleanQuery: String): Pair<LaunchAppCandidate?, List<String>> {
        val pm = context.packageManager
        val mainIntent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        val resolved = runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                pm.queryIntentActivities(mainIntent, PackageManager.ResolveInfoFlags.of(0L))
            } else {
                @Suppress("DEPRECATION")
                pm.queryIntentActivities(mainIntent, 0)
            }
        }.getOrDefault(emptyList())

        val normQuery = cleanQuery.lowercase(Locale.US)
        val queryTokens = normQuery.split(Regex("\\s+")).filter { it.isNotEmpty() }
        val allowSelf = normQuery.contains("oryon")

        val candidates = resolved.mapNotNull { info ->
            val actInfo = info.activityInfo ?: return@mapNotNull null
            val pkg = actInfo.packageName ?: return@mapNotNull null
            if (!allowSelf && pkg == context.packageName) return@mapNotNull null
            val label = info.loadLabel(pm).toString().trim().ifBlank { pkg }
            val normLabel = label.lowercase(Locale.US)
            val normPkg = pkg.lowercase(Locale.US)
            val score = when {
                normLabel == normQuery -> 100
                normLabel.startsWith(normQuery) -> 85
                normLabel.contains(normQuery) -> 70
                queryTokens.isNotEmpty() && queryTokens.all { tok -> normLabel.contains(tok) } -> 60
                normPkg.contains(normQuery) -> 45
                queryTokens.isNotEmpty() && queryTokens.any { tok -> tok.length >= 3 && (normLabel.contains(tok) || normPkg.contains(tok)) } -> 25
                else -> 0
            }
            LaunchAppCandidate(label = label, packageName = pkg, activityName = actInfo.name, score = score)
        }

        val best = candidates.filter { it.score > 0 }.maxWithOrNull(
            compareBy<LaunchAppCandidate> { it.score }.thenByDescending { -it.label.length },
        )
        val availableSample = candidates.map {
            UntrustedObservationSanitizer.sanitizeText(it.label, 80)
        }.distinct().sorted().take(15)
        return best to availableSample
    }

    /**
     * Direct foreground launcher used by verified [AutonomousTaskRunner] sessions after
     * upfront user confirmation of `/do`.
     */
    fun openAppByName(appName: String): Boolean {
        val cleanQuery = appName.trim()
        if (cleanQuery.isEmpty()) return false
        val (best, _) = resolveBestLaunchableApp(cleanQuery)
        if (best == null) return false
        val launchIntent = context.packageManager.getLaunchIntentForPackage(best.packageName)
            ?: Intent(Intent.ACTION_MAIN).apply {
                addCategory(Intent.CATEGORY_LAUNCHER)
                component = ComponentName(best.packageName, best.activityName)
            }
        launchIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        val (launchOk, _) = launchExternalActivityVerified(
            intent = launchIntent,
            expectedPackage = best.packageName,
            expectForegroundTransition = true,
            settleMs = 600L,
        )
        return launchOk
    }

    @Tool(
        description = "Find and launch an installed Android application by name (e.g. 'Clock', 'WhatsApp', 'YouTube', 'Settings', 'Chrome')."
    )
    fun open_app(
        @ToolParam(description = "Human-readable name of the installed app to open.") app_name: String,
    ): Map<String, Any?> {
        val cleanQuery = app_name.trim()
        val stepId = UUID.randomUUID().toString()
        val startNs = System.nanoTime()
        emitStep(
            stepId = stepId,
            title = "Opening app",
            detail = cleanQuery.ifBlank { "Resolving launcher..." },
            state = AgentStepState.RUNNING,
        )
        if (cleanQuery.isEmpty()) {
            val latencyMs = elapsedMsSince(startNs)
            emitStep(stepId, "Paused / Not attempted", "Missing app_name · ${latencyMs} ms", AgentStepState.PAUSED, latencyMs)
            return mapOf("status" to "invalid_arguments", "message" to "app_name is required.")
        }

        val pm = context.packageManager
        val (best, availableSample) = resolveBestLaunchableApp(cleanQuery)

        if (best == null) {
            val latencyMs = elapsedMsSince(startNs)
            emitStep(
                stepId = stepId,
                title = "Paused / Not attempted",
                detail = "'$cleanQuery' not installed · ${latencyMs} ms",
                state = AgentStepState.PAUSED,
                latencyMs = latencyMs,
            )
            return mapOf(
                "status" to "not_found",
                "requested" to cleanQuery,
                "message" to "No launchable app matched '$cleanQuery'.",
                "sample_installed_apps" to availableSample,
            )
        }

        val safeLabel = UntrustedObservationSanitizer.sanitizeText(best.label, 120)
        val approved = consumeBatchExternalApproval("open_app") || requestUserConfirmation(
            stepId = stepId,
            action = "Open App",
            recipient = safeLabel,
            message = "Launch installed package ${best.packageName}",
            risk = "External",
            waitingDetail = "Confirm opening $safeLabel",
        )
        if (!approved) {
            val latencyMs = elapsedMsSince(startNs)
            emitStep(
                stepId = stepId,
                title = "Paused / Not attempted",
                detail = "Cancelled launching $safeLabel · ${latencyMs} ms",
                state = AgentStepState.PAUSED,
                latencyMs = latencyMs,
            )
            return mapOf(
                "status" to "paused_not_attempted",
                "app_label" to safeLabel,
                "message" to "Action paused and not attempted because user did not approve opening $safeLabel.",
            )
        }

        val launchIntent = pm.getLaunchIntentForPackage(best.packageName)
            ?: Intent(Intent.ACTION_MAIN).apply {
                addCategory(Intent.CATEGORY_LAUNCHER)
                component = ComponentName(best.packageName, best.activityName)
            }
        launchIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)

        val (launchOk, launchErr) = launchExternalActivityVerified(
            intent = launchIntent,
            expectedPackage = best.packageName,
            expectForegroundTransition = true,
            settleMs = 450L,
        )
        val latencyMs = elapsedMsSince(startNs)
        if (!launchOk) {
            val errMsg = launchErr ?: "Android blocked launching $safeLabel."
            emitStep(stepId, "Paused / Not attempted", "$errMsg · ${latencyMs} ms", AgentStepState.PAUSED, latencyMs)
            return mapOf("status" to "error", "message" to errMsg)
        }

        emitStep(
            stepId = stepId,
            title = "Verified · Opened $safeLabel",
            detail = "${best.packageName} · ${latencyMs} ms",
            state = AgentStepState.VERIFIED,
            latencyMs = latencyMs,
        )
        activeListener?.onVerifiedToolExecuted(
            ToolDispatchSpec("open_app", mapOf("app_name" to cleanQuery))
        )
        return mapOf(
            "status" to "ok",
            "app_label" to safeLabel,
            "package_name" to best.packageName,
        )
    }

    @Tool(
        description = "Click a visible interactive element by its numeric index [N] from the latest read_active_screen snapshot after user approval, wait for UI settle, and return the updated screen snapshot."
    )
    fun click_element(
        @ToolParam(description = "Zero-based index [N] of the element from read_active_screen.") index: Int,
    ): Map<String, Any?> {
        if (!OryonAccessibilityService.isServiceEnabled(context)) {
            val stepId = UUID.randomUUID().toString()
            emitStep(
                stepId = stepId,
                title = "Waiting for your approval",
                detail = "Enable Oryon Screen Assistant in Accessibility settings",
                state = AgentStepState.WAITING_APPROVAL,
            )
            activeListener?.onAccessibilityOnboardingNeeded()
            return mapOf(
                "status" to "accessibility_disabled",
                "message" to "Oryon Screen Assistant accessibility service is disabled. Prompted the onboarding sheet so the user can turn it on.",
            )
        }
        val (target, precheckErr) = OryonAccessibilityService.verifyPinnedTarget(index, requireEditable = false)
        if (target == null) {
            val msg = precheckErr ?: "Element [$index] is unavailable or failed verification."
            emitStep(
                stepId = UUID.randomUUID().toString(),
                title = "Paused / Not attempted",
                detail = msg,
                state = AgentStepState.PAUSED,
            )
            return mapOf("status" to "failed", "clicked_index" to index, "message" to msg)
        }
        val targetDesc = if (target.label.isNotBlank()) {
            "[${target.index}] ${target.role} \"${target.label.take(80)}\""
        } else {
            "[${target.index}] ${target.role}"
        }
        val confirmStepId = UUID.randomUUID().toString()
        val approved = consumeBatchExternalApproval("click_element") || requestUserConfirmation(
            stepId = confirmStepId,
            action = "Tap UI Element",
            recipient = target.packageName.ifBlank { "Foreground app" },
            message = "Tap $targetDesc",
            risk = "External",
            waitingDetail = "Confirm tapping $targetDesc",
        )
        if (!approved) {
            emitStep(
                stepId = confirmStepId,
                title = "Paused / Not attempted",
                detail = "Cancelled tap on $targetDesc",
                state = AgentStepState.PAUSED,
            )
            return mapOf(
                "status" to "paused_not_attempted",
                "clicked_index" to index,
                "message" to "Action paused and not attempted because user did not approve tapping $targetDesc.",
            )
        }
        return performScreenMutationAndObserve(
            runningTitle = "Tapping screen element",
            runningDetail = "Invoking click on [$index]...",
            verifiedTitle = "Verified · Tapped [$index]",
            failedDetail = "Could not click element [$index]",
            settleDelayMs = 450L,
            extraFields = mapOf("clicked_index" to index),
            verifiedSpec = ToolDispatchSpec("click_element", mapOf("index" to index.toString())),
            verifyUiChange = true,
            actionSummaryForVerifier = "Tap $targetDesc",
        ) {
            OryonAccessibilityService.performClickByIndex(index)
        }
    }

    @Tool(
        description = "Type text into an input field by its numeric index [N] from read_active_screen after user approval, wait briefly, and return the updated screen snapshot."
    )
    fun type_text(
        @ToolParam(description = "Zero-based index [N] of the editable input element.") index: Int,
        @ToolParam(description = "Text string to type into the field.") text: String,
    ): Map<String, Any?> {
        if (!OryonAccessibilityService.isServiceEnabled(context)) {
            val stepId = UUID.randomUUID().toString()
            emitStep(
                stepId = stepId,
                title = "Waiting for your approval",
                detail = "Enable Oryon Screen Assistant in Accessibility settings",
                state = AgentStepState.WAITING_APPROVAL,
            )
            activeListener?.onAccessibilityOnboardingNeeded()
            return mapOf(
                "status" to "accessibility_disabled",
                "message" to "Oryon Screen Assistant accessibility service is disabled. Prompted the onboarding sheet so the user can turn it on.",
            )
        }
        val (target, precheckErr) = OryonAccessibilityService.verifyPinnedTarget(index, requireEditable = true)
        if (target == null) {
            val msg = precheckErr ?: "Element [$index] is not an editable non-sensitive field."
            emitStep(
                stepId = UUID.randomUUID().toString(),
                title = "Paused / Not attempted",
                detail = msg,
                state = AgentStepState.PAUSED,
            )
            return mapOf("status" to "failed", "index" to index, "target_index" to index, "message" to msg)
        }
        val targetDesc = if (target.label.isNotBlank()) {
            "[${target.index}] ${target.role} \"${target.label.take(60)}\""
        } else {
            "[${target.index}] ${target.role}"
        }
        val confirmStepId = UUID.randomUUID().toString()
        val approved = consumeBatchExternalApproval("type_text") || requestUserConfirmation(
            stepId = confirmStepId,
            action = "Type Text",
            recipient = target.packageName.ifBlank { "Foreground app" },
            message = "Into $targetDesc: \"${text.take(200)}\"",
            risk = "External",
            waitingDetail = "Confirm typing into $targetDesc",
        )
        if (!approved) {
            emitStep(
                stepId = confirmStepId,
                title = "Paused / Not attempted",
                detail = "Cancelled text input into $targetDesc",
                state = AgentStepState.PAUSED,
            )
            return mapOf(
                "status" to "paused_not_attempted",
                "index" to index,
                "target_index" to index,
                "message" to "Action paused and not attempted because user did not approve typing into $targetDesc.",
            )
        }
        return performScreenMutationAndObserve(
            runningTitle = "Typing into [$index]",
            runningDetail = "\"${text.take(40)}\"",
            verifiedTitle = "Verified · Typed into [$index]",
            failedDetail = "Element [$index] is not editable or protected",
            settleDelayMs = 300L,
            extraFields = mapOf("index" to index, "target_index" to index, "typed_text" to text),
            verifiedSpec = ToolDispatchSpec(
                "type_text",
                mapOf("index" to index.toString(), "text" to text),
            ),
            verifyUiChange = true,
            actionSummaryForVerifier = "Type into $targetDesc",
        ) {
            OryonAccessibilityService.performTypeTextByIndex(index, text)
        }
    }

    @Tool(
        description = "Scroll the active foreground screen 'down' or 'up' and return the updated screen snapshot."
    )
    fun scroll_screen(
        @ToolParam(description = "Scroll direction: 'down' or 'up'.") direction: String = "down",
    ): Map<String, Any?> {
        val cleanDir = if (direction.trim().lowercase(Locale.US) in setOf("up", "backward", "prev")) {
            "up"
        } else {
            "down"
        }
        return performScreenMutationAndObserve(
            runningTitle = "Scrolling $cleanDir",
            runningDetail = "Dispatching accessibility scroll...",
            verifiedTitle = "Verified · Scrolled $cleanDir",
            failedDetail = "Screen did not scroll $cleanDir",
            settleDelayMs = 350L,
            extraFields = mapOf("direction" to cleanDir),
            verifiedSpec = ToolDispatchSpec("scroll_screen", mapOf("direction" to cleanDir)),
        ) {
            OryonAccessibilityService.performScroll(cleanDir)
        }
    }

    @Tool(
        description = "Press Android global Back button via Accessibility and return the updated screen snapshot."
    )
    fun press_back(): Map<String, Any?> = performScreenMutationAndObserve(
        runningTitle = "Navigating Back",
        runningDetail = "Invoking GLOBAL_ACTION_BACK...",
        verifiedTitle = "Verified · Pressed Back",
        failedDetail = "Global Back action failed",
        settleDelayMs = 350L,
        verifiedSpec = ToolDispatchSpec("press_back"),
    ) {
        OryonAccessibilityService.performGlobalBack()
    }

    @Tool(
        description = "Press Android global Home button via Accessibility and return the updated home screen snapshot."
    )
    fun press_home(): Map<String, Any?> = performScreenMutationAndObserve(
        runningTitle = "Returning Home",
        runningDetail = "Invoking GLOBAL_ACTION_HOME...",
        verifiedTitle = "Verified · Returned Home",
        failedDetail = "Global Home action failed",
        settleDelayMs = 450L,
        verifiedSpec = ToolDispatchSpec("press_home"),
    ) {
        OryonAccessibilityService.performGlobalHome()
    }

    private fun performScreenMutationAndObserve(
        runningTitle: String,
        runningDetail: String,
        verifiedTitle: String,
        failedDetail: String,
        settleDelayMs: Long,
        extraFields: Map<String, Any?> = emptyMap(),
        verifiedSpec: ToolDispatchSpec? = null,
        verifyUiChange: Boolean = false,
        actionSummaryForVerifier: String = runningTitle,
        action: () -> Pair<Boolean, String>,
    ): Map<String, Any?> {
        val stepId = UUID.randomUUID().toString()
        val startNs = System.nanoTime()
        emitStep(stepId, runningTitle, runningDetail, AgentStepState.RUNNING)

        if (!OryonAccessibilityService.isServiceEnabled(context)) {
            val latencyMs = elapsedMsSince(startNs)
            emitStep(
                stepId = stepId,
                title = "Waiting for your approval",
                detail = "Enable Oryon Screen Assistant in Accessibility settings",
                state = AgentStepState.WAITING_APPROVAL,
                latencyMs = latencyMs,
            )
            activeListener?.onAccessibilityOnboardingNeeded()
            return mapOf(
                "status" to "accessibility_disabled",
                "message" to "Oryon Screen Assistant accessibility service is disabled. Prompted the onboarding sheet so the user can turn it on.",
            )
        }

        val beforeSnapshot = if (verifyUiChange) {
            runCatching { OryonAccessibilityService.peekActiveScreenSnapshot(context) }.getOrNull()
        } else {
            null
        }
        val (ok, actionMessage) = runCatching(action).getOrElse { err ->
            false to (err.message ?: failedDetail)
        }
        if (ok && settleDelayMs > 0L) {
            runCatching { Thread.sleep(settleDelayMs) }
        }
        val updated = OryonAccessibilityService.readActiveScreenSnapshot(context)
        val verification = if (ok && beforeSnapshot != null) {
            runCatching {
                runBlocking {
                    uiActionVerifier.verifyAction(
                        actionDescription = actionSummaryForVerifier,
                        before = beforeSnapshot,
                        after = updated,
                    )
                }
            }.getOrNull()
        } else {
            null
        }
        val latencyMs = elapsedMsSince(startNs)
        val resolvedMessage = actionMessage.ifBlank { if (ok) "ok" else failedDetail }

        if (!ok) {
            emitStep(
                stepId = stepId,
                title = "Paused / Not attempted",
                detail = "$resolvedMessage · ${latencyMs} ms",
                state = AgentStepState.PAUSED,
                latencyMs = latencyMs,
            )
        } else {
            val detailText = buildString {
                if (verification != null) {
                    append(verification.summary)
                } else {
                    append("${updated.nodes.size} visible element(s)")
                }
                append(" · $latencyMs ms")
            }
            emitStep(
                stepId = stepId,
                title = verifiedTitle,
                detail = detailText,
                state = AgentStepState.VERIFIED,
                latencyMs = latencyMs,
            )
            verifiedSpec?.let { activeListener?.onVerifiedToolExecuted(it) }
        }

        val snapshotPkg = updated.packageName.ifBlank { "foreground_app" }
        return buildMap {
            putAll(extraFields)
            put("status", if (ok) "ok" else "failed")
            put("message", resolvedMessage)
            put("package_name", updated.packageName)
            put("element_count", updated.nodes.size)
            if (verification != null) {
                put("ui_verified", verification.verified)
                put("ui_state_changed", verification.stateChanged)
                put("verification_summary", verification.summary)
                put("verification_confidence", verification.confidence)
            }
            put("updated_snapshot", UntrustedObservationSanitizer.wrap("screen:$snapshotPkg", updated.toCompactPromptText()))
        }
    }

    fun hasBuiltInConfirmationGate(toolName: String): Boolean {
        val canonical = PromptReActAgent.normalizeToolName(toolName)?.first
            ?: toolName.trim().lowercase(Locale.US)
        return canonical in setOf("prepare_sms_draft", "open_app", "click_element", "type_text")
    }

    fun requestExternalActionConfirmation(
        action: String,
        target: String,
        detail: String,
        risk: String = "External",
    ): Boolean {
        val stepId = UUID.randomUUID().toString()
        val startNs = System.nanoTime()
        val approved = requestUserConfirmation(
            stepId = stepId,
            action = action,
            recipient = target,
            message = detail,
            risk = risk,
            waitingDetail = "Confirm $action ($target)",
        )
        val latencyMs = elapsedMsSince(startNs)
        emitStep(
            stepId = stepId,
            title = if (approved) "Approved · $action" else "Paused / Not attempted",
            detail = if (approved) "$target · ${latencyMs} ms" else "Declined $action · ${latencyMs} ms",
            state = if (approved) AgentStepState.VERIFIED else AgentStepState.PAUSED,
            latencyMs = latencyMs,
        )
        return approved
    }

    private fun requestUserConfirmation(
        stepId: String,
        action: String,
        recipient: String,
        message: String,
        risk: String,
        waitingDetail: String,
    ): Boolean {
        val actionId = UUID.randomUUID().toString()
        emitStep(
            stepId = stepId,
            title = "Waiting for your approval",
            detail = waitingDetail,
            state = AgentStepState.WAITING_APPROVAL,
        )
        val pending = PendingPhoneAction(
            id = actionId,
            stepId = stepId,
            action = action,
            recipient = recipient,
            message = message,
            risk = risk,
            deferred = CompletableDeferred(),
        )
        pendingConfirmations[actionId] = pending
        activeListener?.onRequestPhoneConfirmation(pending)

        return try {
            runBlocking {
                withTimeoutOrNull(CONFIRM_TIMEOUT_MS) {
                    pending.deferred.await()
                } ?: false
            }
        } catch (_: Throwable) {
            false
        } finally {
            pending.deferred.complete(false)
            pendingConfirmations.remove(actionId)
            activeListener?.onDismissPhoneConfirmation(actionId)
        }
    }

    private fun isAppInForeground(): Boolean {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return false
        val myPid = Process.myPid()
        return runCatching {
            am.runningAppProcesses?.any { proc ->
                proc.pid == myPid &&
                    proc.importance <= ActivityManager.RunningAppProcessInfo.IMPORTANCE_FOREGROUND
            } == true
        }.getOrDefault(false)
    }

    private fun launchExternalActivityVerified(
        intent: Intent,
        expectedPackage: String? = null,
        expectForegroundTransition: Boolean = true,
        settleMs: Long = 300L,
    ): Pair<Boolean, String?> {
        val pm = context.packageManager
        val resolved = intent.resolveActivity(pm)
            ?: return false to "No Android activity available to handle request."
        val targetPkg = expectedPackage ?: resolved.packageName
        val wasForeground = isAppInForeground()

        runCatching {
            context.startActivity(intent)
        }.onFailure { err ->
            return false to (err.message ?: "Android blocked launching $targetPkg.")
        }

        if (targetPkg == context.packageName && wasForeground) {
            return true to null
        }

        if (expectForegroundTransition && settleMs > 0L) {
            runCatching { Thread.sleep(settleMs) }
        }

        val accessibilityPkg = OryonAccessibilityService.currentFocusedPackageName()
        if (accessibilityPkg != null && accessibilityPkg == targetPkg) {
            return true to null
        }

        if (!wasForeground) {
            return false to "Android Background Activity Launch restriction blocked opening $targetPkg while backgrounded."
        }

        if (expectForegroundTransition && isAppInForeground()) {
            runCatching { Thread.sleep(150L) }
            val retryAcc = OryonAccessibilityService.currentFocusedPackageName()
            if (retryAcc != null && retryAcc != context.packageName) {
                return true to null
            }
            if (isAppInForeground()) {
                return false to "Target activity ($targetPkg) did not enter foreground (blocked or dismissed)."
            }
        }
        return true to null
    }

    private val promptToolHandler = object : OryonToolHandler {
        override fun readActiveScreen(): Map<String, Any?> = read_active_screen()
        override fun clickElement(index: Int): Map<String, Any?> = click_element(index)
        override fun typeText(index: Int, text: String): Map<String, Any?> = type_text(index, text)
        override fun scrollScreen(direction: String): Map<String, Any?> = scroll_screen(direction)
        override fun pressBack(): Map<String, Any?> = press_back()
        override fun pressHome(): Map<String, Any?> = press_home()
        override fun toggleFlashlight(enabled: Boolean): Map<String, Any?> = toggle_flashlight(enabled)
        override fun openApp(appName: String): Map<String, Any?> = open_app(appName)
        override fun setAlarm(hour: Int, minute: Int, label: String): Map<String, Any?> = set_alarm(hour, minute, label)
        override fun setDoNotDisturb(enabled: Boolean): Map<String, Any?> = set_do_not_disturb(enabled)
        override fun prepareSmsDraft(recipient: String, message: String): Map<String, Any?> =
            prepare_sms_draft(recipient, message)
        override fun getDeviceStatus(): Map<String, Any?> = get_device_status()
        override fun calculateMath(expression: String): Map<String, Any?> = calculate_math(expression)
        override fun captureAnnotatedScreen(): Map<String, Any?> = capture_annotated_screen()
    }

    /**
     * Dispatches prompt-driven ReAct JSON tool calls cleanly onto the same verified @Tool handlers
     * when the loaded model runs in Prompt ReAct Agent mode (e.g. non-function-calling GGUF or Gemma .litertlm).
     */
    fun executePromptToolCall(toolName: String, args: JSONObject): String {
        val canonicalName = PromptReActAgent.normalizeToolName(toolName)?.first
            ?: toolName.trim().lowercase(Locale.US)
        if (canonicalName in setOf("prepare_sms_draft", "open_app", "click_element", "type_text")) {
            val resultMap = PromptReActAgent.dispatchParsedToolCall(
                handler = promptToolHandler,
                toolName = canonicalName,
                args = args,
            )
            return JSONObject(resultMap).toString()
        }

        val future = toolExecutionExecutor.submit<Map<String, Any?>> {
            PromptReActAgent.dispatchParsedToolCall(
                handler = promptToolHandler,
                toolName = canonicalName,
                args = args,
            )
        }
        val resultMap: Map<String, Any?> = try {
            future.get(TOOL_EXECUTION_TIMEOUT_MS, TimeUnit.MILLISECONDS)
        } catch (_: TimeoutException) {
            future.cancel(true)
            emitStep(
                stepId = "timeout-${UUID.randomUUID()}",
                title = "Paused · Tool timed out",
                detail = "$canonicalName exceeded 10s execution budget",
                state = AgentStepState.PAUSED,
                latencyMs = TOOL_EXECUTION_TIMEOUT_MS,
            )
            mapOf(
                "status" to "timeout",
                "message" to "Tool '$canonicalName' timed out after 10s.",
            )
        } catch (t: Throwable) {
            mapOf(
                "status" to "error",
                "message" to (t.cause?.message ?: t.message ?: "Tool execution error"),
            )
        }
        return JSONObject(resultMap).toString()
    }

    private fun emitStep(
        stepId: String,
        title: String,
        detail: String,
        state: AgentStepState,
        latencyMs: Long? = null,
    ) {
        activeListener?.onAgentStepUpdate(
            AgentStepUpdate(
                stepId = stepId,
                title = title,
                detail = detail,
                state = state,
                latencyMs = latencyMs,
            )
        )
    }

    private fun elapsedMsSince(startNs: Long): Long =
        ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(1L)
}

/**
 * Deterministic recursive-descent arithmetic evaluator with bounded recursion depth.
 */
internal object SafeMathEvaluator {
    private const val MAX_DEPTH = 48

    fun evaluate(raw: String): Double {
        val normalized = raw
            .replace(",", "")
            .replace("×", "*")
            .replace("÷", "/")
            .replace(Regex("(\\d+(?:\\.\\d+)?)\\s*%\\s+of\\s+", RegexOption.IGNORE_CASE)) { m ->
                "(${m.groupValues[1]} / 100.0) * "
            }
            .trim()
        require(normalized.isNotEmpty() && normalized.length <= 256) {
            "Expression must be 1..256 characters"
        }
        val parser = Parser(normalized)
        val res = parser.parseExpression(0)
        parser.skipWhitespace()
        require(parser.isAtEnd()) { "Unexpected token near index ${parser.pos}" }
        require(res.isFinite()) { "Result is not finite" }
        return res
    }

    fun formatNumber(value: Double): String {
        val clean = if (value == 0.0 || abs(value) < 1e-12) 0.0 else value
        if (clean == 0.0) return "0"
        if (abs(clean) < 1e-6) {
            return String.format(Locale.US, "%.6e", clean)
                .replace(Regex("0+e"), "e")
                .replace(Regex("\\.e"), "e")
                .replace(Regex("e\\+?(-?)0+(\\d)"), "e$1$2")
        }
        val roundedLong = clean.toLong()
        if (abs(clean - roundedLong.toDouble()) < 1e-10 && abs(clean) < 9e15) {
            return roundedLong.toString()
        }
        val formatted = String.format(Locale.US, "%.8f", clean)
            .trimEnd('0')
            .trimEnd('.')
        return if (formatted.isEmpty() || formatted == "-0" || formatted == "-") "0" else formatted
    }

    private class Parser(private val s: String) {
        var pos = 0

        fun isAtEnd(): Boolean = pos >= s.length

        fun skipWhitespace() {
            while (pos < s.length && s[pos].isWhitespace()) pos++
        }

        private fun matchChar(ch: Char): Boolean {
            skipWhitespace()
            if (pos < s.length && s[pos] == ch) {
                pos++
                return true
            }
            return false
        }

        fun parseExpression(depth: Int): Double {
            require(depth <= MAX_DEPTH) { "Expression nesting too deep" }
            var left = parseTerm(depth + 1)
            while (true) {
                when {
                    matchChar('+') -> left += parseTerm(depth + 1)
                    matchChar('-') -> left -= parseTerm(depth + 1)
                    else -> return left
                }
            }
        }

        private fun parseTerm(depth: Int): Double {
            require(depth <= MAX_DEPTH) { "Expression nesting too deep" }
            var left = parseUnary(depth + 1)
            while (true) {
                when {
                    matchChar('*') -> left *= parseUnary(depth + 1)
                    matchChar('/') -> {
                        val denom = parseUnary(depth + 1)
                        require(denom != 0.0) { "Division by zero" }
                        left /= denom
                    }
                    matchChar('%') -> {
                        val mod = parseUnary(depth + 1)
                        require(mod != 0.0) { "Modulo by zero" }
                        left %= mod
                    }
                    else -> return left
                }
            }
        }

        private fun parseUnary(depth: Int): Double {
            require(depth <= MAX_DEPTH) { "Expression nesting too deep" }
            return when {
                matchChar('+') -> parseUnary(depth + 1)
                matchChar('-') -> -parseUnary(depth + 1)
                else -> parsePower(depth + 1)
            }
        }

        private fun parsePower(depth: Int): Double {
            val base = parsePostfix(depth + 1)
            return if (matchChar('^')) {
                base.pow(parseUnary(depth + 1))
            } else {
                base
            }
        }

        private fun parsePostfix(depth: Int): Double {
            var v = parsePrimary(depth + 1)
            while (true) {
                skipWhitespace()
                if (pos < s.length && s[pos] == '%') {
                    // Only treat '%' as percent suffix if NOT followed by another primary operand
                    // (otherwise it's modulo handled in parseTerm).
                    val nextIdx = pos + 1
                    var peek = nextIdx
                    while (peek < s.length && s[peek].isWhitespace()) peek++
                    val isPostfix = peek >= s.length || s[peek] in charArrayOf('+', '-', '*', '/', ')', '^')
                    if (isPostfix) {
                        pos++
                        v *= 0.01
                        continue
                    }
                }
                return v
            }
        }

        private fun parsePrimary(depth: Int): Double {
            skipWhitespace()
            require(pos < s.length) { "Unexpected end of expression" }
            if (matchChar('(')) {
                val inner = parseExpression(depth + 1)
                require(matchChar(')')) { "Missing closing parenthesis" }
                return inner
            }
            if (s[pos].isDigit() || s[pos] == '.') {
                val start = pos
                while (pos < s.length && (s[pos].isDigit() || s[pos] == '.')) pos++
                if (pos < s.length && (s[pos] == 'e' || s[pos] == 'E')) {
                    val expStart = pos
                    var scan = pos + 1
                    if (scan < s.length && (s[scan] == '+' || s[scan] == '-')) scan++
                    if (scan < s.length && s[scan].isDigit()) {
                        pos = scan
                        while (pos < s.length && s[pos].isDigit()) pos++
                    } else {
                        pos = expStart
                    }
                }
                return s.substring(start, pos).toDoubleOrNull()
                    ?: error("Invalid number '${s.substring(start, pos)}'")
            }
            if (s[pos].isLetter()) {
                val start = pos
                while (pos < s.length && (s[pos].isLetterOrDigit() || s[pos] == '_')) pos++
                val ident = s.substring(start, pos).lowercase(Locale.US)
                if (matchChar('(')) {
                    val arg = parseExpression(depth + 1)
                    require(matchChar(')')) { "Missing ')' after $ident(...)" }
                    return when (ident) {
                        "sqrt" -> {
                            require(arg >= 0.0) { "sqrt of negative number" }
                            sqrt(arg)
                        }
                        "abs" -> abs(arg)
                        "round" -> round(arg)
                        "floor" -> floor(arg)
                        "ceil" -> ceil(arg)
                        "sin" -> sin(arg)
                        "cos" -> cos(arg)
                        "tan" -> tan(arg)
                        "ln" -> {
                            require(arg > 0.0) { "ln requires positive input" }
                            ln(arg)
                        }
                        "log" -> {
                            require(arg > 0.0) { "log requires positive input" }
                            log10(arg)
                        }
                        else -> error("Unknown function '$ident'")
                    }
                }
                return when (ident) {
                    "pi" -> Math.PI
                    "e" -> Math.E
                    else -> error("Unknown identifier '$ident'")
                }
            }
            error("Unexpected character '${s[pos]}'")
        }
    }
}
