package com.oryon.ai.agent

import kotlinx.coroutines.CompletableDeferred

enum class UndoableChangeKind {
    ALARM,
    DND,
    FLASHLIGHT,
    SMS_DRAFT,
}

data class PendingPhoneAction(
    val id: String,
    val stepId: String,
    val action: String,
    val recipient: String,
    val message: String,
    val risk: String = "External",
    val deferred: CompletableDeferred<Boolean>,
)

data class VerifiedChangeRecord(
    val id: String,
    val kind: UndoableChangeKind,
    val title: String,
    val detail: String,
    val statusNote: String,
    val canUndo: Boolean = false,
    val undone: Boolean = false,
    val undoneAtLabel: String? = null,
    val previousDndFilter: Int? = null,
    val alarmHour: Int? = null,
    val alarmMinute: Int? = null,
    val alarmLabel: String? = null,
    val flashlightCameraId: String? = null,
    val previousTorchEnabled: Boolean? = null,
    val createdAtMs: Long = System.currentTimeMillis(),
)

fun VerifiedChangeRecord.undoActionLabel(): String = when {
    kind == UndoableChangeKind.FLASHLIGHT && previousTorchEnabled == false -> "Torch Off"
    kind == UndoableChangeKind.FLASHLIGHT && previousTorchEnabled == true -> "Torch On"
    else -> "Undo"
}

enum class AgentStepState {
    RUNNING,
    VERIFIED,
    WAITING_APPROVAL,
    PAUSED,
}

data class AgentStepUpdate(
    val stepId: String,
    val title: String,
    val detail: String,
    val state: AgentStepState,
    val latencyMs: Long? = null,
)

interface AgentExecutionListener {
    fun onAgentStepUpdate(update: AgentStepUpdate)
    fun onRequestPhoneConfirmation(action: PendingPhoneAction)
    fun onDismissPhoneConfirmation(actionId: String)
    fun onAccessibilityOnboardingNeeded()
    fun onVerifiedChangeRecorded(change: VerifiedChangeRecord)
    fun onVerifiedToolExecuted(spec: ToolDispatchSpec) {}
}

interface OryonToolHandler {
    fun readActiveScreen(): Map<String, Any?>
    fun clickElement(index: Int): Map<String, Any?>
    fun typeText(index: Int, text: String): Map<String, Any?>
    fun scrollScreen(direction: String): Map<String, Any?>
    fun pressBack(): Map<String, Any?>
    fun pressHome(): Map<String, Any?>
    fun toggleFlashlight(enabled: Boolean): Map<String, Any?>
    fun openApp(appName: String): Map<String, Any?>
    fun setAlarm(hour: Int, minute: Int, label: String): Map<String, Any?>
    fun setDoNotDisturb(enabled: Boolean): Map<String, Any?>
    fun prepareSmsDraft(recipient: String, message: String): Map<String, Any?>
    fun getDeviceStatus(): Map<String, Any?>
    fun calculateMath(expression: String): Map<String, Any?>
    fun captureAnnotatedScreen(): Map<String, Any?> = mapOf(
        "status" to "unsupported",
        "message" to "Annotated screen capture is not available in this context.",
    )
}
