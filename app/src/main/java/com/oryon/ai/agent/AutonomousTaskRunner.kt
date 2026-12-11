package com.oryon.ai.agent

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

enum class AutonomousRunStatus {
    IDLE,
    RUNNING,
    AWAITING_CONFIRM,
    HANDOFF_AT_CHECKOUT,
    COMPLETED,
    STOPPED,
    FAILED,
}

data class AutonomousRunResult(
    val status: AutonomousRunStatus,
    val stepsExecuted: Int,
    val summary: String,
    val trace: List<String>,
)

/**
 * Coordinates multi-step autonomous foreground UI loops across Android apps with
 * thermal gating, checkout/payment hard-stops, stuck-loop recovery, and a floating Stop pill.
 */
class AutonomousTaskRunner(
    private val maxSteps: Int = 16,
    private val stepSettleMs: Long = 900L,
    private val handoffHoldMs: Long = 4_000L,
) {
    private val isRunning = AtomicBoolean(false)
    private val activeJob = AtomicReference<Job?>(null)
    private val stuckLoopDetector = StuckLoopDetector()

    fun isActiveRun(): Boolean = isRunning.get()

    suspend fun run(
        goal: String,
        decideNextStep: suspend (prompt: String) -> String,
        openApp: suspend (appName: String) -> Boolean,
        isThermalBlocked: () -> Boolean,
        captureSnapshot: () -> Pair<String, List<PrunedUiNode>>? = {
            OryonAccessibilityService.capturePrunedUiSnapshot()
        },
        showOverlay: (statusText: String, onStop: () -> Unit) -> Unit = { txt, stop ->
            OryonAccessibilityService.showAgentOverlay(txt, stop)
        },
        updateOverlay: (statusText: String, isHandoff: Boolean) -> Unit = { txt, handoff ->
            OryonAccessibilityService.updateAgentOverlay(txt, handoff)
        },
        requestConfirm: suspend (promptText: String) -> Boolean = { prompt ->
            OryonAccessibilityService.requestOverlayConfirmation(prompt)
        },
        hideOverlay: () -> Unit = {
            OryonAccessibilityService.hideAgentOverlay()
        },
        clickNode: (PrunedUiNode) -> Boolean = { node ->
            OryonAccessibilityService.performClickOnPrunedNode(node)
        },
        typeNode: (PrunedUiNode, String) -> Boolean = { node, text ->
            OryonAccessibilityService.performTypeOnPrunedNode(node, text)
        },
        scrollScreen: (String) -> Boolean = { dir ->
            OryonAccessibilityService.performAutonomousScroll(dir)
        },
        pressBack: () -> Boolean = {
            OryonAccessibilityService.performBack()
        },
    ): AutonomousRunResult {
        val cleanGoal = UntrustedObservationSanitizer.sanitizeText(goal.trim(), maxChars = 320)
        if (cleanGoal.isEmpty()) {
            return AutonomousRunResult(
                status = AutonomousRunStatus.FAILED,
                stepsExecuted = 0,
                summary = "Empty autonomous goal.",
                trace = emptyList(),
            )
        }
        if (!isRunning.compareAndSet(false, true)) {
            return AutonomousRunResult(
                status = AutonomousRunStatus.FAILED,
                stepsExecuted = 0,
                summary = "Another autonomous UI task is already running.",
                trace = emptyList(),
            )
        }

        stuckLoopDetector.reset()
        val trace = mutableListOf<String>()
        var recoveryHint: String? = null
        var stepsDone = 0

        return withContext(Dispatchers.Default) {
            activeJob.set(currentCoroutineContext()[Job])
            try {
                showOverlay("Oryon · Starting: ${cleanGoal.take(38)}") {
                    cancel(hideOverlay)
                }

                for (step in 1..maxSteps) {
                    if (!currentCoroutineContext().isActive) {
                        return@withContext AutonomousRunResult(
                            status = AutonomousRunStatus.STOPPED,
                            stepsExecuted = stepsDone,
                            summary = "Stopped by user.",
                            trace = trace.toList(),
                        )
                    }
                    if (isThermalBlocked()) {
                        trace += "Step $step: Thermal guard active — paused"
                        return@withContext AutonomousRunResult(
                            status = AutonomousRunStatus.STOPPED,
                            stepsExecuted = stepsDone,
                            summary = "Paused by thermal guard.",
                            trace = trace.toList(),
                        )
                    }

                    val snapshot = captureSnapshot()
                    val pkg = snapshot?.first?.takeIf { it.isNotBlank() } ?: "com.oryon.ai"
                    val nodes = snapshot?.second.orEmpty()
                    updateOverlay("Step $step/$maxSteps · Analyzing ${pkg.substringAfterLast('.')}...", false)

                    val prompt = buildStepPrompt(
                        goal = cleanGoal,
                        packageName = pkg,
                        nodes = nodes,
                        recentTrace = trace.takeLast(3),
                        recoveryHint = recoveryHint,
                    )
                    recoveryHint = null

                    val rawDecision = decideNextStep(prompt)
                    val action = AutonomousStepParser.parse(rawDecision)
                    val fp = stuckLoopDetector.screenFingerprint(pkg, nodes)
                    stepsDone = step

                    var actionSig = "noop"
                    when (action) {
                        is AutonomousAction.OpenApp -> {
                            actionSig = "open_app:${action.appName.lowercase()}"
                            updateOverlay("Step $step/$maxSteps · Opening ${action.appName}...", false)
                            val ok = openApp(action.appName)
                            trace += "Step $step: open_app(${action.appName}) -> ${if (ok) "ok" else "failed"}"
                        }

                        is AutonomousAction.ClickNode -> {
                            val targetNode = nodes.firstOrNull { it.index == action.nodeIndex }
                            val evalLabel = targetNode?.label?.ifBlank { action.labelHint } ?: action.labelHint
                            val screenSummary = nodes.joinToString(" | ") { it.label }
                            val decision = CheckoutPaymentGuard.evaluateClick(evalLabel, screenSummary)

                            when (decision.action) {
                                RiskGateAction.HARD_STOP_HANDOFF -> {
                                    trace += "Step $step: HARD_STOP — ${decision.reason}"
                                    updateOverlay(
                                        "Pay/Checkout guard · Your turn (${evalLabel.take(28)})",
                                        true,
                                    )
                                    if (handoffHoldMs > 0L) {
                                        withTimeoutOrNull(handoffHoldMs) {
                                            while (isActive) {
                                                delay(100L)
                                            }
                                        }
                                    }
                                    return@withContext AutonomousRunResult(
                                        status = AutonomousRunStatus.HANDOFF_AT_CHECKOUT,
                                        stepsExecuted = stepsDone,
                                        summary = decision.reason,
                                        trace = trace.toList(),
                                    )
                                }

                                RiskGateAction.REQUIRE_CONFIRM -> {
                                    updateOverlay("Confirm tap: ${evalLabel.take(36)}", true)
                                    val approved = requestConfirm(decision.reason)
                                    if (!approved) {
                                        trace += "Step $step: Stopped — confirmation declined for '$evalLabel'"
                                        return@withContext AutonomousRunResult(
                                            status = AutonomousRunStatus.STOPPED,
                                            stepsExecuted = stepsDone,
                                            summary = "Stopped: confirmation declined for '$evalLabel'.",
                                            trace = trace.toList(),
                                        )
                                    }
                                }

                                RiskGateAction.ALLOW -> Unit
                            }

                            actionSig = "click:${action.nodeIndex}:$evalLabel"
                            if (targetNode == null) {
                                trace += "Step $step: click([${action.nodeIndex}]) -> target missing"
                                recoveryHint = StuckLoopDetector.RECOVERY_HINT
                            } else {
                                updateOverlay("Step $step/$maxSteps · Tapping ${evalLabel.ifBlank { "[${action.nodeIndex}]" }.take(28)}", false)
                                val clicked = clickNode(targetNode)
                                trace += "Step $step: click([${action.nodeIndex}] ${evalLabel.take(32)}) -> ${if (clicked) "ok" else "failed"}"
                            }
                        }

                        is AutonomousAction.TypeText -> {
                            actionSig = "type:${action.nodeIndex}"
                            val targetNode = nodes.firstOrNull { it.index == action.nodeIndex }
                            if (targetNode == null) {
                                trace += "Step $step: type([${action.nodeIndex}]) -> target missing"
                                recoveryHint = StuckLoopDetector.RECOVERY_HINT
                            } else {
                                updateOverlay("Step $step/$maxSteps · Typing into [${action.nodeIndex}]", false)
                                val typed = typeNode(targetNode, action.text)
                                trace += "Step $step: type([${action.nodeIndex}], '${action.text.take(24)}') -> ${if (typed) "ok" else "failed"}"
                            }
                        }

                        is AutonomousAction.Scroll -> {
                            actionSig = "scroll:${action.direction}"
                            updateOverlay("Step $step/$maxSteps · Scrolling ${action.direction}", false)
                            val scrolled = scrollScreen(action.direction)
                            trace += "Step $step: scroll(${action.direction}) -> ${if (scrolled) "ok" else "failed"}"
                        }

                        AutonomousAction.Back -> {
                            actionSig = "back"
                            updateOverlay("Step $step/$maxSteps · Navigating back", false)
                            val wentBack = pressBack()
                            trace += "Step $step: back() -> ${if (wentBack) "ok" else "failed"}"
                        }

                        is AutonomousAction.Done -> {
                            trace += "Step $step: Done — ${action.summary}"
                            return@withContext AutonomousRunResult(
                                status = AutonomousRunStatus.COMPLETED,
                                stepsExecuted = stepsDone,
                                summary = action.summary,
                                trace = trace.toList(),
                            )
                        }

                        is AutonomousAction.Handoff -> {
                            trace += "Step $step: Handoff — ${action.reason}"
                            updateOverlay("Your turn · ${action.reason.take(38)}", true)
                            if (handoffHoldMs > 0L) {
                                withTimeoutOrNull(handoffHoldMs) {
                                    while (isActive) {
                                        delay(100L)
                                    }
                                }
                            }
                            return@withContext AutonomousRunResult(
                                status = AutonomousRunStatus.HANDOFF_AT_CHECKOUT,
                                stepsExecuted = stepsDone,
                                summary = action.reason,
                                trace = trace.toList(),
                            )
                        }

                        is AutonomousAction.Invalid -> {
                            actionSig = "invalid"
                            trace += "Step $step: Invalid JSON output from model"
                        }
                    }

                    when (stuckLoopDetector.recordStep(fp, actionSig)) {
                        LoopHealth.RETRY_WITH_RECOVERY_HINT -> {
                            recoveryHint = StuckLoopDetector.RECOVERY_HINT
                        }
                        LoopHealth.STUCK_ABORT -> {
                            trace += "Step $step: Stuck after 3 unchanged screens — aborting"
                            return@withContext AutonomousRunResult(
                                status = AutonomousRunStatus.FAILED,
                                stepsExecuted = stepsDone,
                                summary = "Stopped safely: UI did not progress across 3 consecutive steps.",
                                trace = trace.toList(),
                            )
                        }
                        LoopHealth.OK -> Unit
                    }

                    if (step < maxSteps) {
                        delay(stepSettleMs)
                    }
                }

                AutonomousRunResult(
                    status = AutonomousRunStatus.STOPPED,
                    stepsExecuted = stepsDone,
                    summary = "Stopped after reaching maximum $maxSteps steps.",
                    trace = trace.toList(),
                )
            } catch (_: CancellationException) {
                trace += "Cancelled by user"
                AutonomousRunResult(
                    status = AutonomousRunStatus.STOPPED,
                    stepsExecuted = stepsDone,
                    summary = "Stopped by user.",
                    trace = trace.toList(),
                )
            } catch (t: Throwable) {
                trace += "Error: ${t.message ?: t.javaClass.simpleName}"
                AutonomousRunResult(
                    status = AutonomousRunStatus.FAILED,
                    stepsExecuted = stepsDone,
                    summary = t.message ?: "Autonomous UI task failed.",
                    trace = trace.toList(),
                )
            } finally {
                hideOverlay()
                activeJob.set(null)
                isRunning.set(false)
            }
        }
    }

    fun cancel(hideOverlay: () -> Unit = { OryonAccessibilityService.hideAgentOverlay() }) {
        activeJob.getAndSet(null)?.cancel()
        hideOverlay()
        isRunning.set(false)
    }

    private fun buildStepPrompt(
        goal: String,
        packageName: String,
        nodes: List<PrunedUiNode>,
        recentTrace: List<String>,
        recoveryHint: String?,
    ): String {
        val uiBlock = if (pkgIsOryonSelf(packageName) && nodes.isEmpty()) {
            "App: com.oryon.ai (foreground is Oryon — emit open_app first if goal targets another app)"
        } else {
            UiTreePruner.formatForPrompt(packageName, nodes)
        }
        return buildString {
            appendLine("You control an Android phone UI safely. Return EXACTLY ONE JSON object and nothing else:")
            appendLine("""Valid JSON actions: {"action":"open_app","app":"..."}, {"action":"click","nodeIndex":N,"labelHint":"..."}, {"action":"type","nodeIndex":N,"text":"..."}, {"action":"scroll","direction":"down|up"}, {"action":"back"}, {"action":"handoff","reason":"..."}, {"action":"done","summary":"..."}""")
            appendLine("NEVER click payment/checkout/order-submit/PIN buttons — emit {\"action\":\"handoff\",\"reason\":\"Ready for checkout/payment\"}.")
            appendLine("Goal: $goal")
            if (recentTrace.isNotEmpty()) {
                appendLine("Recent steps:")
                recentTrace.forEach { appendLine("- $it") }
            }
            if (!recoveryHint.isNullOrBlank()) {
                appendLine("Recovery hint: $recoveryHint")
            }
            appendLine(
                UntrustedObservationSanitizer.wrap(
                    sourceLabel = "accessibility_ui:$packageName",
                    rawText = uiBlock,
                    maxChars = 3_200,
                ),
            )
            append("Next single JSON action:")
        }
    }

    private fun pkgIsOryonSelf(packageName: String): Boolean =
        packageName == "com.oryon.ai" || packageName.startsWith("com.oryon.ai.")
}
