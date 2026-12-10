package com.oryon.ai.runtime

import com.oryon.ai.agent.LanguageMirrorDetector
import com.oryon.ai.agent.UserLanguage
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

class PredictivePrefillController(
    private val scope: CoroutineScope,
    private val thermalConductor: ThermalSiliconConductor,
    private val isEngineIdleAndReady: () -> Boolean,
    private val prewarmSession: suspend (UserLanguage) -> Unit,
) {
    private var pendingJob: Job? = null
    private var lastWarmedLanguage: UserLanguage? = null

    fun onComposerTextChanged(draftText: String) {
        pendingJob?.cancel()
        val trimmed = draftText.trim()
        if (trimmed.length < 12 || trimmed.startsWith("/")) return

        pendingJob = scope.launch {
            delay(450L)
            executePrewarmIfEligible(trimmed)
        }
    }

    /**
     * Immediately warms the session on external context handoffs (`ACTION_PROCESS_TEXT`)
     * when engine is idle and thermal headroom is optimal.
     */
    fun onImmediateContextHint(text: String) {
        pendingJob?.cancel()
        val trimmed = text.trim()
        if (trimmed.isEmpty() || trimmed.startsWith("/")) return

        pendingJob = scope.launch {
            executePrewarmIfEligible(trimmed)
        }
    }

    private suspend fun executePrewarmIfEligible(text: String) {
        if (!isEngineIdleAndReady()) return
        val budget = thermalConductor.currentBudget()
        if (!budget.allowPredictivePrewarm) return

        val detectedLang = LanguageMirrorDetector.detect(text)
        if (detectedLang != lastWarmedLanguage) {
            try {
                prewarmSession(detectedLang)
                lastWarmedLanguage = detectedLang
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Throwable) {
                // Best-effort predictive pre-warm must never disrupt active UX.
            }
        }
    }

    fun cancelPending() {
        pendingJob?.cancel()
        pendingJob = null
    }

    fun invalidateWarmState() {
        cancelPending()
        lastWarmedLanguage = null
    }
}
