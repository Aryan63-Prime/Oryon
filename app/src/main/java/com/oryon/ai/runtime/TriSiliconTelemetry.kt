package com.oryon.ai.runtime

import android.app.ActivityManager
import android.content.Context

data class TriSiliconSnapshot(
    val acceleratorLabel: String,
    val modelName: String,
    val lastDecodeTokPerSec: Double,
    val lastTtftMs: Int,
    val lastPrefillTokPerSec: Double,
    val thermalBudget: SiliconThermalBudget,
    val freeRamGb: Float,
    val totalRamGb: Float,
    val compiledWorkflowCount: Int,
    val secondBrainCount: Int,
    val edgeServerRunning: Boolean,
    val edgeServerStatus: String,
) {
    fun compactSummaryLine(): String {
        val ramStr = "%.1f/%.0f GB".format(java.util.Locale.US, freeRamGb, totalRamGb)
        val perfStr = if (lastDecodeTokPerSec > 0.0) {
            " · %.1f t/s".format(java.util.Locale.US, lastDecodeTokPerSec)
        } else {
            ""
        }
        val edgeStr = if (edgeServerRunning) " · Edge On" else ""
        return "${thermalBudget.statusBadge} · $ramStr$perfStr$edgeStr"
    }
}

object TriSiliconTelemetry {

    fun capture(
        context: Context,
        acceleratorLabel: String,
        modelName: String,
        lastDecodeTokPerSec: Double,
        lastTtftMs: Int,
        lastPrefillTokPerSec: Double,
        thermalConductor: ThermalSiliconConductor,
        compiledWorkflowCount: Int,
        secondBrainCount: Int,
        edgeServerRunning: Boolean,
        edgeServerPort: Int,
        edgeAllowLan: Boolean,
    ): TriSiliconSnapshot {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(memInfo)
        val totalRamGb = (memInfo.totalMem / (1024.0 * 1024.0 * 1024.0)).toFloat().coerceAtLeast(1f)
        val freeRamGb = (memInfo.availMem / (1024.0 * 1024.0 * 1024.0)).toFloat().coerceAtLeast(0f)

        val edgeStatus = when {
            edgeServerRunning && edgeAllowLan -> "Listening on 0.0.0.0:$edgeServerPort (LAN)"
            edgeServerRunning -> "Listening on 127.0.0.1:$edgeServerPort"
            else -> "Stopped"
        }

        return TriSiliconSnapshot(
            acceleratorLabel = acceleratorLabel,
            modelName = modelName,
            lastDecodeTokPerSec = lastDecodeTokPerSec,
            lastTtftMs = lastTtftMs,
            lastPrefillTokPerSec = lastPrefillTokPerSec,
            thermalBudget = thermalConductor.currentBudget(),
            freeRamGb = freeRamGb,
            totalRamGb = totalRamGb,
            compiledWorkflowCount = compiledWorkflowCount,
            secondBrainCount = secondBrainCount,
            edgeServerRunning = edgeServerRunning,
            edgeServerStatus = edgeStatus,
        )
    }
}
