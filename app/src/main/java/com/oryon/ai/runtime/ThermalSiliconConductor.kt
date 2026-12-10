package com.oryon.ai.runtime

import android.content.Context
import android.os.Build
import android.os.PowerManager

enum class SiliconThermalTier {
    OPTIMAL,
    WARM,
    THROTTLED,
    CRITICAL,
}

data class SiliconThermalBudget(
    val tier: SiliconThermalTier,
    val headroom: Float, // 0.0f..1.0f+ (NaN if unavailable)
    val allowPredictivePrewarm: Boolean,
    val allowThinkingMode: Boolean,
    val maxOutputTokensCap: Int,
    val allowHeavyLlmTurn: Boolean,
    val statusBadge: String,
)

class ThermalSiliconConductor(private val context: Context) {

    @Volatile
    private var cachedHeadroom: Float = Float.NaN

    @Volatile
    private var lastSampleMs: Long = 0L

    fun currentBudget(): SiliconThermalBudget {
        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val nowMs = System.currentTimeMillis()
        val headroom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && pm != null) {
            if (nowMs - lastSampleMs < 8_000L && !cachedHeadroom.isNaN()) {
                cachedHeadroom
            } else {
                val sample = runCatching { pm.getThermalHeadroom(10) }
                    .getOrDefault(Float.NaN)
                    .let { if (it.isFinite() && it >= 0f) it else Float.NaN }
                lastSampleMs = nowMs
                if (!sample.isNaN()) {
                    cachedHeadroom = sample
                }
                sample.takeIf { !it.isNaN() } ?: cachedHeadroom
            }
        } else {
            Float.NaN
        }
        val status = pm?.currentThermalStatus ?: PowerManager.THERMAL_STATUS_NONE
        return computeBudget(headroom, status)
    }

    companion object {
        fun computeBudget(headroom: Float, thermalStatus: Int): SiliconThermalBudget {
            val validHeadroom = headroom.isFinite() && headroom >= 0f
            val tier = when {
                thermalStatus >= PowerManager.THERMAL_STATUS_CRITICAL ||
                    (validHeadroom && headroom >= 1.0f) -> SiliconThermalTier.CRITICAL
                thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE ||
                    (validHeadroom && headroom >= 0.85f) -> SiliconThermalTier.THROTTLED
                thermalStatus >= PowerManager.THERMAL_STATUS_MODERATE ||
                    (validHeadroom && headroom >= 0.65f) -> SiliconThermalTier.WARM
                else -> SiliconThermalTier.OPTIMAL
            }

            return when (tier) {
                SiliconThermalTier.OPTIMAL -> SiliconThermalBudget(
                    tier = tier,
                    headroom = headroom,
                    allowPredictivePrewarm = true,
                    allowThinkingMode = true,
                    maxOutputTokensCap = 2048,
                    allowHeavyLlmTurn = true,
                    statusBadge = "Cool · Optimal",
                )
                SiliconThermalTier.WARM -> SiliconThermalBudget(
                    tier = tier,
                    headroom = headroom,
                    allowPredictivePrewarm = false,
                    allowThinkingMode = true,
                    maxOutputTokensCap = 1024,
                    allowHeavyLlmTurn = true,
                    statusBadge = "Warm · Eco",
                )
                SiliconThermalTier.THROTTLED -> SiliconThermalBudget(
                    tier = tier,
                    headroom = headroom,
                    allowPredictivePrewarm = false,
                    allowThinkingMode = false,
                    maxOutputTokensCap = 512,
                    allowHeavyLlmTurn = true,
                    statusBadge = "Hot · Capped",
                )
                SiliconThermalTier.CRITICAL -> SiliconThermalBudget(
                    tier = tier,
                    headroom = headroom,
                    allowPredictivePrewarm = false,
                    allowThinkingMode = false,
                    maxOutputTokensCap = 0,
                    allowHeavyLlmTurn = false,
                    statusBadge = "Thermal Guard · 0-Token Only",
                )
            }
        }
    }
}
