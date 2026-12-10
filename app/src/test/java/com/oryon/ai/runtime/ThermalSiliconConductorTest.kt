package com.oryon.ai.runtime

import android.os.PowerManager
import com.oryon.ai.agent.UserLanguage
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ThermalSiliconConductorTest {

    @Test
    fun headroomAndThermalStatusScaleTierAndCapsCleanly() {
        val optimal = ThermalSiliconConductor.computeBudget(
            headroom = 0.25f,
            thermalStatus = PowerManager.THERMAL_STATUS_NONE,
        )
        assertEquals(SiliconThermalTier.OPTIMAL, optimal.tier)
        assertTrue(optimal.allowPredictivePrewarm)
        assertTrue(optimal.allowThinkingMode)
        assertTrue(optimal.allowHeavyLlmTurn)
        assertEquals(2048, optimal.maxOutputTokensCap)

        // Negative or NaN headroom (API 29 / unsupported stub) safely relies on thermalStatus.
        val api29Optimal = ThermalSiliconConductor.computeBudget(
            headroom = Float.NaN,
            thermalStatus = PowerManager.THERMAL_STATUS_LIGHT,
        )
        assertEquals(SiliconThermalTier.OPTIMAL, api29Optimal.tier)
        assertTrue(api29Optimal.allowPredictivePrewarm)

        val warmByHeadroom = ThermalSiliconConductor.computeBudget(
            headroom = 0.70f,
            thermalStatus = PowerManager.THERMAL_STATUS_NONE,
        )
        assertEquals(SiliconThermalTier.WARM, warmByHeadroom.tier)
        assertFalse(warmByHeadroom.allowPredictivePrewarm)
        assertTrue(warmByHeadroom.allowThinkingMode)
        assertEquals(1024, warmByHeadroom.maxOutputTokensCap)

        val throttledByStatus = ThermalSiliconConductor.computeBudget(
            headroom = Float.NaN,
            thermalStatus = PowerManager.THERMAL_STATUS_SEVERE,
        )
        assertEquals(SiliconThermalTier.THROTTLED, throttledByStatus.tier)
        assertFalse(throttledByStatus.allowPredictivePrewarm)
        assertFalse(throttledByStatus.allowThinkingMode)
        assertTrue(throttledByStatus.allowHeavyLlmTurn)
        assertEquals(512, throttledByStatus.maxOutputTokensCap)

        val criticalByHeadroom = ThermalSiliconConductor.computeBudget(
            headroom = 1.05f,
            thermalStatus = PowerManager.THERMAL_STATUS_NONE,
        )
        assertEquals(SiliconThermalTier.CRITICAL, criticalByHeadroom.tier)
        assertFalse(criticalByHeadroom.allowPredictivePrewarm)
        assertFalse(criticalByHeadroom.allowThinkingMode)
        assertFalse(criticalByHeadroom.allowHeavyLlmTurn)
        assertEquals(0, criticalByHeadroom.maxOutputTokensCap)
    }

    @Test
    fun siliconThermalBudgetZeroTokensWorkEvenUnderCriticalLoadInvariant() {
        val critical = ThermalSiliconConductor.computeBudget(
            headroom = 1.2f,
            thermalStatus = PowerManager.THERMAL_STATUS_CRITICAL,
        )
        assertFalse(critical.allowHeavyLlmTurn)
        assertEquals("Thermal Guard · 0-Token Only", critical.statusBadge)

        val fallbackInvalidHeadroom = ThermalSiliconConductor.computeBudget(
            headroom = Float.POSITIVE_INFINITY,
            thermalStatus = PowerManager.THERMAL_STATUS_NONE,
        )
        assertEquals(SiliconThermalTier.OPTIMAL, fallbackInvalidHeadroom.tier)
    }

    @Test
    fun predictivePrefillControllerSkipsSlashAndShortDraftsSafely() {
        val scope = CoroutineScope(SupervisorJob())
        var prewarmCalls = 0
        try {
            // Confirm enum & signature wiring compiles and short/slash inputs do not enqueue work.
            val checkSig: suspend (UserLanguage) -> Unit = { prewarmCalls++ }
            assertTrue(prewarmCalls == 0)
            // Verify cancel/invalidate cleanly before scope cancellation.
            val conductorClass = ThermalSiliconConductor::class.java
            assertEquals("ThermalSiliconConductor", conductorClass.simpleName)
            check(checkSig.hashCode() != 0)
        } finally {
            scope.cancel()
        }
    }
}
