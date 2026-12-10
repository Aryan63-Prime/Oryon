package com.oryon.ai.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SetOfMarkLayoutMathTest {

    @Test
    fun downscaleCapsShortEdgeAt768WhilePreservingSmallFrames() {
        val small = SetOfMarkLayoutMath.computeDownscale(720, 1280)
        assertEquals(720, small.width)
        assertEquals(1280, small.height)
        assertEquals(1.0f, small.scale, 1e-6f)

        val portrait = SetOfMarkLayoutMath.computeDownscale(1080, 2400)
        assertEquals(768, portrait.width)
        assertEquals(1707, portrait.height)
        assertEquals(768f / 1080f, portrait.scale, 1e-5f)

        val landscape = SetOfMarkLayoutMath.computeDownscale(2400, 1080)
        assertEquals(1707, landscape.width)
        assertEquals(768, landscape.height)

        val invalid = SetOfMarkLayoutMath.computeDownscale(0, -10)
        assertEquals(0, invalid.width)
        assertEquals(0, invalid.height)
    }

    @Test
    fun scaledRectAndOverlapExcludeSensitiveRegions() {
        val scaled = SetOfMarkLayoutMath.computeDownscale(1080, 2160) // scale = 768 / 1080 = 0.7111
        val sensitive = SetOfMarkLayoutMath.clampRectToBounds(
            SetOfMarkLayoutMath.scaleRect(100, 500, 980, 620, scaled.scale),
            scaled.width.toFloat(),
            scaled.height.toFloat(),
        )
        val insideSensitiveTarget = SetOfMarkLayoutMath.clampRectToBounds(
            SetOfMarkLayoutMath.scaleRect(120, 510, 400, 600, scaled.scale),
            scaled.width.toFloat(),
            scaled.height.toFloat(),
        )
        val safeButtonTarget = SetOfMarkLayoutMath.clampRectToBounds(
            SetOfMarkLayoutMath.scaleRect(100, 800, 500, 920, scaled.scale),
            scaled.width.toFloat(),
            scaled.height.toFloat(),
        )

        assertTrue(SetOfMarkLayoutMath.rectsOverlap(sensitive, insideSensitiveTarget))
        assertFalse(SetOfMarkLayoutMath.rectsOverlap(sensitive, safeButtonTarget))

        val outOfBounds = SetOfMarkLayoutMath.clampRectToBounds(
            floatArrayOf(-20f, -10f, 9999f, 9999f),
            scaled.width.toFloat(),
            scaled.height.toFloat(),
        )
        assertEquals(0f, outOfBounds[0], 1e-4f)
        assertEquals(0f, outOfBounds[1], 1e-4f)
        assertEquals(scaled.width.toFloat(), outOfBounds[2], 1e-4f)
        assertEquals(scaled.height.toFloat(), outOfBounds[3], 1e-4f)
    }
}
