package com.oryon.ai.agent

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import kotlin.math.min
import kotlin.math.roundToInt

object SetOfMarkLayoutMath {
    const val MAX_SHORT_EDGE_PX = 768

    data class ScaledSize(val width: Int, val height: Int, val scale: Float)

    fun computeDownscale(
        width: Int,
        height: Int,
        maxShortEdge: Int = MAX_SHORT_EDGE_PX,
    ): ScaledSize {
        if (width <= 0 || height <= 0 || maxShortEdge <= 0) {
            return ScaledSize(0, 0, 1.0f)
        }
        val shortEdge = min(width, height)
        if (shortEdge <= maxShortEdge) {
            return ScaledSize(width, height, 1.0f)
        }
        val scale = maxShortEdge.toFloat() / shortEdge.toFloat()
        return ScaledSize(
            width = (width * scale).roundToInt().coerceAtLeast(1),
            height = (height * scale).roundToInt().coerceAtLeast(1),
            scale = scale,
        )
    }

    fun scaleRect(
        left: Int,
        top: Int,
        right: Int,
        bottom: Int,
        scale: Float,
    ): FloatArray = floatArrayOf(left * scale, top * scale, right * scale, bottom * scale)

    fun clampRectToBounds(rect: FloatArray, maxWidth: Float, maxHeight: Float): FloatArray {
        val l = rect[0].coerceIn(0f, maxWidth)
        val t = rect[1].coerceIn(0f, maxHeight)
        val r = rect[2].coerceIn(l, maxWidth)
        val b = rect[3].coerceIn(t, maxHeight)
        return floatArrayOf(l, t, r, b)
    }

    fun rectsOverlap(a: FloatArray, b: FloatArray): Boolean =
        a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1]
}

object SetOfMarkAnnotator {

    /**
     * Downscales [source] so the shorter edge is `<= 768 px`, blacks out every [sensitiveRects]
     * region FIRST before any visual reasoning or overlay pass, and draws crisp numbered
     * Set-of-Mark badges for clickable/interactive [targets] excluding any overlapping sensitive rects.
     */
    fun annotate(
        source: Bitmap,
        targets: List<PinnedUiTarget>,
        sensitiveRects: List<Rect>,
    ): Bitmap {
        val scaled = SetOfMarkLayoutMath.computeDownscale(source.width, source.height)
        val scaledTmp = if (scaled.width > 0 && scaled.height > 0) {
            Bitmap.createScaledBitmap(source, scaled.width, scaled.height, true)
        } else {
            source
        }
        val out = scaledTmp.copy(Bitmap.Config.ARGB_8888, true)
        if (scaledTmp !== source && scaledTmp !== out) {
            scaledTmp.recycle()
        }

        val canvas = Canvas(out)
        val s = scaled.scale
        val maxW = out.width.toFloat()
        val maxH = out.height.toFloat()

        // 1. Mandatory Privacy Masking Pass (Password & API 34+ sensitive nodes) BEFORE any SoM drawing.
        val redactPaint = Paint().apply {
            color = Color.BLACK
            style = Paint.Style.FILL
        }
        val scaledSensitiveRects = ArrayList<FloatArray>(sensitiveRects.size)
        for (r in sensitiveRects) {
            if (r.isEmpty) continue
            val sr = SetOfMarkLayoutMath.clampRectToBounds(
                SetOfMarkLayoutMath.scaleRect(r.left, r.top, r.right, r.bottom, s),
                maxW,
                maxH,
            )
            if (sr[2] > sr[0] && sr[3] > sr[1]) {
                scaledSensitiveRects.add(sr)
                canvas.drawRect(sr[0], sr[1], sr[2], sr[3], redactPaint)
            }
        }

        // 2. High-Contrast Set-of-Mark Overlay for non-sensitive Interactive Targets
        val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#F5A623")
            style = Paint.Style.STROKE
            strokeWidth = 2.5f
        }
        val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#E6141820")
            style = Paint.Style.FILL
        }
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#F5A623")
            textSize = 20f
            isFakeBoldText = true
        }

        for (t in targets) {
            if (t.bounds.isEmpty) continue
            val sr = SetOfMarkLayoutMath.clampRectToBounds(
                SetOfMarkLayoutMath.scaleRect(t.bounds.left, t.bounds.top, t.bounds.right, t.bounds.bottom, s),
                maxW,
                maxH,
            )
            if (sr[2] <= sr[0] || sr[3] <= sr[1]) continue
            if (scaledSensitiveRects.any { SetOfMarkLayoutMath.rectsOverlap(sr, it) }) continue

            val rectF = RectF(sr[0], sr[1], sr[2], sr[3])
            canvas.drawRoundRect(rectF, 6f, 6f, boxPaint)

            val label = "[${t.index}]"
            val textWidth = textPaint.measureText(label)
            val badgeTop = (rectF.top - 24f).coerceAtLeast(0f)
            val badgeLeft = rectF.left.coerceIn(0f, (maxW - (textWidth + 10f)).coerceAtLeast(0f))
            val badgeRect = RectF(
                badgeLeft,
                badgeTop,
                (badgeLeft + textWidth + 10f).coerceAtMost(maxW),
                (badgeTop + 24f).coerceAtMost(maxH),
            )
            canvas.drawRoundRect(badgeRect, 4f, 4f, badgeBgPaint)
            canvas.drawText(label, badgeRect.left + 5f, badgeRect.bottom - 6f, textPaint)
        }

        return out
    }
}
