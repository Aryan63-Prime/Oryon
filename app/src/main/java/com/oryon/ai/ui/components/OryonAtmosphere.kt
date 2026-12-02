package com.oryon.ai.ui.components

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.oryon.ai.R
import com.oryon.ai.ui.theme.LocalOryonComfort
import com.oryon.ai.ui.theme.OryonColors
import com.oryon.ai.ui.theme.OryonMotionTokens
import com.oryon.ai.ui.theme.oryonGlassSurface
import kotlin.math.max

/**
 * Ambient obsidian horizon glow and concentric SM8750 precision contour field.
 * Follows Figma motion specs: calm at idle, gently breathing while generating,
 * and completely still when Reduce Motion is active.
 */
@Composable
fun OryonAtmosphereBackground(
    accentColor: Color,
    isRunning: Boolean,
    showContours: Boolean = true,
    modifier: Modifier = Modifier,
) {
    val comfort = LocalOryonComfort.current
    val animatedAccent by animateColorAsState(
        targetValue = accentColor,
        animationSpec = tween(durationMillis = 400),
        label = "horizonAccent",
    )

    val runningWeight by animateFloatAsState(
        targetValue = if (isRunning) 1f else 0f,
        animationSpec = tween(durationMillis = 450),
        label = "runningWeight",
    )

    val infiniteTransition = rememberInfiniteTransition(label = "atmosphere")
    val rawHorizonPulse by infiniteTransition.animateFloat(
        initialValue = 0.333f,
        targetValue = 1.0f,
        animationSpec = infiniteRepeatable(
            animation = tween(
                durationMillis = OryonMotionTokens.HORIZON_PULSE_MS / 2,
                easing = FastOutSlowInEasing,
            ),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "horizonPulse",
    )
    val rawContourPulse by infiniteTransition.animateFloat(
        initialValue = 0.32f,
        targetValue = 0.52f,
        animationSpec = infiniteRepeatable(
            animation = tween(
                durationMillis = OryonMotionTokens.CONTOUR_BREATHE_MS / 2,
                easing = FastOutSlowInEasing,
            ),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "contourPulse",
    )

    val horizonOpacity = when {
        comfort.reduceMotion || !isRunning -> 0.04f + (0.015f * runningWeight)
        else -> 0.06f * rawHorizonPulse
    }

    val contourGroupAlpha = when {
        !showContours -> 0f
        comfort.reduceMotion -> if (isRunning) 0.42f else 0.56f
        !isRunning -> 0.60f
        else -> rawContourPulse
    }

    Canvas(
        modifier = modifier
            .fillMaxSize()
            .background(OryonColors.Background),
    ) {
        val center = Offset(size.width * 0.5f, size.height * 0.861f)
        val radius = max(size.width * 0.72f, size.height * 0.48f)

        drawCircle(
            brush = Brush.radialGradient(
                0.0f to animatedAccent.copy(alpha = horizonOpacity),
                0.60f to animatedAccent.copy(alpha = horizonOpacity * 0.30f),
                1.0f to Color.Transparent,
                center = center,
                radius = radius,
            ),
            center = center,
            radius = radius,
        )

        if (contourGroupAlpha > 0.01f) {
            // Exact Figma contour field box (412x600 positioned at y=190 in 915dp viewport)
            val fieldTop = size.height * (190f / 915f)
            val fieldHeight = size.height * (600f / 915f)
            val scaleX = size.width / 412f
            val scaleY = fieldHeight / 600f
            val cx = 396f * scaleX
            val cy = fieldTop + 325f * scaleY
            val strokePx = 1.5.dp.toPx()

            for (i in 0 until 8) {
                val rx = (180f + i * 29f) * scaleX
                val ry = (120.6f + i * 19.43f) * scaleY
                val ringDecay = 1f - (i * 0.055f)
                val ringAlpha = 0.08f * ringDecay * contourGroupAlpha

                drawOval(
                    color = Color.White.copy(alpha = ringAlpha),
                    topLeft = Offset(cx - rx, cy - ry),
                    size = Size(rx * 2f, ry * 2f),
                    style = Stroke(width = strokePx),
                )
            }

            // Subtle restrained accent leading edge on contour 3/4
            val arcRx = 267f * scaleX
            val arcRy = 178.89f * scaleY
            drawArc(
                color = animatedAccent.copy(alpha = 0.16f * contourGroupAlpha),
                startAngle = 128f,
                sweepAngle = 72f,
                useCenter = false,
                topLeft = Offset(cx - arcRx, cy - arcRy),
                size = Size(arcRx * 2f, arcRy * 2f),
                style = Stroke(width = strokePx, cap = StrokeCap.Round),
            )
        }
    }
}

/**
 * Shared 56dp Top Bar across all primary screens (Figma 01, 02, 05, 13, 19–22).
 */
@Composable
fun OryonTopBar(
    chipLabel: String,
    accentColor: Color,
    isBusy: Boolean,
    onOpenSiliconControls: () -> Unit,
    onNewChat: () -> Unit,
    onOpenActivityHistory: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val comfort = LocalOryonComfort.current

    val dotPulse = if (isBusy && !comfort.reduceMotion) {
        val inf = rememberInfiniteTransition(label = "statusDot")
        val a by inf.animateFloat(
            initialValue = 0.35f,
            targetValue = 1.0f,
            animationSpec = infiniteRepeatable(
                animation = tween(durationMillis = 700, easing = FastOutSlowInEasing),
                repeatMode = RepeatMode.Reverse,
            ),
            label = "dotAlpha",
        )
        a
    } else {
        1.0f
    }

    Row(
        modifier = modifier
            .fillMaxWidth()
            .height(56.dp)
            .padding(horizontal = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Image(
                painter = painterResource(id = R.drawable.ic_oryon_mark),
                contentDescription = "Oryon logo",
                modifier = Modifier.size(20.dp),
            )
            Spacer(modifier = Modifier.width(6.dp))
            Text(
                text = "ORYON",
                color = OryonColors.Primary,
                fontSize = 14.5.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 2.2.sp,
                maxLines = 1,
            )
        }

        Spacer(modifier = Modifier.width(10.dp))

        // Center hardware + model selector pill
        Box(
            modifier = Modifier
                .weight(1f)
                .widthIn(min = 104.dp)
                .height(48.dp)
                .oryonGlassSurface(
                    shape = RoundedCornerShape(24.dp),
                    reduceTransparency = comfort.reduceTransparency,
                    fillAlpha = 0.075f,
                    borderAlpha = 0.30f,
                )
                .clickable(onClick = onOpenSiliconControls)
                .padding(horizontal = 14.dp),
            contentAlignment = Alignment.CenterStart,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Box(
                    modifier = Modifier
                        .size(7.dp)
                        .clip(CircleShape)
                        .background(accentColor.copy(alpha = dotPulse)),
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = chipLabel,
                    color = OryonColors.Primary,
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f),
                )
                Spacer(modifier = Modifier.width(6.dp))
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_chevron_down),
                    contentDescription = "Open silicon controls",
                    modifier = Modifier.size(16.dp),
                )
            }
        }

        Spacer(modifier = Modifier.width(8.dp))

        // Top-right New Chat (+) button (44dp circle)
        Box(
            modifier = Modifier
                .size(44.dp)
                .oryonGlassSurface(
                    shape = CircleShape,
                    reduceTransparency = comfort.reduceTransparency,
                    fillAlpha = 0.075f,
                    borderAlpha = 0.30f,
                )
                .clickable(enabled = !isBusy, onClick = onNewChat),
            contentAlignment = Alignment.Center,
        ) {
            Image(
                painter = painterResource(id = R.drawable.ic_oryon_plus),
                contentDescription = "New chat",
                colorFilter = ColorFilter.tint(OryonColors.Secondary),
                modifier = Modifier.size(19.dp),
            )
        }

        Spacer(modifier = Modifier.width(8.dp))

        // Top-right Activity History button (44dp circle)
        Box(
            modifier = Modifier
                .size(44.dp)
                .oryonGlassSurface(
                    shape = CircleShape,
                    reduceTransparency = comfort.reduceTransparency,
                    fillAlpha = 0.075f,
                    borderAlpha = 0.30f,
                )
                .clickable(onClick = onOpenActivityHistory),
            contentAlignment = Alignment.Center,
        ) {
            Image(
                painter = painterResource(id = R.drawable.ic_oryon_history),
                contentDescription = "Activity history",
                colorFilter = ColorFilter.tint(OryonColors.Secondary),
                modifier = Modifier.size(20.dp),
            )
        }
    }
}

@Composable
fun OryonPrimaryPillButton(
    text: String,
    enabled: Boolean = true,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val fillBrush = Brush.horizontalGradient(
        0.0f to OryonColors.Primary,
        1.0f to Color(0xFFD5DCE6),
    )
    Box(
        modifier = modifier
            .height(52.dp)
            .alpha(if (enabled) 1f else 0.45f)
            .clip(RoundedCornerShape(26.dp))
            .background(fillBrush)
            .border(BorderStroke(1.dp, OryonColors.Primary), RoundedCornerShape(26.dp))
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            color = OryonColors.Background,
            fontSize = 14.sp,
            fontWeight = FontWeight.SemiBold,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
fun OryonSecondaryPillButton(
    text: String,
    enabled: Boolean = true,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val comfort = LocalOryonComfort.current
    Box(
        modifier = modifier
            .height(52.dp)
            .alpha(if (enabled) 1f else 0.45f)
            .oryonGlassSurface(
                shape = RoundedCornerShape(26.dp),
                reduceTransparency = comfort.reduceTransparency,
                fillAlpha = 0.09f,
                borderAlpha = 0.28f,
            )
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            color = OryonColors.Primary,
            fontSize = 14.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
