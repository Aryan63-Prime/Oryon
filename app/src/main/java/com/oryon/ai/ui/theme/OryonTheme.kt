package com.oryon.ai.ui.theme

import androidx.compose.animation.core.Spring
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * Exact Obsidian design tokens extracted from Oryon AI Figma screens 01–24.
 */
object OryonColors {
    val Background = Color(0xFF05070B)
    val Card = Color(0xFF0D1119)
    val RailBacking = Color(0xFF0B0F17)
    val UserBubble = Color(0xFF161D2B)
    val SheetOpaque = Color(0xFF0E131D)
    val SheetGlass = Color(0xE00E131D) // 88% sheet surface over scrim
    val GlassControl = Color(0x14F1F5F9) // ~7.8%
    val GlassControlOpaque = Color(0xFF141B29)
    val GlassComposer = Color(0x1BF1F5F9) // 10.5%
    val GlassComposerOpaque = Color(0xFF151C2A)
    val GlassInset = Color(0x08F1F5F9) // 3%
    val Scrim = Color(0xA605070B) // 65% backdrop

    val Primary = Color(0xFFF1F5F9)
    val Secondary = Color(0xFFA0A9B8)
    val Muted = Color(0xFF7B8798)

    val AccentAmber = Color(0xFFF5A524)
    val CpuCyan = Color(0xFF38BDF8)
    val GpuGreen = Color(0xFF22C55E)
    val ErrorRed = Color(0xFFEF4444)

    val BorderSubtle = Color.White.copy(alpha = 0.08f)
    val BorderGlassSoft = Color.White.copy(alpha = 0.16f)
    val BorderGlass = Color.White.copy(alpha = 0.28f)
    val BorderGlassStrong = Color.White.copy(alpha = 0.34f)
    val SpecularRim = Color.White.copy(alpha = 0.14f)
}

object OryonMotionTokens {
    const val SPINNER_REV_MS = 1600
    const val HORIZON_PULSE_MS = 4800
    const val CONTOUR_BREATHE_MS = 9600
    const val CURSOR_BLINK_MS = 900
    const val SCRIM_FADE_MS = 240
    const val SHEET_STIFFNESS = Spring.StiffnessMediumLow
    const val SHEET_DAMPING = 0.84f
}

@Immutable
data class OryonComfortState(
    val reduceMotion: Boolean = false,
    val reduceTransparency: Boolean = false,
)

val LocalOryonComfort = staticCompositionLocalOf { OryonComfortState() }

val OryonTypography = Typography(
    displaySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 34.sp,
        lineHeight = 42.sp,
        letterSpacing = (-1.1).sp,
        color = OryonColors.Primary,
    ),
    headlineMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 29.sp,
        lineHeight = 36.sp,
        letterSpacing = (-0.75).sp,
        color = OryonColors.Primary,
    ),
    headlineSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 22.sp,
        lineHeight = 30.sp,
        letterSpacing = (-0.4).sp,
        color = OryonColors.Primary,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 16.sp,
        lineHeight = 24.sp,
        color = OryonColors.Primary,
    ),
    titleSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 14.sp,
        lineHeight = 21.sp,
        color = OryonColors.Primary,
    ),
    bodyLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 16.sp,
        lineHeight = 25.sp,
        color = OryonColors.Primary,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 21.5.sp,
        color = OryonColors.Secondary,
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 12.sp,
        lineHeight = 18.sp,
        color = OryonColors.Secondary,
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 11.5.sp,
        lineHeight = 16.sp,
        color = OryonColors.Primary,
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 11.sp,
        lineHeight = 15.sp,
        color = OryonColors.Muted,
    ),
)

private val OryonDarkColorScheme = darkColorScheme(
    primary = OryonColors.Primary,
    onPrimary = OryonColors.Background,
    secondary = OryonColors.AccentAmber,
    onSecondary = OryonColors.Background,
    tertiary = OryonColors.CpuCyan,
    background = OryonColors.Background,
    onBackground = OryonColors.Primary,
    surface = OryonColors.Card,
    onSurface = OryonColors.Primary,
    surfaceVariant = OryonColors.UserBubble,
    onSurfaceVariant = OryonColors.Secondary,
    outline = OryonColors.BorderSubtle,
    error = OryonColors.ErrorRed,
    onError = OryonColors.Primary,
)

@Composable
fun OryonTheme(
    comfort: OryonComfortState,
    content: @Composable () -> Unit,
) {
    CompositionLocalProvider(LocalOryonComfort provides comfort) {
        MaterialTheme(
            colorScheme = OryonDarkColorScheme,
            typography = OryonTypography,
            content = content,
        )
    }
}

/**
 * Applies Oryon's specular obsidian glass treatment, or switches cleanly
 * to opaque solid surfaces when Reduce Transparency is enabled.
 */
fun Modifier.oryonGlassSurface(
    shape: Shape = RoundedCornerShape(24.dp),
    reduceTransparency: Boolean = false,
    fillAlpha: Float = 0.075f,
    borderAlpha: Float = 0.28f,
    borderWidth: Dp = 1.dp,
): Modifier {
    val clipped = this.clip(shape)
    return if (reduceTransparency) {
        clipped
            .background(OryonColors.Card, shape)
            .border(BorderStroke(borderWidth, Color.White.copy(alpha = 0.14f)), shape)
    } else {
        val base = Color(0xFFF1F5F9).copy(alpha = fillAlpha)
        val sheen = Brush.verticalGradient(
            0.0f to Color.White.copy(alpha = 0.045f),
            0.28f to Color.Transparent,
            1.0f to Color.White.copy(alpha = 0.01f),
        )
        clipped
            .background(base, shape)
            .background(sheen, shape)
            .border(BorderStroke(borderWidth, Color.White.copy(alpha = borderAlpha)), shape)
    }
}
