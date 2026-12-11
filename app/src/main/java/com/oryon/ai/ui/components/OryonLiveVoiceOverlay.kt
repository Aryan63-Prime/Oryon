package com.oryon.ai.ui.components

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.oryon.ai.ui.theme.LocalOryonComfort
import com.oryon.ai.ui.theme.OryonColors
import com.oryon.ai.ui.theme.oryonGlassSurface

/**
 * Compact Obsidian dark-glass overlay bar displayed above [OryonGlassComposer]
 * during Oryon Live offline voice sessions or continuous Audio Scribe recording.
 */
@Composable
fun OryonLiveVoiceOverlay(
    liveVoiceActive: Boolean,
    audioScribeActive: Boolean,
    isListening: Boolean,
    isTtsSpeaking: Boolean,
    isGenerating: Boolean,
    autoSpeakTts: Boolean,
    scribeWordCount: Int,
    partialTranscript: String,
    accentColor: Color,
    onInterruptAndListen: () -> Unit,
    onToggleAutoSpeakTts: () -> Unit,
    onSaveAndStopScribe: () -> Unit,
    onEndLiveVoice: () -> Unit,
    modifier: Modifier = Modifier,
) {
    if (!liveVoiceActive && !audioScribeActive) return
    val comfort = LocalOryonComfort.current

    val pulseAlpha = if (comfort.reduceMotion || (!isListening && !isTtsSpeaking && !audioScribeActive)) {
        1f
    } else {
        val transition = rememberInfiniteTransition(label = "liveVoicePulse")
        val anim by transition.animateFloat(
            initialValue = 0.35f,
            targetValue = 1f,
            animationSpec = infiniteRepeatable(
                animation = tween(durationMillis = 750, easing = LinearEasing),
                repeatMode = RepeatMode.Reverse,
            ),
            label = "livePulseAlpha",
        )
        anim
    }

    val statusLabel = when {
        audioScribeActive -> "Audio Scribe · $scribeWordCount ${if (scribeWordCount == 1) "word" else "words"}"
        isListening -> "Live Voice · Listening"
        isTtsSpeaking -> "Live Voice · Speaking"
        isGenerating -> "Live Voice · Thinking"
        else -> "Live Voice · Ready"
    }

    val dotColor = when {
        audioScribeActive || isTtsSpeaking -> OryonColors.AccentAmber
        isListening -> OryonColors.GpuGreen
        else -> accentColor
    }

    Column(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp)
            .oryonGlassSurface(
                shape = RoundedCornerShape(18.dp),
                reduceTransparency = comfort.reduceTransparency,
                fillAlpha = 0.085f,
                borderAlpha = 0.28f,
            )
            .padding(horizontal = 14.dp, vertical = 10.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.weight(1f),
            ) {
                Box(
                    modifier = Modifier
                        .size(8.dp)
                        .alpha(pulseAlpha)
                        .clip(CircleShape)
                        .background(dotColor),
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = statusLabel,
                    color = OryonColors.Primary,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }

            if (liveVoiceActive) {
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(12.dp))
                        .background(OryonColors.Card)
                        .border(
                            BorderStroke(
                                1.dp,
                                if (autoSpeakTts) accentColor.copy(alpha = 0.45f) else OryonColors.BorderSubtle,
                            ),
                            RoundedCornerShape(12.dp),
                        )
                        .clickable(onClick = onToggleAutoSpeakTts)
                        .padding(horizontal = 8.dp, vertical = 4.dp),
                ) {
                    Text(
                        text = if (autoSpeakTts) "TTS On" else "TTS Off",
                        color = if (autoSpeakTts) accentColor else OryonColors.Muted,
                        fontSize = 10.5.sp,
                        fontFamily = FontFamily.Monospace,
                    )
                }
            }
        }

        if (partialTranscript.isNotBlank()) {
            Spacer(modifier = Modifier.height(6.dp))
            Text(
                text = partialTranscript,
                color = OryonColors.Secondary,
                fontSize = 12.sp,
                lineHeight = 16.sp,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
        }

        Spacer(modifier = Modifier.height(8.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            if (liveVoiceActive) {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(12.dp))
                        .background(OryonColors.Card)
                        .border(BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)), RoundedCornerShape(12.dp))
                        .clickable(onClick = onInterruptAndListen)
                        .padding(vertical = 7.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = if (isTtsSpeaking || isGenerating) "Interrupt & Speak" else if (isListening) "Restart Mic" else "Speak",
                        color = accentColor,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }

            if (audioScribeActive) {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(12.dp))
                        .background(OryonColors.Card)
                        .border(BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)), RoundedCornerShape(12.dp))
                        .clickable(onClick = onSaveAndStopScribe)
                        .padding(vertical = 7.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = "Save & Stop",
                        color = accentColor,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }

            if (liveVoiceActive) {
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(12.dp))
                        .background(OryonColors.GlassInset)
                        .border(BorderStroke(1.dp, OryonColors.ErrorRed.copy(alpha = 0.4f)), RoundedCornerShape(12.dp))
                        .clickable(onClick = onEndLiveVoice)
                        .padding(horizontal = 12.dp, vertical = 7.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = "End Live",
                        color = OryonColors.ErrorRed,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }
        }
    }
}
