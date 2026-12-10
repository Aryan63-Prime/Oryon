package com.oryon.ai.ui.sheets

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.oryon.ai.R
import com.oryon.ai.agent.ActionRiskLevel
import com.oryon.ai.agent.CompiledWorkflow
import com.oryon.ai.agent.PendingPhoneAction
import com.oryon.ai.agent.SlashCommandRegistry
import com.oryon.ai.agent.ToolDispatchSpec
import com.oryon.ai.ui.components.ChatMessage
import com.oryon.ai.ui.components.OryonPrimaryPillButton
import com.oryon.ai.ui.components.OryonSecondaryPillButton
import com.oryon.ai.ui.screens.OryonComfortSwitch
import com.oryon.ai.ui.theme.LocalOryonComfort
import com.oryon.ai.ui.theme.OryonColors
import com.oryon.ai.ui.theme.OryonMotionTokens
import com.oryon.ai.ui.theme.oryonGlassSurface
import kotlinx.coroutines.delay
import java.util.Locale
import kotlin.math.roundToInt

enum class ActiveModalSheet {
    SILICON_CONTROLS,
    ADD_TO_CHAT,
    VERIFICATION,
    CONFIRM_PHONE_ACTION,
    ACCESSIBILITY_ONBOARDING,
    SAVE_MACRO,
}

data class DeviceTelemetrySnapshot(
    val usedRamGb: Float,
    val totalRamGb: Float,
    val freeStorageGb: Float,
)

/**
 * Shared floating Obsidian sheet shell matching Figma Screens 03, 04, 14, 24.
 */
@Composable
fun OryonFloatingModalHost(
    visible: Boolean,
    onDismiss: () -> Unit,
    content: @Composable () -> Unit,
) {
    val comfort = LocalOryonComfort.current

    AnimatedVisibility(
        visible = visible,
        enter = fadeIn(tween(if (comfort.reduceMotion) 80 else OryonMotionTokens.SCRIM_FADE_MS)),
        exit = fadeOut(tween(if (comfort.reduceMotion) 60 else 180)),
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(if (comfort.reduceTransparency) Color(0xCC05070B) else OryonColors.Scrim)
                .clickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                    onClick = onDismiss,
                ),
            contentAlignment = Alignment.BottomCenter,
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(start = 12.dp, end = 12.dp, bottom = 14.dp)
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null,
                        onClick = {}, // absorb outside clicks inside sheet
                    ),
            ) {
                content()
            }
        }
    }
}

@Composable
private fun OryonSheetContainer(
    modifier: Modifier = Modifier,
    content: @Composable () -> Unit,
) {
    val comfort = LocalOryonComfort.current
    val shape = RoundedCornerShape(36.dp)
    val sheetBase = if (comfort.reduceTransparency) OryonColors.SheetOpaque else OryonColors.SheetGlass
    val glassWhitewash = Color(0xFFF1F5F9).copy(alpha = if (comfort.reduceTransparency) 0.0f else 0.045f)
    val specularBrush = Brush.linearGradient(
        0.14f to Color.White.copy(alpha = if (comfort.reduceTransparency) 0.0f else 0.035f),
        0.50f to Color.Transparent,
        0.86f to Color.White.copy(alpha = if (comfort.reduceTransparency) 0.0f else 0.01f),
    )

    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(shape)
            .background(sheetBase)
            .background(glassWhitewash)
            .background(specularBrush)
            .border(
                BorderStroke(1.dp, Color.White.copy(alpha = if (comfort.reduceTransparency) 0.16f else 0.30f)),
                shape,
            )
            .padding(horizontal = 19.dp, vertical = 12.dp),
    ) {
        // Sheet grab handle
        Box(
            modifier = Modifier
                .align(Alignment.CenterHorizontally)
                .width(44.dp)
                .height(4.dp)
                .clip(RoundedCornerShape(2.dp))
                .background(OryonColors.Secondary.copy(alpha = 0.40f)),
        )
        Spacer(modifier = Modifier.height(14.dp))
        content()
    }
}

/**
 * Screen 04 · Silicon & model controls sheet (`11:515`), wired directly to live
 * OryonEngine / NpuLiteRtEngine backend switching, threads, temperature, RAM, and storage.
 */
@Composable
fun SiliconControlsSheetContent(
    selectedBackend: Int,
    onSelectBackend: (Int) -> Unit,
    modelTitle: String,
    modelFormatLabel: String,
    supportedEnginesLabel: String,
    statusText: String,
    thermalLabel: String,
    thermalThrottled: Boolean,
    threads: Int,
    threadsEnabled: Boolean,
    onThreadsChange: (Int) -> Unit,
    temperature: Float,
    onTemperatureChange: (Float) -> Unit,
    systemPrompt: String,
    onSystemPromptChange: (String) -> Unit,
    topK: Int,
    onTopKChange: (Int) -> Unit,
    topP: Float,
    onTopPChange: (Float) -> Unit,
    maxOutputTokens: Int,
    onMaxOutputTokensChange: (Int) -> Unit,
    thinkingEnabled: Boolean,
    supportsThinking: Boolean,
    onThinkingChange: (Boolean) -> Unit,
    speculativeDecoding: Boolean,
    supportsSpeculativeDecoding: Boolean,
    onSpeculativeDecodingChange: (Boolean) -> Unit,
    toolsEnabled: Boolean,
    supportsFunctionCalling: Boolean,
    onToolsEnabledChange: (Boolean) -> Unit,
    isLiteRtModel: Boolean,
    canReloadLastModel: Boolean,
    onReloadLastModel: () -> Unit,
    telemetry: DeviceTelemetrySnapshot,
    controlsEnabled: Boolean,
    accentColor: Color,
    onLoadModel: () -> Unit,
    onDismiss: () -> Unit,
) {
    val comfort = LocalOryonComfort.current
    var showAdvancedInference by remember { mutableStateOf(false) }

    // Staggered reveal matching Figma 11:523 (60ms), 21:746 (100ms), 11:543 (140ms)
    var revealStage by remember { mutableStateOf(if (comfort.reduceMotion) 3 else 0) }
    LaunchedEffect(Unit) {
        if (!comfort.reduceMotion) {
            revealStage = 1
            delay(55)
            revealStage = 2
            delay(55)
            revealStage = 3
        }
    }
    val card1Alpha by animateFloatAsState(if (revealStage >= 1) 1f else 0f, tween(180), label = "s1")
    val card2Alpha by animateFloatAsState(if (revealStage >= 2) 1f else 0f, tween(180), label = "s2")
    val card3Alpha by animateFloatAsState(if (revealStage >= 3) 1f else 0f, tween(180), label = "s3")

    OryonSheetContainer {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(max = 680.dp)
                .verticalScroll(rememberScrollState()),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.Top,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Silicon & model",
                        color = OryonColors.Primary,
                        fontSize = 22.sp,
                        fontWeight = FontWeight.Medium,
                    )
                    Spacer(modifier = Modifier.height(4.dp))
                    Text(
                        text = "Capabilities checked for this package.",
                        color = OryonColors.Secondary,
                        fontSize = 13.sp,
                    )
                }
                Box(
                    modifier = Modifier
                        .size(48.dp)
                        .oryonGlassSurface(
                            shape = CircleShape,
                            reduceTransparency = comfort.reduceTransparency,
                            fillAlpha = 0.08f,
                            borderAlpha = 0.30f,
                        )
                        .clickable(onClick = onDismiss),
                    contentAlignment = Alignment.Center,
                ) {
                    Image(
                        painter = painterResource(id = R.drawable.ic_oryon_close),
                        contentDescription = "Close silicon controls",
                        modifier = Modifier.size(20.dp),
                    )
                }
            }

            Spacer(modifier = Modifier.height(16.dp))

            // 3-Segment Hardware Selector: CPU (1), GPU (2), NPU (3)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .alpha(card1Alpha)
                    .height(56.dp)
                    .clip(RoundedCornerShape(20.dp))
                    .background(OryonColors.GlassInset)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(20.dp))
                    .padding(3.dp),
                horizontalArrangement = Arrangement.spacedBy(2.dp),
            ) {
                val backends = listOf(
                    Triple(1, "CPU", OryonColors.CpuCyan),
                    Triple(2, "GPU", OryonColors.GpuGreen),
                    Triple(3, "NPU", OryonColors.AccentAmber),
                )
                backends.forEach { (mode, label, dotColor) ->
                    val isSelected = selectedBackend == mode
                    val chipModifier = if (isSelected) {
                        Modifier.oryonGlassSurface(
                            shape = RoundedCornerShape(14.dp),
                            reduceTransparency = comfort.reduceTransparency,
                            fillAlpha = 0.08f,
                            borderAlpha = 0.34f,
                        )
                    } else {
                        Modifier.clip(RoundedCornerShape(14.dp))
                    }
                    Row(
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp)
                            .then(chipModifier)
                            .clickable(enabled = controlsEnabled) { onSelectBackend(mode) },
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Box(
                            modifier = Modifier
                                .size(7.dp)
                                .clip(CircleShape)
                                .background(if (isSelected) dotColor else OryonColors.Muted),
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = label,
                            color = if (isSelected) dotColor else OryonColors.Secondary,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Medium,
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(14.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Image(
                        painter = painterResource(id = R.drawable.ic_oryon_chip),
                        contentDescription = null,
                        modifier = Modifier.size(20.dp),
                    )
                    Spacer(modifier = Modifier.width(10.dp))
                    Text(
                        text = "Snapdragon 8 Elite · Hexagon V79",
                        color = OryonColors.Muted,
                        fontSize = 11.sp,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Medium,
                    )
                }
                Text(
                    text = thermalLabel,
                    color = if (thermalThrottled) OryonColors.ErrorRed else accentColor,
                    fontSize = 10.5.sp,
                    fontFamily = FontFamily.Monospace,
                    fontWeight = FontWeight.Medium,
                )
            }

            Spacer(modifier = Modifier.height(14.dp))

            // Imported model capabilities card (`21:746`)
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .alpha(card2Alpha)
                    .clip(RoundedCornerShape(20.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(20.dp))
                    .padding(horizontal = 14.dp, vertical = 12.dp),
            ) {
                Text(
                    text = modelTitle,
                    color = OryonColors.Primary,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Spacer(modifier = Modifier.height(4.dp))
                Text(
                    text = modelFormatLabel,
                    color = OryonColors.Muted,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Spacer(modifier = Modifier.height(10.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(1.dp)
                        .background(OryonColors.BorderSubtle),
                )
                Spacer(modifier = Modifier.height(10.dp))
                Text(
                    text = supportedEnginesLabel,
                    color = OryonColors.Muted,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }

            Spacer(modifier = Modifier.height(16.dp))

            // Memory bar with real device RAM usage
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "Memory",
                    color = OryonColors.Primary,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Medium,
                )
                Text(
                    text = "${"%.1f".format(Locale.US, telemetry.usedRamGb)} / ${"%.1f".format(Locale.US, telemetry.totalRamGb)} GB",
                    color = OryonColors.Muted,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                )
            }
            Spacer(modifier = Modifier.height(8.dp))
            val memFraction = if (telemetry.totalRamGb > 0f) {
                (telemetry.usedRamGb / telemetry.totalRamGb).coerceIn(0.05f, 1f)
            } else {
                0.2f
            }
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(3.dp)
                    .clip(RoundedCornerShape(1.5.dp))
                    .background(OryonColors.BorderSubtle),
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth(memFraction)
                        .height(3.dp)
                        .clip(RoundedCornerShape(1.5.dp))
                        .background(accentColor),
                )
            }
            Spacer(modifier = Modifier.height(6.dp))
            Text(
                text = "LPDDR5X · Dynamic KV-Cache",
                color = OryonColors.Muted,
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
            )

            if (canReloadLastModel) {
                Spacer(modifier = Modifier.height(12.dp))
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(48.dp)
                        .oryonGlassSurface(
                            shape = RoundedCornerShape(18.dp),
                            reduceTransparency = comfort.reduceTransparency,
                            fillAlpha = 0.085f,
                            borderAlpha = 0.28f,
                        )
                        .clickable(enabled = controlsEnabled, onClick = onReloadLastModel)
                        .padding(horizontal = 14.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "Reload cached model",
                        color = OryonColors.Primary,
                        fontSize = 13.5.sp,
                        fontWeight = FontWeight.Medium,
                    )
                    Text(
                        text = "Resume",
                        color = accentColor,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }

            Spacer(modifier = Modifier.height(16.dp))

            // Load Model row (`11:543`)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .alpha(card3Alpha)
                    .height(56.dp)
                    .oryonGlassSurface(
                        shape = RoundedCornerShape(20.dp),
                        reduceTransparency = comfort.reduceTransparency,
                        fillAlpha = 0.08f,
                        borderAlpha = 0.30f,
                    )
                    .clickable(enabled = controlsEnabled, onClick = onLoadModel)
                    .padding(horizontal = 15.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_folder),
                    contentDescription = null,
                    modifier = Modifier.size(20.dp),
                )
                Spacer(modifier = Modifier.width(12.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Load Model",
                        color = OryonColors.Primary,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium,
                    )
                    Text(
                        text = ".litertlm / .gguf · ${"%.1f".format(Locale.US, telemetry.freeStorageGb)} GB free",
                        color = OryonColors.Secondary,
                        fontSize = 11.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_chevron_right),
                    contentDescription = "Browse models",
                    modifier = Modifier.size(18.dp),
                )
            }

            Spacer(modifier = Modifier.height(10.dp))

            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    modifier = Modifier
                        .size(5.dp)
                        .clip(CircleShape)
                        .background(accentColor),
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = statusText,
                    color = OryonColors.Muted,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }

            Spacer(modifier = Modifier.height(16.dp))

            // CPU fallback threads slider (`11:555` - disabled cleanly on NPU)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .alpha(if (threadsEnabled) 1f else 0.55f),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "CPU fallback threads",
                    color = OryonColors.Primary,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                )
                Text(
                    text = threads.toString(),
                    color = OryonColors.Primary,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
            Spacer(modifier = Modifier.height(2.dp))
            OryonPrecisionSlider(
                value = threads.toFloat(),
                valueRange = 1f..8f,
                steps = 7,
                enabled = controlsEnabled && threadsEnabled,
                onValueChange = { onThreadsChange(it.roundToInt().coerceIn(1, 8)) },
            )
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .alpha(if (threadsEnabled) 1f else 0.45f),
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text("1 thread", color = OryonColors.Secondary, fontSize = 11.sp)
                Text("8 threads", color = OryonColors.Secondary, fontSize = 11.sp)
            }
            Spacer(modifier = Modifier.height(6.dp))
            Text(
                text = "Threads apply only on CPU; NPU / GPU scheduling is managed by the runtime.",
                color = OryonColors.Secondary,
                fontSize = 11.sp,
                lineHeight = 16.sp,
            )

            Spacer(modifier = Modifier.height(18.dp))

            // Temperature slider (`11:563`)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "Temperature",
                    color = OryonColors.Primary,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                )
                Text(
                    text = "%.1f".format(Locale.US, temperature),
                    color = OryonColors.Primary,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
            Spacer(modifier = Modifier.height(2.dp))
            OryonPrecisionSlider(
                value = temperature,
                valueRange = 0f..1.2f,
                steps = 0,
                enabled = controlsEnabled,
                onValueChange = onTemperatureChange,
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text("Precise", color = OryonColors.Secondary, fontSize = 11.sp)
                Text("Creative", color = OryonColors.Secondary, fontSize = 11.sp)
            }

            Spacer(modifier = Modifier.height(16.dp))

            // Expandable LiteRT-LM / Runtime ConversationConfig & System Prompt controls
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(20.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(20.dp))
                    .padding(horizontal = 14.dp, vertical = 12.dp),
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { showAdvancedInference = !showAdvancedInference },
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column {
                        Text(
                            text = "Inference & Prompt Controls",
                            color = OryonColors.Primary,
                            fontSize = 13.5.sp,
                            fontWeight = FontWeight.Medium,
                        )
                        Text(
                            text = "Top-K $topK · Top-P ${"%.2f".format(Locale.US, topP)} · Max $maxOutputTokens tok",
                            color = OryonColors.Muted,
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                        )
                    }
                    Image(
                        painter = painterResource(id = R.drawable.ic_oryon_chevron_down),
                        contentDescription = if (showAdvancedInference) "Collapse" else "Expand",
                        modifier = Modifier
                            .size(16.dp)
                            .rotate(if (showAdvancedInference) 0f else -90f),
                    )
                }

                AnimatedVisibility(visible = showAdvancedInference) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(top = 14.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            Text(
                                text = "System prompt",
                                color = OryonColors.Primary,
                                fontSize = 13.sp,
                                fontWeight = FontWeight.Medium,
                            )
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(min = 52.dp, max = 96.dp)
                                    .clip(RoundedCornerShape(14.dp))
                                    .background(OryonColors.GlassInset)
                                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(14.dp))
                                    .padding(horizontal = 12.dp, vertical = 10.dp),
                            ) {
                                if (systemPrompt.isEmpty()) {
                                    Text(
                                        text = "Optional instruction (applied cleanly on new chats)...",
                                        color = OryonColors.Muted,
                                        fontSize = 12.sp,
                                    )
                                }
                                BasicTextField(
                                    value = systemPrompt,
                                    onValueChange = onSystemPromptChange,
                                    enabled = controlsEnabled,
                                    textStyle = TextStyle(
                                        color = OryonColors.Primary,
                                        fontSize = 12.5.sp,
                                        lineHeight = 17.sp,
                                    ),
                                    cursorBrush = SolidColor(accentColor),
                                    maxLines = 4,
                                    modifier = Modifier.fillMaxWidth(),
                                )
                            }
                        }

                        InferenceParamSlider(
                            title = "Top-K",
                            valueText = topK.toString(),
                            value = topK.toFloat(),
                            valueRange = 1f..100f,
                            steps = 99,
                            enabled = controlsEnabled && isLiteRtModel,
                            onValueChange = { onTopKChange(it.roundToInt().coerceIn(1, 100)) },
                            caption = if (isLiteRtModel) null else "Applies to .litertlm models",
                        )

                        InferenceParamSlider(
                            title = "Top-P",
                            valueText = "%.2f".format(Locale.US, topP),
                            value = topP,
                            valueRange = 0.10f..1.00f,
                            steps = 18,
                            enabled = controlsEnabled && isLiteRtModel,
                            onValueChange = { onTopPChange(((it * 20f).roundToInt() / 20f).coerceIn(0.10f, 1.00f)) },
                            caption = null,
                        )

                        InferenceParamSlider(
                            title = "Max output tokens",
                            valueText = maxOutputTokens.toString(),
                            value = maxOutputTokens.toFloat(),
                            valueRange = 128f..4096f,
                            steps = 31,
                            enabled = controlsEnabled,
                            onValueChange = { onMaxOutputTokensChange(((it / 128f).roundToInt() * 128).coerceIn(128, 4096)) },
                            caption = if (isLiteRtModel) null else "Rust core caps generation at 1024 tokens",
                        )

                        InferenceToggleRow(
                            title = "Thinking mode",
                            subtitle = if (supportsThinking) {
                                "Expose model reasoning trace before reply"
                            } else {
                                "Unavailable on current model"
                            },
                            checked = thinkingEnabled && supportsThinking,
                            enabled = controlsEnabled && supportsThinking,
                            onCheckedChange = onThinkingChange,
                        )

                        InferenceToggleRow(
                            title = "Speculative decoding",
                            subtitle = if (supportsSpeculativeDecoding) {
                                "Enable MTP / draft token acceleration"
                            } else {
                                "Unavailable on current model"
                            },
                            checked = speculativeDecoding && supportsSpeculativeDecoding,
                            enabled = controlsEnabled && supportsSpeculativeDecoding,
                            onCheckedChange = onSpeculativeDecodingChange,
                        )

                        InferenceToggleRow(
                            title = "Offline Phone Agent",
                            subtitle = if (isLiteRtModel && supportsFunctionCalling) {
                                "Native ToolSet · screen, apps, torch, alarm, DND, SMS & math"
                            } else {
                                "Prompt ReAct Agent · screen, apps, torch, alarm, DND, SMS & math"
                            },
                            checked = toolsEnabled,
                            enabled = controlsEnabled,
                            onCheckedChange = onToolsEnabledChange,
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(8.dp))
        }
    }
}

@Composable
private fun InferenceParamSlider(
    title: String,
    valueText: String,
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    steps: Int,
    enabled: Boolean,
    onValueChange: (Float) -> Unit,
    caption: String?,
) {
    Column(modifier = Modifier.alpha(if (enabled) 1f else 0.55f)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(title, color = OryonColors.Primary, fontSize = 13.sp, fontWeight = FontWeight.Medium)
            Text(valueText, color = OryonColors.Primary, fontSize = 13.sp, fontFamily = FontFamily.Monospace)
        }
        OryonPrecisionSlider(
            value = value,
            valueRange = valueRange,
            steps = steps,
            enabled = enabled,
            onValueChange = onValueChange,
        )
        if (!caption.isNullOrBlank()) {
            Text(caption, color = OryonColors.Muted, fontSize = 10.5.sp)
        }
    }
}

@Composable
private fun InferenceToggleRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    enabled: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .alpha(if (enabled) 1f else 0.55f),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
            Text(title, color = OryonColors.Primary, fontSize = 13.sp, fontWeight = FontWeight.Medium)
            Text(subtitle, color = OryonColors.Secondary, fontSize = 11.sp, lineHeight = 15.sp)
        }
        OryonComfortSwitch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            enabled = enabled,
        )
    }
}

/**
 * Custom 2dp hairline track + glowing 22dp circular thumb matching Figma SVGs
 * `imgTemperatureAdjustment_60bc7.svg` & `imgThreadsAdjustment_40da3.svg`.
 */
@Composable
fun OryonPrecisionSlider(
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    steps: Int,
    enabled: Boolean,
    onValueChange: (Float) -> Unit,
    modifier: Modifier = Modifier,
) {
    val span = (valueRange.endInclusive - valueRange.start).coerceAtLeast(1e-4f)
    val fraction = ((value - valueRange.start) / span).coerceIn(0f, 1f)

    fun mapOffsetToValue(xPx: Float, widthPx: Float): Float {
        if (widthPx <= 0f) return value
        val rawFrac = (xPx / widthPx).coerceIn(0f, 1f)
        val raw = valueRange.start + rawFrac * span
        return if (steps > 0) {
            val idx = ((raw - valueRange.start) / (span / steps)).roundToInt().coerceIn(0, steps)
            valueRange.start + idx * (span / steps)
        } else {
            (raw * 10f).roundToInt() / 10f
        }
    }

    BoxWithConstraints(
        modifier = modifier
            .fillMaxWidth()
            .height(40.dp)
            .alpha(if (enabled) 1f else 0.45f)
            .semantics {
                progressBarRangeInfo = ProgressBarRangeInfo(value, valueRange, steps)
            }
            .pointerInput(enabled, valueRange, steps) {
                if (!enabled) return@pointerInput
                detectTapGestures { pos ->
                    onValueChange(mapOffsetToValue(pos.x, size.width.toFloat()))
                }
            }
            .pointerInput(enabled, valueRange, steps) {
                if (!enabled) return@pointerInput
                detectHorizontalDragGestures { change, _ ->
                    change.consume()
                    onValueChange(mapOffsetToValue(change.position.x, size.width.toFloat()))
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val cy = size.height / 2f
            val trackHeight = 2.dp.toPx()
            val thumbRadius = 11.dp.toPx()
            val usableWidth = (size.width - thumbRadius * 2f).coerceAtLeast(1f)
            val thumbCx = thumbRadius + usableWidth * fraction

            drawRoundRect(
                color = Color.White.copy(alpha = if (enabled) 0.10f else 0.18f),
                topLeft = Offset(0f, cy - trackHeight / 2f),
                size = Size(size.width, trackHeight),
                cornerRadius = CornerRadius(trackHeight / 2f, trackHeight / 2f),
            )
            drawRoundRect(
                color = if (enabled) OryonColors.Secondary else OryonColors.Secondary.copy(alpha = 0.55f),
                topLeft = Offset(0f, cy - trackHeight / 2f),
                size = Size(thumbCx, trackHeight),
                cornerRadius = CornerRadius(trackHeight / 2f, trackHeight / 2f),
            )
            drawCircle(
                color = if (enabled) OryonColors.Primary else Color(0xFFB8BFCF),
                radius = thumbRadius,
                center = Offset(thumbCx, cy),
            )
            drawCircle(
                color = OryonColors.Primary.copy(alpha = 0.18f),
                radius = thumbRadius - 0.5.dp.toPx(),
                center = Offset(thumbCx, cy),
                style = androidx.compose.ui.graphics.drawscope.Stroke(width = 1.dp.toPx()),
            )
        }
    }
}

/**
 * Screen 14 · Add to this chat sheet (`21:1232`).
 */
@Composable
fun AddToChatSheetContent(
    hasMessages: Boolean,
    supportsVision: Boolean,
    supportsAudio: Boolean,
    isRecordingVoice: Boolean,
    onAttachDocument: () -> Unit,
    onAttachGalleryImage: () -> Unit,
    onCaptureCameraPhoto: () -> Unit,
    onToggleVoiceRecording: () -> Unit,
    onLoadModel: () -> Unit,
    onNewChat: () -> Unit,
    onDismiss: () -> Unit,
) {
    val comfort = LocalOryonComfort.current

    OryonSheetContainer {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(max = 620.dp)
                .verticalScroll(rememberScrollState()),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.Top,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Add to this chat",
                        color = OryonColors.Primary,
                        fontSize = 22.sp,
                        fontWeight = FontWeight.Medium,
                    )
                    Spacer(modifier = Modifier.height(4.dp))
                    Text(
                        text = "Choose what Oryon can use.",
                        color = OryonColors.Secondary,
                        fontSize = 14.sp,
                    )
                }
                Box(
                    modifier = Modifier
                        .size(48.dp)
                        .oryonGlassSurface(
                            shape = CircleShape,
                            reduceTransparency = comfort.reduceTransparency,
                            fillAlpha = 0.08f,
                            borderAlpha = 0.20f,
                        )
                        .clickable(onClick = onDismiss),
                    contentAlignment = Alignment.Center,
                ) {
                    Image(
                        painter = painterResource(id = R.drawable.ic_oryon_close),
                        contentDescription = "Close",
                        modifier = Modifier.size(20.dp),
                    )
                }
            }

            Spacer(modifier = Modifier.height(16.dp))

            AddOptionCard(
                iconRes = R.drawable.ic_oryon_folder,
                title = "File from device",
                subtitle = "Text, Markdown, or code. Only selected files.",
                onClick = {
                    onDismiss()
                    onAttachDocument()
                },
            )
            Spacer(modifier = Modifier.height(10.dp))
            AddOptionCard(
                iconRes = R.drawable.ic_oryon_image,
                title = "Image from gallery",
                subtitle = if (supportsVision) "Attach a local image for vision reasoning." else "Requires a vision-capable .litertlm model.",
                enabled = supportsVision,
                onClick = {
                    onDismiss()
                    onAttachGalleryImage()
                },
            )
            Spacer(modifier = Modifier.height(10.dp))
            AddOptionCard(
                iconRes = R.drawable.ic_oryon_camera,
                title = "Camera photo",
                subtitle = if (supportsVision) "Capture a photo directly for on-device analysis." else "Requires a vision-capable .litertlm model.",
                enabled = supportsVision,
                onClick = {
                    onDismiss()
                    onCaptureCameraPhoto()
                },
            )
            Spacer(modifier = Modifier.height(10.dp))
            AddOptionCard(
                iconRes = R.drawable.ic_oryon_mic,
                title = if (isRecordingVoice) "Stop voice recording" else "Record voice clip",
                subtitle = when {
                    isRecordingVoice -> "Finish local 16 kHz capture and attach."
                    supportsAudio -> "Capture 16 kHz WAV audio directly on device."
                    else -> "Requires an audio-capable .litertlm model."
                },
                enabled = supportsAudio || isRecordingVoice,
                onClick = {
                    onDismiss()
                    onToggleVoiceRecording()
                },
            )
            Spacer(modifier = Modifier.height(10.dp))
            AddOptionCard(
                iconRes = R.drawable.ic_oryon_chip,
                title = "Load local AI model",
                subtitle = "Select a .litertlm, .gguf, or .bin weights file.",
                onClick = {
                    onDismiss()
                    onLoadModel()
                },
            )
            Spacer(modifier = Modifier.height(10.dp))
            AddOptionCard(
                iconRes = R.drawable.ic_oryon_plus,
                title = "New chat",
                subtitle = if (hasMessages) "Save current thread to Activity and start fresh." else "Start a fresh offline thread.",
                onClick = {
                    onDismiss()
                    onNewChat()
                },
            )

            Spacer(modifier = Modifier.height(16.dp))
            Text(
                text = "Only what you choose. Processed on device.",
                color = OryonColors.Secondary,
                fontSize = 12.sp,
            )
            Spacer(modifier = Modifier.height(6.dp))
        }
    }
}

@Composable
private fun AddOptionCard(
    iconRes: Int,
    title: String,
    subtitle: String,
    enabled: Boolean = true,
    onClick: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .alpha(if (enabled) 1f else 0.45f)
            .heightIn(min = 72.dp)
            .clip(RoundedCornerShape(20.dp))
            .background(OryonColors.Card)
            .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(20.dp))
            .clickable(enabled = enabled, onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Image(
            painter = painterResource(id = iconRes),
            contentDescription = null,
            modifier = Modifier.size(22.dp),
        )
        Spacer(modifier = Modifier.width(16.dp))
        Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
            Text(
                text = title,
                color = OryonColors.Primary,
                fontSize = 15.5.sp,
                fontWeight = FontWeight.Medium,
            )
            Text(
                text = subtitle,
                color = OryonColors.Secondary,
                fontSize = 13.sp,
            )
        }
    }
}

/**
 * Verified local-execution sheet matching Screens 03 & 05 aesthetics.
 */
@Composable
fun VerificationSheetContent(
    message: ChatMessage,
    accentColor: Color,
    onCopyText: (String) -> Unit,
    onDismiss: () -> Unit,
) {
    val resolvedModel = message.modelName?.takeIf { it.isNotBlank() } ?: "Recorded on-device model"
    val resolvedAccelerator = message.acceleratorName?.takeIf { it.isNotBlank() } ?: "Local accelerator"
    OryonSheetContainer {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(
                modifier = Modifier
                    .size(40.dp)
                    .clip(RoundedCornerShape(14.dp))
                    .background(OryonColors.GlassControl)
                    .border(BorderStroke(1.dp, Color.White.copy(alpha = 0.15f)), RoundedCornerShape(14.dp)),
                contentAlignment = Alignment.Center,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_shield_check),
                    contentDescription = null,
                    colorFilter = ColorFilter.tint(accentColor),
                    modifier = Modifier.size(20.dp),
                )
            }
            Spacer(modifier = Modifier.width(14.dp))
            Column {
                Text(
                    text = "Verified On-Device Output",
                    color = OryonColors.Primary,
                    fontSize = 20.sp,
                    fontWeight = FontWeight.Medium,
                )
                Text(
                    text = "Executed locally without network calls.",
                    color = OryonColors.Secondary,
                    fontSize = 13.sp,
                )
            }
        }

        Spacer(modifier = Modifier.height(18.dp))

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(22.dp))
                .background(OryonColors.Card)
                .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(22.dp))
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(
                text = "RUNTIME PARAMETERS",
                color = OryonColors.Secondary,
                fontSize = 9.5.sp,
                fontWeight = FontWeight.Medium,
                letterSpacing = 1.3.sp,
            )
            VerifyParamRow("Model", resolvedModel)
            Box(Modifier.fillMaxWidth().height(1.dp).background(OryonColors.BorderSubtle))
            VerifyParamRow("Accelerator", resolvedAccelerator)
            Box(Modifier.fillMaxWidth().height(1.dp).background(OryonColors.BorderSubtle))
            VerifyParamRow("Telemetry", message.stats ?: "Local turn")
            val bm = message.benchmark
            if (bm != null) {
                Box(Modifier.fillMaxWidth().height(1.dp).background(OryonColors.BorderSubtle))
                VerifyParamRow("Decode speed", "${"%.1f".format(Locale.US, bm.decodeTokPerSec)} tok/s (${bm.decodeTokens} tok)")
                Box(Modifier.fillMaxWidth().height(1.dp).background(OryonColors.BorderSubtle))
                VerifyParamRow(
                    "Prefill & TTFT",
                    if (bm.prefillTokPerSec > 0.0) {
                        "${"%.1f".format(Locale.US, bm.prefillTokPerSec)} tok/s (${bm.prefillTokens} tok) · ${bm.ttftMs} ms"
                    } else {
                        "${bm.ttftMs} ms TTFT"
                    },
                )
                if (bm.initTimeSec > 0.0) {
                    Box(Modifier.fillMaxWidth().height(1.dp).background(OryonColors.BorderSubtle))
                    VerifyParamRow("Engine init", "${"%.2f".format(Locale.US, bm.initTimeSec)} s")
                }
            }
            Box(Modifier.fillMaxWidth().height(1.dp).background(OryonColors.BorderSubtle))
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("Network", color = OryonColors.Secondary, fontSize = 12.sp)
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(6.dp).clip(CircleShape).background(accentColor))
                    Spacer(Modifier.width(6.dp))
                    Text("Offline · Device only", color = accentColor, fontSize = 13.sp, fontWeight = FontWeight.Medium)
                }
            }
        }

        Spacer(modifier = Modifier.height(18.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            OryonSecondaryPillButton(
                text = "Close",
                onClick = onDismiss,
                modifier = Modifier.weight(0.4f),
            )
            OryonPrimaryPillButton(
                text = "Copy Output",
                onClick = {
                    onCopyText(message.text)
                    onDismiss()
                },
                modifier = Modifier.weight(0.6f),
            )
        }
        Spacer(modifier = Modifier.height(8.dp))
    }
}

@Composable
private fun VerifyParamRow(label: String, value: String) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.Top,
    ) {
        Text(
            text = label,
            color = OryonColors.Secondary,
            fontSize = 12.sp,
            modifier = Modifier.width(96.dp),
        )
        Text(
            text = value,
            color = OryonColors.Primary,
            fontSize = 12.5.sp,
            fontWeight = FontWeight.Medium,
            textAlign = TextAlign.End,
            modifier = Modifier.weight(1f),
        )
    }
}

/**
 * Full state view matching Figma Screen 07 (`Local model loading`) when warming a package,
 * or Screen 12 (`Compatibility fallback`) when load encounters a model/runtime error.
 */
@Composable
fun ModelStatusOverlayView(
    isLoading: Boolean,
    errorMessage: String?,
    modelTitle: String,
    statusDetail: String,
    accentColor: Color,
    onChooseAnotherModel: () -> Unit,
    onDismiss: () -> Unit,
) {
    val comfort = LocalOryonComfort.current

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(horizontal = 20.dp, vertical = 20.dp),
        verticalArrangement = Arrangement.SpaceBetween,
    ) {
        Column {
            Spacer(modifier = Modifier.height(8.dp))
            Text(
                text = if (isLoading) "LOCAL RUNTIME" else "RUNTIME NOTICE",
                color = OryonColors.Secondary,
                fontSize = 10.sp,
                fontWeight = FontWeight.Medium,
                letterSpacing = 1.6.sp,
            )
            Spacer(modifier = Modifier.height(12.dp))
            Text(
                text = if (isLoading) "Preparing your\nlocal model." else "Model load\ndidn't complete.",
                color = OryonColors.Primary,
                fontSize = 29.sp,
                lineHeight = 36.sp,
                fontWeight = FontWeight.Medium,
                letterSpacing = (-0.75).sp,
            )
            Spacer(modifier = Modifier.height(14.dp))
            Text(
                text = if (isLoading) {
                    "The package is already on your phone.\nVerifying weights and warming the accelerator."
                } else {
                    errorMessage ?: "Select another .litertlm, .gguf, or .bin file compatible with this device."
                },
                color = OryonColors.Secondary,
                fontSize = 14.sp,
                lineHeight = 21.5.sp,
            )

            Spacer(modifier = Modifier.height(28.dp))

            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(24.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(24.dp))
                    .padding(18.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(
                        modifier = Modifier.size(20.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        when {
                            isLoading && !comfort.reduceMotion -> {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(20.dp),
                                    color = accentColor,
                                    trackColor = accentColor.copy(alpha = 0.16f),
                                    strokeWidth = 2.dp,
                                    strokeCap = StrokeCap.Round,
                                )
                            }
                            isLoading -> {
                                Canvas(modifier = Modifier.size(20.dp)) {
                                    val strokePx = 2.dp.toPx()
                                    drawArc(
                                        color = accentColor.copy(alpha = 0.16f),
                                        startAngle = 0f,
                                        sweepAngle = 360f,
                                        useCenter = false,
                                        style = Stroke(width = strokePx),
                                    )
                                    drawArc(
                                        color = accentColor,
                                        startAngle = -90f,
                                        sweepAngle = 270f,
                                        useCenter = false,
                                        style = Stroke(width = strokePx, cap = StrokeCap.Round),
                                    )
                                }
                            }
                            else -> {
                                Image(
                                    painter = painterResource(id = R.drawable.ic_oryon_fallback_arrows),
                                    contentDescription = null,
                                    colorFilter = ColorFilter.tint(accentColor),
                                    modifier = Modifier.size(20.dp),
                                )
                            }
                        }
                    }
                    Spacer(modifier = Modifier.width(10.dp))
                    Text(
                        text = if (isLoading) "$modelTitle · loading" else "Compatibility check",
                        color = OryonColors.Primary,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }

                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(3.dp)
                        .clip(RoundedCornerShape(1.5.dp))
                        .background(OryonColors.BorderSubtle),
                ) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth(if (isLoading) 0.68f else 1f)
                            .height(3.dp)
                            .clip(RoundedCornerShape(1.5.dp))
                            .background(accentColor),
                    )
                }

                Text(
                    text = statusDetail,
                    color = OryonColors.Muted,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }

        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            if (!isLoading) {
                OryonPrimaryPillButton(
                    text = "Choose another model",
                    onClick = onChooseAnotherModel,
                    modifier = Modifier.fillMaxWidth(),
                )
                OryonSecondaryPillButton(
                    text = "Back to chat",
                    onClick = onDismiss,
                    modifier = Modifier.fillMaxWidth(),
                )
            } else {
                Text(
                    text = "Initializing local kernels directly into memory.",
                    color = OryonColors.Secondary,
                    fontSize = 12.sp,
                )
            }
        }
    }
}

/**
 * Confirmation gate shown before any external/irreversible phone action executes
 * (`Confirm Phone Action`: Action, Recipient, Message, Risk · External, Cancel, Approve & Run).
 */
@Composable
fun ConfirmPhoneActionSheetContent(
    action: PendingPhoneAction,
    accentColor: Color,
    onApprove: () -> Unit,
    onCancel: () -> Unit,
) {
    OryonSheetContainer {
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
                        .size(40.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .background(OryonColors.GlassControl)
                        .border(BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)), RoundedCornerShape(14.dp)),
                    contentAlignment = Alignment.Center,
                ) {
                    Image(
                        painter = painterResource(id = R.drawable.ic_oryon_shield_alert),
                        contentDescription = null,
                        colorFilter = ColorFilter.tint(accentColor),
                        modifier = Modifier.size(20.dp),
                    )
                }
                Spacer(modifier = Modifier.width(12.dp))
                Column {
                    Text(
                        text = "Confirm Phone Action",
                        color = OryonColors.Primary,
                        fontSize = 19.sp,
                        fontWeight = FontWeight.Medium,
                    )
                    Text(
                        text = "Review carefully before Oryon proceeds.",
                        color = OryonColors.Secondary,
                        fontSize = 12.5.sp,
                    )
                }
            }
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(14.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)), RoundedCornerShape(14.dp))
                    .padding(horizontal = 10.dp, vertical = 5.dp),
            ) {
                Text(
                    text = "Risk · ${action.risk}",
                    color = accentColor,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
        }

        Spacer(modifier = Modifier.height(16.dp))

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(22.dp))
                .background(OryonColors.Card)
                .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(22.dp))
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(
                text = "PENDING ACTION",
                color = OryonColors.Secondary,
                fontSize = 9.5.sp,
                fontWeight = FontWeight.Medium,
                letterSpacing = 1.3.sp,
            )
            VerifyParamRow("Action", action.action)
            Box(Modifier.fillMaxWidth().height(1.dp).background(OryonColors.BorderSubtle))
            VerifyParamRow("Recipient", action.recipient)
            Box(Modifier.fillMaxWidth().height(1.dp).background(OryonColors.BorderSubtle))
            VerifyParamRow("Message", action.message)
            Box(Modifier.fillMaxWidth().height(1.dp).background(OryonColors.BorderSubtle))
            val riskNote = if (action.action == "Send SMS") {
                "Risk · ${action.risk} (opens Messages composer)"
            } else {
                "Risk · ${action.risk} (requires your approval)"
            }
            VerifyParamRow("Risk", riskNote)
        }

        Spacer(modifier = Modifier.height(12.dp))
        Text(
            text = "Cancel or dismissing this sheet logs 'Paused / Not attempted' cleanly without executing the action.",
            color = OryonColors.Muted,
            fontSize = 11.5.sp,
            lineHeight = 16.sp,
        )

        Spacer(modifier = Modifier.height(16.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            OryonSecondaryPillButton(
                text = "Cancel",
                onClick = onCancel,
                modifier = Modifier.weight(0.42f),
            )
            OryonPrimaryPillButton(
                text = "Approve & Run",
                onClick = onApprove,
                modifier = Modifier.weight(0.58f),
            )
        }
        Spacer(modifier = Modifier.height(8.dp))
    }
}

/**
 * Accessibility onboarding sheet triggered automatically when `read_active_screen` runs
 * while Oryon Screen Assistant is disabled, or opened from Comfort & access.
 */
@Composable
fun AccessibilityOnboardingSheetContent(
    isEnabled: Boolean,
    accentColor: Color,
    onOpenSettings: () -> Unit,
    onDismiss: () -> Unit,
) {
    OryonSheetContainer {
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
                        .size(40.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .background(OryonColors.GlassControl)
                        .border(BorderStroke(1.dp, accentColor.copy(alpha = 0.40f)), RoundedCornerShape(14.dp)),
                    contentAlignment = Alignment.Center,
                ) {
                    Image(
                        painter = painterResource(id = R.drawable.ic_oryon_screen),
                        contentDescription = null,
                        colorFilter = ColorFilter.tint(accentColor),
                        modifier = Modifier.size(20.dp),
                    )
                }
                Spacer(modifier = Modifier.width(12.dp))
                Column {
                    Text(
                        text = "Screen Assistant",
                        color = OryonColors.Primary,
                        fontSize = 20.sp,
                        fontWeight = FontWeight.Medium,
                    )
                    Text(
                        text = if (isEnabled) "Accessibility permission active" else "Enable Android Accessibility access",
                        color = if (isEnabled) accentColor else OryonColors.Secondary,
                        fontSize = 12.5.sp,
                    )
                }
            }
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(14.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(14.dp))
                    .padding(horizontal = 10.dp, vertical = 5.dp),
            ) {
                Text(
                    text = if (isEnabled) "Active" else "Off",
                    color = if (isEnabled) accentColor else OryonColors.Secondary,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
        }

        Spacer(modifier = Modifier.height(16.dp))

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(22.dp))
                .background(OryonColors.Card)
                .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(22.dp))
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(
                text = "ON-DEVICE PRIVACY GUARANTEES",
                color = OryonColors.Secondary,
                fontSize = 9.5.sp,
                fontWeight = FontWeight.Medium,
                letterSpacing = 1.3.sp,
            )
            VerifyParamRow("Activation", "Reads active window only when you ask")
            Box(Modifier.fillMaxWidth().height(1.dp).background(OryonColors.BorderSubtle))
            VerifyParamRow("Exclusions", "Skips password & sensitive (API 34+) views")
            Box(Modifier.fillMaxWidth().height(1.dp).background(OryonColors.BorderSubtle))
            VerifyParamRow("Processing", "100% offline · zero network upload")
        }

        Spacer(modifier = Modifier.height(12.dp))
        Text(
            text = "In Android Settings -> Accessibility -> Downloaded apps, turn on Oryon Screen Assistant, then ask Oryon again.",
            color = OryonColors.Muted,
            fontSize = 11.5.sp,
            lineHeight = 16.5.sp,
        )

        Spacer(modifier = Modifier.height(16.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            OryonSecondaryPillButton(
                text = "Not now",
                onClick = onDismiss,
                modifier = Modifier.weight(0.40f),
            )
            OryonPrimaryPillButton(
                text = if (isEnabled) "Open Settings" else "Enable Access",
                onClick = {
                    onDismiss()
                    onOpenSettings()
                },
                modifier = Modifier.weight(0.60f),
            )
        }
        Spacer(modifier = Modifier.height(8.dp))
    }
}

/**
 * Lightweight modal sheet allowing the user to name and persist a verified >= 2 step
 * NPU agent trace as a 0-token deterministic slash macro in [WorkflowStore].
 */
@Composable
fun SaveMacroSheetContent(
    goalPrompt: String,
    steps: List<ToolDispatchSpec>,
    accentColor: Color,
    onSave: (slashName: String, title: String, triggerPhrase: String) -> Unit,
    onDismiss: () -> Unit,
) {
    val suggestedName = remember(goalPrompt) {
        val rawWord = goalPrompt
            .lowercase(Locale.US)
            .split(Regex("[^a-z0-9]+"))
            .firstOrNull { it.length >= 3 && it !in setOf("turn", "please", "set", "karo", "mera", "the", "and") }
            ?: "macro"
        val normalized = CompiledWorkflow.normalizeSlashName(rawWord)
        if (SlashCommandRegistry.isBuiltInCommand(normalized)) "${normalized}_macro" else normalized
    }
    var slashName by remember(suggestedName) { mutableStateOf(suggestedName) }
    var macroTitle by remember(goalPrompt) {
        mutableStateOf(
            goalPrompt.trim().take(36).ifBlank { "Compiled Macro" }
        )
    }
    var triggerPhrase by remember(goalPrompt) {
        mutableStateOf(goalPrompt.trim().take(80))
    }

    val normalizedPreview = CompiledWorkflow.normalizeSlashName(slashName)
    val collidesWithBuiltIn = SlashCommandRegistry.isBuiltInCommand(normalizedPreview)
    val hasExternalSteps = steps.any {
        it.toolName in setOf("open_app", "click_element", "type_text", "prepare_sms_draft")
    }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState()),
    ) {
        Text(
            text = "Save Instant Macro",
            color = OryonColors.Primary,
            fontSize = 20.sp,
            fontWeight = FontWeight.Medium,
        )
        Spacer(modifier = Modifier.height(4.dp))
        Text(
            text = "${steps.size} verified local steps · runs in <100 ms with 0 LLM tokens",
            color = OryonColors.Secondary,
            fontSize = 12.5.sp,
        )

        Spacer(modifier = Modifier.height(14.dp))

        Text(
            text = "SLASH COMMAND",
            color = OryonColors.Secondary,
            fontSize = 9.5.sp,
            fontWeight = FontWeight.Medium,
            letterSpacing = 1.2.sp,
        )
        Spacer(modifier = Modifier.height(6.dp))
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(16.dp))
                .background(OryonColors.Card)
                .border(
                    BorderStroke(
                        1.dp,
                        if (collidesWithBuiltIn) OryonColors.ErrorRed else OryonColors.BorderSubtle,
                    ),
                    RoundedCornerShape(16.dp),
                )
                .padding(horizontal = 14.dp, vertical = 12.dp),
        ) {
            BasicTextField(
                value = slashName,
                onValueChange = { slashName = it },
                singleLine = true,
                textStyle = TextStyle(
                    color = accentColor,
                    fontSize = 14.sp,
                    fontFamily = FontFamily.Monospace,
                    fontWeight = FontWeight.SemiBold,
                ),
                cursorBrush = SolidColor(accentColor),
                modifier = Modifier.fillMaxWidth(),
            )
        }
        if (collidesWithBuiltIn) {
            Spacer(modifier = Modifier.height(4.dp))
            Text(
                text = "$normalizedPreview is reserved by a built-in command; pick a unique name.",
                color = OryonColors.ErrorRed,
                fontSize = 11.sp,
            )
        }

        Spacer(modifier = Modifier.height(12.dp))
        Text(
            text = "TITLE",
            color = OryonColors.Secondary,
            fontSize = 9.5.sp,
            fontWeight = FontWeight.Medium,
            letterSpacing = 1.2.sp,
        )
        Spacer(modifier = Modifier.height(6.dp))
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(16.dp))
                .background(OryonColors.Card)
                .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(16.dp))
                .padding(horizontal = 14.dp, vertical = 12.dp),
        ) {
            BasicTextField(
                value = macroTitle,
                onValueChange = { macroTitle = it },
                singleLine = true,
                textStyle = TextStyle(color = OryonColors.Primary, fontSize = 13.5.sp),
                cursorBrush = SolidColor(accentColor),
                modifier = Modifier.fillMaxWidth(),
            )
        }

        Spacer(modifier = Modifier.height(12.dp))
        Text(
            text = "VOICE / TEXT TRIGGER PHRASE",
            color = OryonColors.Secondary,
            fontSize = 9.5.sp,
            fontWeight = FontWeight.Medium,
            letterSpacing = 1.2.sp,
        )
        Spacer(modifier = Modifier.height(6.dp))
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(16.dp))
                .background(OryonColors.Card)
                .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(16.dp))
                .padding(horizontal = 14.dp, vertical = 12.dp),
        ) {
            BasicTextField(
                value = triggerPhrase,
                onValueChange = { triggerPhrase = it },
                singleLine = true,
                textStyle = TextStyle(color = OryonColors.Primary, fontSize = 13.5.sp),
                cursorBrush = SolidColor(accentColor),
                modifier = Modifier.fillMaxWidth(),
            )
        }

        Spacer(modifier = Modifier.height(14.dp))
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(18.dp))
                .background(OryonColors.Card)
                .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(18.dp))
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(
                text = "COMPILED ACTION GRAPH",
                color = OryonColors.Secondary,
                fontSize = 9.5.sp,
                fontWeight = FontWeight.Medium,
                letterSpacing = 1.2.sp,
            )
            steps.forEachIndexed { idx, step ->
                val argText = step.args.entries.joinToString(", ") { "${it.key}=${it.value}" }
                Text(
                    text = "${idx + 1}. ${step.toolName}${if (argText.isNotEmpty()) " ($argText)" else ""}",
                    color = OryonColors.Primary,
                    fontSize = 12.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            if (hasExternalSteps) {
                Text(
                    text = "Includes external UI/app steps: always prompts ConfirmPhoneAction on run.",
                    color = Color(0xFFFFB74D),
                    fontSize = 11.sp,
                )
            }
        }

        Spacer(modifier = Modifier.height(16.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            OryonSecondaryPillButton(
                text = "Cancel",
                onClick = onDismiss,
                modifier = Modifier.weight(0.42f),
            )
            OryonPrimaryPillButton(
                text = "Save Macro",
                enabled = !collidesWithBuiltIn && steps.isNotEmpty(),
                onClick = {
                    onSave(normalizedPreview, macroTitle.trim(), triggerPhrase.trim())
                },
                modifier = Modifier.weight(0.58f),
            )
        }
        Spacer(modifier = Modifier.height(8.dp))
    }
}
