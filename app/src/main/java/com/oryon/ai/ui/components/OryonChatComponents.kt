package com.oryon.ai.ui.components

import androidx.compose.animation.AnimatedContent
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
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.oryon.ai.R
import com.oryon.ai.ui.theme.LocalOryonComfort
import com.oryon.ai.ui.theme.OryonColors
import com.oryon.ai.ui.theme.OryonMotionTokens
import com.oryon.ai.ui.theme.oryonGlassSurface

data class ChatMessage(
    val isUser: Boolean,
    val text: String,
    val stats: String? = null,
    val attachmentLabel: String? = null,
    val steps: List<RuntimeStep> = emptyList(),
)

data class RuntimeStep(
    val title: String,
    val detail: String,
    val status: StepStatus,
)

enum class StepStatus {
    COMPLETED,
    RUNNING,
    WAITING,
}

data class OryonAttachment(
    val fileName: String,
    val sizeLabel: String,
    val content: String,
)

data class PromptStarterItem(
    val title: String,
    val subtitle: String,
    val prompt: String,
)

val DefaultPromptStarters = listOf(
    PromptStarterItem(
        title = "Explain Hexagon NPU",
        subtitle = "How SM8750 runs locally",
        prompt = "Explain clearly in 3 concise bullet points how Qualcomm Hexagon V79 NPU accelerates on-device LLMs offline.",
    ),
    PromptStarterItem(
        title = "Morning plan",
        subtitle = "Build a crisp 3-step routine",
        prompt = "Create a calm, practical 3-step morning focus routine I can finish in 20 minutes.",
    ),
    PromptStarterItem(
        title = "Summarize context",
        subtitle = "Turn notes into action items",
        prompt = "List the best ways to structure technical notes so key decisions and action items stand out immediately.",
    ),
    PromptStarterItem(
        title = "Kotlin snippet",
        subtitle = "Clean offline code helper",
        prompt = "Write a concise Kotlin suspend retry helper with exponential backoff and cancellation safety.",
    ),
)

/**
 * Quiet entry screen matching Figma Screen 01 (`11:165`), keeping everything
 * responsive on any screen height or IME open state.
 */
@Composable
fun QuietEntryHero(
    modelReady: Boolean,
    isLoadingModel: Boolean,
    privacyLine: String,
    onSelectStarter: (PromptStarterItem) -> Unit,
    onOpenSiliconControls: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val comfort = LocalOryonComfort.current

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.SpaceBetween,
    ) {
        Spacer(modifier = Modifier.weight(1f, fill = true).heightIn(min = 24.dp))

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 24.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Text(
                text = "PRIVATE BY DESIGN",
                color = OryonColors.Secondary,
                fontSize = 10.sp,
                fontWeight = FontWeight.Medium,
                letterSpacing = 1.8.sp,
                textAlign = TextAlign.Center,
            )
            Spacer(modifier = Modifier.height(14.dp))
            Text(
                text = "A little less effort.\nA lot more possible.",
                color = OryonColors.Primary,
                fontSize = 32.sp,
                lineHeight = 40.sp,
                fontWeight = FontWeight.Medium,
                letterSpacing = (-1.1).sp,
                textAlign = TextAlign.Center,
            )
            Spacer(modifier = Modifier.height(16.dp))
            Text(
                text = "Your assistant. Your phone.\nEntirely on your device.",
                color = OryonColors.Secondary,
                fontSize = 14.sp,
                lineHeight = 21.5.sp,
                textAlign = TextAlign.Center,
            )
            Spacer(modifier = Modifier.height(34.dp))

            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(14.dp))
                    .clickable(onClick = onOpenSiliconControls)
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.Center,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_lock),
                    contentDescription = null,
                    modifier = Modifier.size(14.dp),
                )
                Spacer(modifier = Modifier.width(7.dp))
                Text(
                    text = when {
                        isLoadingModel -> "Warming local runtime..."
                        modelReady -> privacyLine
                        else -> "Select a local model to begin"
                    },
                    color = OryonColors.Secondary,
                    fontSize = 12.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }

        Spacer(modifier = Modifier.weight(0.55f, fill = true).heightIn(min = 20.dp))

        // Horizontal suggested actions strip with right-edge #05070B fade scrim (Figma 11:312 + 47:364)
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .padding(bottom = 14.dp),
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(start = 20.dp, end = 48.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                DefaultPromptStarters.forEach { starter ->
                    Box(
                        modifier = Modifier
                            .width(176.dp)
                            .oryonGlassSurface(
                                shape = RoundedCornerShape(20.dp),
                                reduceTransparency = comfort.reduceTransparency,
                                fillAlpha = 0.075f,
                                borderAlpha = 0.28f,
                            )
                            .clickable(enabled = modelReady && !isLoadingModel) {
                                onSelectStarter(starter)
                            }
                            .padding(horizontal = 14.dp, vertical = 12.dp),
                    ) {
                        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text(
                                text = starter.title,
                                color = OryonColors.Primary,
                                fontSize = 13.sp,
                                fontWeight = FontWeight.Medium,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            Text(
                                text = starter.subtitle,
                                color = OryonColors.Secondary,
                                fontSize = 11.5.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                }
            }

            if (!comfort.reduceTransparency) {
                Box(
                    modifier = Modifier
                        .align(Alignment.CenterEnd)
                        .width(48.dp)
                        .height(68.dp)
                        .background(
                            Brush.horizontalGradient(
                                0.0f to Color.Transparent,
                                0.85f to OryonColors.Background.copy(alpha = 0.94f),
                                1.0f to OryonColors.Background,
                            )
                        ),
                )
            }
        }
    }
}

/**
 * Scrollable message timeline implementing Screens 02, 13, 17, 20, 21.
 */
@Composable
fun ChatConversationStream(
    messages: List<ChatMessage>,
    listState: LazyListState,
    isGenerating: Boolean,
    accentColor: Color,
    onCopyResponse: (String) -> Unit,
    onInspectVerification: (ChatMessage) -> Unit,
    modifier: Modifier = Modifier,
) {
    val comfort = LocalOryonComfort.current

    val cursorAlpha = if (isGenerating && !comfort.reduceMotion) {
        val inf = rememberInfiniteTransition(label = "streamCursor")
        val a by inf.animateFloat(
            initialValue = 0.2f,
            targetValue = 1.0f,
            animationSpec = infiniteRepeatable(
                animation = tween(
                    durationMillis = OryonMotionTokens.CURSOR_BLINK_MS / 2,
                    easing = FastOutSlowInEasing,
                ),
                repeatMode = RepeatMode.Reverse,
            ),
            label = "cursorAlpha",
        )
        a
    } else {
        1f
    }

    LazyColumn(
        state = listState,
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp),
        contentPadding = PaddingValues(top = 8.dp, bottom = 16.dp),
        verticalArrangement = Arrangement.spacedBy(20.dp),
    ) {
        itemsIndexed(messages) { index, msg ->
            if (msg.isUser) {
                UserMessageBubble(
                    text = msg.text,
                    attachmentLabel = msg.attachmentLabel,
                )
            } else {
                val isLastStreaming = isGenerating && index == messages.lastIndex
                AssistantMessageTurn(
                    message = msg,
                    isStreamingNow = isLastStreaming,
                    cursorAlpha = cursorAlpha,
                    accentColor = accentColor,
                    onCopyResponse = onCopyResponse,
                    onInspectVerification = onInspectVerification,
                )
            }
        }
    }
}

@Composable
private fun UserMessageBubble(
    text: String,
    attachmentLabel: String?,
) {
    val bubbleShape = RoundedCornerShape(24.dp)
    val surfaceBrush = Brush.linearGradient(
        0.0f to Color.White.copy(alpha = 0.04f),
        0.45f to Color.Transparent,
        1.0f to Color.White.copy(alpha = 0.01f),
    )

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.End,
    ) {
        Column(
            modifier = Modifier
                .widthIn(max = 323.dp)
                .clip(bubbleShape)
                .background(OryonColors.UserBubble)
                .background(surfaceBrush)
                .border(BorderStroke(1.dp, OryonColors.BorderSubtle), bubbleShape)
                .padding(horizontal = 17.dp, vertical = 14.dp),
        ) {
            if (!attachmentLabel.isNullOrBlank()) {
                Row(
                    modifier = Modifier
                        .padding(bottom = 8.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(OryonColors.Card)
                        .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(10.dp))
                        .padding(horizontal = 10.dp, vertical = 5.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Image(
                        painter = painterResource(id = R.drawable.ic_oryon_folder),
                        contentDescription = null,
                        modifier = Modifier.size(14.dp),
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(
                        text = attachmentLabel,
                        color = OryonColors.Secondary,
                        fontSize = 11.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
            Text(
                text = text,
                color = OryonColors.Primary,
                fontSize = 15.sp,
                lineHeight = 23.sp,
            )
        }
    }
}

@Composable
private fun AssistantMessageTurn(
    message: ChatMessage,
    isStreamingNow: Boolean,
    cursorAlpha: Float,
    accentColor: Color,
    onCopyResponse: (String) -> Unit,
    onInspectVerification: (ChatMessage) -> Unit,
) {
    var stepsExpanded by remember { mutableStateOf(true) }

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Text(
            text = "ORYON",
            color = OryonColors.Secondary,
            fontSize = 10.sp,
            fontWeight = FontWeight.Medium,
            letterSpacing = 1.6.sp,
        )

        if (message.steps.isNotEmpty()) {
            RuntimeExecutionRail(
                steps = message.steps,
                expanded = stepsExpanded,
                accentColor = accentColor,
                onToggleExpanded = { stepsExpanded = !stepsExpanded },
            )
        }

        if (message.text.isNotEmpty() || isStreamingNow) {
            Row(
                verticalAlignment = Alignment.Bottom,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Box(modifier = Modifier.weight(1f, fill = false)) {
                    SelectionContainer {
                        Text(
                            text = if (message.text.isEmpty() && isStreamingNow) "Thinking..." else message.text,
                            color = if (message.text.isEmpty() && isStreamingNow) OryonColors.Secondary else OryonColors.Primary,
                            fontSize = 16.5.sp,
                            lineHeight = 25.5.sp,
                        )
                    }
                }
                if (isStreamingNow) {
                    Spacer(modifier = Modifier.width(4.dp))
                    Box(
                        modifier = Modifier
                            .padding(bottom = 3.dp)
                            .width(2.dp)
                            .height(18.dp)
                            .background(accentColor.copy(alpha = cursorAlpha)),
                    )
                }
            }
        }

        if (!message.stats.isNullOrBlank()) {
            Text(
                text = message.stats,
                color = OryonColors.Muted,
                fontSize = 11.sp,
                lineHeight = 15.sp,
                fontFamily = FontFamily.Monospace,
            )
        }

        if (!isStreamingNow && message.text.isNotEmpty()) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(4.dp),
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.offset(x = (-10).dp),
            ) {
                Box(
                    modifier = Modifier
                        .size(44.dp)
                        .clip(CircleShape)
                        .clickable { onCopyResponse(message.text) },
                    contentAlignment = Alignment.Center,
                ) {
                    Image(
                        painter = painterResource(id = R.drawable.ic_oryon_copy),
                        contentDescription = "Copy response",
                        modifier = Modifier.size(16.dp),
                    )
                }
                Box(
                    modifier = Modifier
                        .size(44.dp)
                        .clip(CircleShape)
                        .clickable { onInspectVerification(message) },
                    contentAlignment = Alignment.Center,
                ) {
                    Image(
                        painter = painterResource(id = R.drawable.ic_oryon_shield_check),
                        contentDescription = "Verify local execution",
                        modifier = Modifier.size(20.dp),
                    )
                }
            }
        }
    }
}

/**
 * Collapsible execution timeline card (`Agent execution` rail in Figma Screens 02 & 21)
 * with rotating amber spinner and vertical connector.
 */
@Composable
fun RuntimeExecutionRail(
    steps: List<RuntimeStep>,
    expanded: Boolean,
    accentColor: Color,
    onToggleExpanded: () -> Unit,
) {
    val comfort = LocalOryonComfort.current
    val hasRunning = steps.any { it.status == StepStatus.RUNNING }

    val spinnerAngle = if (hasRunning && !comfort.reduceMotion) {
        val inf = rememberInfiniteTransition(label = "stepSpinner")
        val deg by inf.animateFloat(
            initialValue = 0f,
            targetValue = 360f,
            animationSpec = infiniteRepeatable(
                animation = tween(durationMillis = OryonMotionTokens.SPINNER_REV_MS, easing = LinearEasing),
                repeatMode = RepeatMode.Restart,
            ),
            label = "stepSpinDeg",
        )
        deg
    } else {
        0f
    }

    val chevronRotation by animateFloatAsState(
        targetValue = if (expanded) 0f else -90f,
        animationSpec = tween(durationMillis = 200),
        label = "railChevron",
    )

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .oryonGlassSurface(
                shape = RoundedCornerShape(22.dp),
                reduceTransparency = comfort.reduceTransparency,
                fillAlpha = 0.075f,
                borderAlpha = 0.18f,
            )
            .padding(horizontal = 15.dp, vertical = 14.dp),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clickable(onClick = onToggleExpanded),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                text = "On-device execution",
                color = OryonColors.Primary,
                fontSize = 13.sp,
                fontWeight = FontWeight.Medium,
            )
            Image(
                painter = painterResource(id = R.drawable.ic_oryon_chevron_down),
                contentDescription = if (expanded) "Collapse" else "Expand",
                modifier = Modifier
                    .size(16.dp)
                    .rotate(chevronRotation),
            )
        }

        AnimatedVisibility(
            visible = expanded,
            enter = expandVertically() + fadeIn(),
            exit = shrinkVertically() + fadeOut(),
        ) {
            Column(
                modifier = Modifier.padding(top = 14.dp),
            ) {
                steps.forEachIndexed { idx, step ->
                    Row(
                        verticalAlignment = Alignment.Top,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(IntrinsicSize.Min),
                    ) {
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            modifier = Modifier.fillMaxHeight(),
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(18.dp)
                                    .clip(CircleShape)
                                    .background(OryonColors.RailBacking),
                                contentAlignment = Alignment.Center,
                            ) {
                                when (step.status) {
                                    StepStatus.COMPLETED -> {
                                        Image(
                                            painter = painterResource(id = R.drawable.ic_oryon_check),
                                            contentDescription = "Verified",
                                            modifier = Modifier.size(15.dp),
                                        )
                                    }
                                    StepStatus.RUNNING -> {
                                        Image(
                                            painter = painterResource(id = R.drawable.ic_oryon_loader_spin),
                                            contentDescription = "Running",
                                            colorFilter = ColorFilter.tint(accentColor),
                                            modifier = Modifier
                                                .size(15.dp)
                                                .rotate(spinnerAngle),
                                        )
                                    }
                                    StepStatus.WAITING -> {
                                        Image(
                                            painter = painterResource(id = R.drawable.ic_oryon_pause),
                                            contentDescription = "Waiting",
                                            colorFilter = ColorFilter.tint(accentColor),
                                            modifier = Modifier.size(14.dp),
                                        )
                                    }
                                }
                            }
                            if (idx < steps.lastIndex) {
                                Spacer(modifier = Modifier.height(3.dp))
                                Box(
                                    modifier = Modifier
                                        .width(1.dp)
                                        .weight(1f)
                                        .background(OryonColors.BorderSubtle),
                                )
                                Spacer(modifier = Modifier.height(3.dp))
                            }
                        }

                        Spacer(modifier = Modifier.width(12.dp))

                        Column(
                            modifier = Modifier
                                .weight(1f)
                                .padding(bottom = if (idx < steps.lastIndex) 14.dp else 0.dp),
                        ) {
                            Text(
                                text = step.title,
                                color = OryonColors.Primary,
                                fontSize = 11.sp,
                                lineHeight = 15.sp,
                                fontFamily = FontFamily.Monospace,
                                fontWeight = FontWeight.Medium,
                            )
                            Spacer(modifier = Modifier.height(2.dp))
                            Text(
                                text = step.detail,
                                color = if (step.status == StepStatus.RUNNING) accentColor else OryonColors.Muted,
                                fontSize = 11.sp,
                                lineHeight = 15.sp,
                                fontFamily = FontFamily.Monospace,
                            )
                        }
                    }
                }
            }
        }
    }
}

/**
 * Floating obsidian glass composer matching Figma Screens 01, 02, 13, 21.
 * Includes optional attached local document chip (`13`) and Send <-> Stop morph (`02`).
 */
@Composable
fun OryonGlassComposer(
    inputText: String,
    onInputChange: (String) -> Unit,
    attachment: OryonAttachment?,
    onRemoveAttachment: () -> Unit,
    onOpenAttachments: () -> Unit,
    onSend: () -> Unit,
    onStop: () -> Unit,
    isGenerating: Boolean,
    isLoadingModel: Boolean,
    modelReady: Boolean,
    accentColor: Color,
    modifier: Modifier = Modifier,
) {
    val comfort = LocalOryonComfort.current

    val ringRotation = if (isGenerating && !comfort.reduceMotion) {
        val inf = rememberInfiniteTransition(label = "composerRing")
        val deg by inf.animateFloat(
            initialValue = 0f,
            targetValue = 360f,
            animationSpec = infiniteRepeatable(
                animation = tween(durationMillis = OryonMotionTokens.SPINNER_REV_MS, easing = LinearEasing),
                repeatMode = RepeatMode.Restart,
            ),
            label = "ringDeg",
        )
        deg
    } else {
        0f
    }

    val stopCorner by animateDpAsState(
        targetValue = if (isGenerating) 2.dp else 6.dp,
        animationSpec = tween(durationMillis = 220),
        label = "stopRadius",
    )

    val stopScale by animateFloatAsState(
        targetValue = if (isGenerating) 1f else 0.55f,
        animationSpec = spring(dampingRatio = Spring.DampingRatioLowBouncy, stiffness = Spring.StiffnessMediumLow),
        label = "stopScale",
    )

    val cornerRadius = if (attachment != null || inputText.contains('\n') || inputText.length > 36) 28.dp else 34.dp
    val canSend = modelReady && !isLoadingModel && (inputText.isNotBlank() || attachment != null)

    Column(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp)
            .oryonGlassSurface(
                shape = RoundedCornerShape(cornerRadius),
                reduceTransparency = comfort.reduceTransparency,
                fillAlpha = 0.105f,
                borderAlpha = 0.30f,
            )
            .padding(horizontal = 6.dp, vertical = 9.dp),
    ) {
        if (attachment != null) {
            Row(
                modifier = Modifier
                    .padding(start = 8.dp, end = 8.dp, bottom = 10.dp)
                    .fillMaxWidth(0.86f)
                    .height(44.dp)
                    .clip(RoundedCornerShape(16.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(16.dp))
                    .padding(start = 12.dp, end = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_folder),
                    contentDescription = null,
                    modifier = Modifier.size(18.dp),
                )
                Spacer(modifier = Modifier.width(10.dp))
                Text(
                    text = "${attachment.fileName} · ${attachment.sizeLabel}",
                    color = OryonColors.Primary,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f),
                )
                Box(
                    modifier = Modifier
                        .size(38.dp)
                        .clip(CircleShape)
                        .clickable(enabled = !isGenerating) { onRemoveAttachment() },
                    contentAlignment = Alignment.Center,
                ) {
                    Image(
                        painter = painterResource(id = R.drawable.ic_oryon_remove_sm),
                        contentDescription = "Remove attachment",
                        modifier = Modifier.size(14.dp),
                    )
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.Bottom,
        ) {
            // + Add to chat button (dimmed cleanly when generating)
            Box(
                modifier = Modifier
                    .size(48.dp)
                    .alpha(if (isGenerating || isLoadingModel) 0.35f else 1f)
                    .oryonGlassSurface(
                        shape = CircleShape,
                        reduceTransparency = comfort.reduceTransparency,
                        fillAlpha = 0.075f,
                        borderAlpha = 0.28f,
                    )
                    .clickable(enabled = !isGenerating && !isLoadingModel, onClick = onOpenAttachments),
                contentAlignment = Alignment.Center,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_plus),
                    contentDescription = "Add attachment or load model",
                    modifier = Modifier.size(20.dp),
                )
            }

            Box(
                modifier = Modifier
                    .weight(1f)
                    .heightIn(min = 48.dp, max = 128.dp)
                    .padding(horizontal = 12.dp, vertical = 12.dp),
                contentAlignment = Alignment.CenterStart,
            ) {
                if (inputText.isEmpty()) {
                    Text(
                        text = when {
                            isLoadingModel -> "Warming local runtime..."
                            isGenerating -> "Generating locally..."
                            !modelReady -> "Load a model in Silicon & model..."
                            else -> "Ask or automate offline..."
                        },
                        color = OryonColors.Secondary,
                        fontSize = 13.5.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                BasicTextField(
                    value = inputText,
                    onValueChange = onInputChange,
                    enabled = !isLoadingModel,
                    textStyle = TextStyle(
                        color = OryonColors.Primary,
                        fontSize = 15.sp,
                        lineHeight = 22.sp,
                    ),
                    cursorBrush = SolidColor(accentColor),
                    maxLines = 5,
                    modifier = Modifier.fillMaxWidth(),
                )
            }

            // Animated Send / Stop Action Button
            AnimatedContent(
                targetState = isGenerating,
                transitionSpec = {
                    (fadeIn(tween(180)) + scaleIn(initialScale = 0.85f)) togetherWith
                        (fadeOut(tween(150)) + scaleOut(targetScale = 0.85f))
                },
                label = "sendStopMorph",
            ) { generating ->
                if (generating) {
                    Box(
                        modifier = Modifier
                            .size(48.dp)
                            .oryonGlassSurface(
                                shape = CircleShape,
                                reduceTransparency = comfort.reduceTransparency,
                                fillAlpha = 0.08f,
                                borderAlpha = 0.25f,
                            )
                            .clickable(onClick = onStop),
                        contentAlignment = Alignment.Center,
                    ) {
                        Image(
                            painter = painterResource(id = R.drawable.ic_oryon_progress_ring),
                            contentDescription = null,
                            colorFilter = ColorFilter.tint(accentColor),
                            modifier = Modifier
                                .size(44.dp)
                                .rotate(ringRotation),
                        )
                        Box(
                            modifier = Modifier
                                .size(12.dp)
                                .scale(stopScale)
                                .clip(RoundedCornerShape(stopCorner))
                                .background(OryonColors.Primary),
                        )
                    }
                } else {
                    val sendFill = Brush.horizontalGradient(
                        0.0f to OryonColors.Primary,
                        1.0f to Color(0xFFD5DCE6),
                    )
                    Box(
                        modifier = Modifier
                            .size(48.dp)
                            .alpha(if (canSend) 1f else 0.38f)
                            .clip(CircleShape)
                            .background(sendFill)
                            .border(BorderStroke(1.dp, OryonColors.Primary), CircleShape)
                            .clickable(enabled = canSend, onClick = onSend),
                        contentAlignment = Alignment.Center,
                    ) {
                        Image(
                            painter = painterResource(id = R.drawable.ic_oryon_send),
                            contentDescription = "Send prompt",
                            modifier = Modifier.size(20.dp),
                        )
                    }
                }
            }
        }
    }
}
