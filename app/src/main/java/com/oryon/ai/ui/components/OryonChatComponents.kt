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
import com.oryon.ai.agent.CompiledWorkflow
import com.oryon.ai.agent.ToolDispatchSpec
import com.oryon.ai.agent.UndoableChangeKind
import com.oryon.ai.agent.VerifiedChangeRecord
import com.oryon.ai.agent.undoActionLabel
import com.oryon.ai.runtime.SiliconThermalTier
import com.oryon.ai.runtime.TriSiliconSnapshot
import java.util.Locale
import com.oryon.ai.ui.theme.LocalOryonComfort
import com.oryon.ai.ui.theme.OryonColors
import com.oryon.ai.ui.theme.OryonMotionTokens
import com.oryon.ai.ui.theme.oryonGlassSurface

enum class AttachmentKind {
    DOCUMENT,
    IMAGE,
    AUDIO,
}

data class TurnBenchmarkMetrics(
    val decodeTokPerSec: Double = 0.0,
    val prefillTokPerSec: Double = 0.0,
    val ttftMs: Int = 0,
    val prefillTokens: Int = 0,
    val decodeTokens: Int = 0,
    val initTimeSec: Double = 0.0,
)

data class ChatMessage(
    val isUser: Boolean,
    val text: String,
    val thoughtText: String? = null,
    val stats: String? = null,
    val benchmark: TurnBenchmarkMetrics? = null,
    val modelName: String? = null,
    val acceleratorName: String? = null,
    val attachmentLabel: String? = null,
    val attachmentKind: AttachmentKind? = null,
    val wasCancelled: Boolean = false,
    val steps: List<RuntimeStep> = emptyList(),
    val verifiedChanges: List<VerifiedChangeRecord> = emptyList(),
    val traceGoalPrompt: String? = null,
    val compiledTraceSteps: List<ToolDispatchSpec> = emptyList(),
    val failedWorkflow: CompiledWorkflow? = null,
)

enum class SessionStatus {
    COMPLETED,
    PAUSED,
    ERROR,
}

data class ChatSession(
    val id: String,
    val title: String,
    val updatedAtMs: Long,
    val modelName: String,
    val acceleratorName: String,
    val messages: List<ChatMessage>,
    val status: SessionStatus,
    val rollingSummary: String = "",
    val summarizedMessageCount: Int = 0,
)

data class RuntimeStep(
    val id: String = "",
    val title: String,
    val detail: String,
    val status: StepStatus,
    val isAgentStep: Boolean = false,
)

enum class StepStatus {
    COMPLETED,
    RUNNING,
    WAITING,
}

data class OryonAttachment(
    val kind: AttachmentKind = AttachmentKind.DOCUMENT,
    val fileName: String,
    val sizeLabel: String,
    val content: String = "",
    val localFilePath: String? = null,
)

enum class OryonMode {
    CHAT,
    AGENT,
}

data class PromptStarterItem(
    val title: String,
    val subtitle: String,
    val prompt: String,
)

val ChatPromptStarters = listOf(
    PromptStarterItem(
        title = "Explain quantum computing",
        subtitle = "Core concepts in plain words",
        prompt = "Explain quantum computing clearly in concise, intuitive terms using everyday analogies.",
    ),
    PromptStarterItem(
        title = "Write a Python script",
        subtitle = "Clean offline file organizer",
        prompt = "Write a clean, well-commented Python script to organize files in a folder by file extension.",
    ),
    PromptStarterItem(
        title = "Summarize a local PDF",
        subtitle = "Key takeaways & action items",
        prompt = "Give me a clear summary template with key takeaways and action items I can use right after attaching a local PDF or text file.",
    ),
)

val AgentPromptStarters = listOf(
    PromptStarterItem(
        title = "Turn on flashlight",
        subtitle = "Toggle torch with Undo",
        prompt = "Turn on my flashlight.",
    ),
    PromptStarterItem(
        title = "Set 6:30 AM alarm & DND",
        subtitle = "Wake alarm + Priority silence",
        prompt = "Set a 6:30 AM alarm and enable Do Not Disturb.",
    ),
    PromptStarterItem(
        title = "Read my active screen",
        subtitle = "Inspect local UI elements",
        prompt = "Read my active screen and tell me what is visible right now.",
    ),
)

/**
 * 2-segment obsidian mode toggle (`Chat` | `Agent`):
 * `#0D1119` card fill, subtle hairline border, crisp off-white active highlight for `Chat`,
 * and warm amber `#F5A524` indicator dot + border glow for `Agent`.
 */
@Composable
fun OryonModeSwitcherPill(
    mode: OryonMode,
    enabled: Boolean,
    onSelectMode: (OryonMode) -> Unit,
    compact: Boolean = false,
    modifier: Modifier = Modifier,
) {
    val pillShape = RoundedCornerShape(22.dp)
    val segShape = RoundedCornerShape(18.dp)

    Row(
        modifier = modifier
            .alpha(if (enabled) 1f else 0.55f)
            .clip(pillShape)
            .background(OryonColors.Card)
            .border(BorderStroke(1.dp, OryonColors.BorderSubtle), pillShape)
            .padding(3.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        val chatSelected = mode == OryonMode.CHAT
        Row(
            modifier = Modifier
                .clip(segShape)
                .background(if (chatSelected) OryonColors.Primary.copy(alpha = 0.14f) else Color.Transparent)
                .then(
                    if (chatSelected) {
                        Modifier.border(
                            BorderStroke(1.dp, OryonColors.Primary.copy(alpha = 0.34f)),
                            segShape,
                        )
                    } else {
                        Modifier
                    }
                )
                .clickable(enabled = enabled) { onSelectMode(OryonMode.CHAT) }
                .padding(
                    horizontal = if (compact) 12.dp else 16.dp,
                    vertical = if (compact) 6.dp else 8.dp,
                ),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(6.dp)
                    .clip(CircleShape)
                    .background(if (chatSelected) OryonColors.Primary else OryonColors.Muted.copy(alpha = 0.55f)),
            )
            Text(
                text = "Chat",
                color = if (chatSelected) OryonColors.Primary else OryonColors.Secondary,
                fontSize = if (compact) 12.sp else 13.sp,
                fontWeight = if (chatSelected) FontWeight.SemiBold else FontWeight.Medium,
            )
        }

        val agentSelected = mode == OryonMode.AGENT
        Row(
            modifier = Modifier
                .clip(segShape)
                .background(if (agentSelected) OryonColors.AccentAmber.copy(alpha = 0.15f) else Color.Transparent)
                .then(
                    if (agentSelected) {
                        Modifier.border(
                            BorderStroke(1.dp, OryonColors.AccentAmber.copy(alpha = 0.62f)),
                            segShape,
                        )
                    } else {
                        Modifier
                    }
                )
                .clickable(enabled = enabled) { onSelectMode(OryonMode.AGENT) }
                .padding(
                    horizontal = if (compact) 12.dp else 16.dp,
                    vertical = if (compact) 6.dp else 8.dp,
                ),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(6.dp)
                    .clip(CircleShape)
                    .background(if (agentSelected) OryonColors.AccentAmber else OryonColors.Muted.copy(alpha = 0.55f)),
            )
            Text(
                text = "Agent",
                color = if (agentSelected) OryonColors.Primary else OryonColors.Secondary,
                fontSize = if (compact) 12.sp else 13.sp,
                fontWeight = if (agentSelected) FontWeight.SemiBold else FontWeight.Medium,
            )
        }
    }
}

@Composable
fun EnableAccessibilityChip(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val chipShape = RoundedCornerShape(18.dp)
    Row(
        modifier = modifier
            .clip(chipShape)
            .background(OryonColors.Card)
            .border(BorderStroke(1.dp, OryonColors.AccentAmber.copy(alpha = 0.45f)), chipShape)
            .clickable(onClick = onClick)
            .padding(horizontal = 11.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Image(
            painter = painterResource(id = R.drawable.ic_oryon_screen),
            contentDescription = null,
            colorFilter = ColorFilter.tint(OryonColors.AccentAmber),
            modifier = Modifier.size(13.dp),
        )
        Text(
            text = "Enable Accessibility",
            color = OryonColors.Primary,
            fontSize = 11.5.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
        )
    }
}

/**
 * Quiet entry screen matching Figma Screen 01 (`11:165`), keeping everything
 * responsive on any screen height or IME open state.
 */
@Composable
fun QuietEntryHero(
    oryonMode: OryonMode,
    modeSwitchEnabled: Boolean,
    accessibilityEnabled: Boolean,
    modelReady: Boolean,
    isLoadingModel: Boolean,
    privacyLine: String,
    reloadPromptLabel: String? = null,
    onSelectMode: (OryonMode) -> Unit,
    onOpenAccessibilityOnboarding: () -> Unit,
    onReloadModel: (() -> Unit)? = null,
    onSelectStarter: (PromptStarterItem) -> Unit,
    onOpenSiliconControls: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val comfort = LocalOryonComfort.current
    val starters = if (oryonMode == OryonMode.AGENT) AgentPromptStarters else ChatPromptStarters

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
            Spacer(modifier = Modifier.height(28.dp))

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

            if (!modelReady && !isLoadingModel && reloadPromptLabel != null && onReloadModel != null) {
                Spacer(modifier = Modifier.height(10.dp))
                Box(
                    modifier = Modifier
                        .oryonGlassSurface(
                            shape = RoundedCornerShape(18.dp),
                            reduceTransparency = comfort.reduceTransparency,
                            fillAlpha = 0.085f,
                            borderAlpha = 0.28f,
                        )
                        .clickable(onClick = onReloadModel)
                        .padding(horizontal = 14.dp, vertical = 8.dp),
                ) {
                    Text(
                        text = reloadPromptLabel,
                        color = OryonColors.Primary,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }
        }

        Spacer(modifier = Modifier.weight(0.55f, fill = true).heightIn(min = 18.dp))

        // Centered 2-segment Chat | Agent mode switcher directly above prompt starter cards
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 20.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            OryonModeSwitcherPill(
                mode = oryonMode,
                enabled = modeSwitchEnabled,
                onSelectMode = onSelectMode,
                compact = false,
            )
            if (oryonMode == OryonMode.AGENT && !accessibilityEnabled) {
                EnableAccessibilityChip(onClick = onOpenAccessibilityOnboarding)
            }
        }

        Spacer(modifier = Modifier.height(12.dp))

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
                starters.forEach { starter ->
                    val cardBorder = if (oryonMode == OryonMode.AGENT) {
                        OryonColors.AccentAmber.copy(alpha = 0.34f)
                    } else {
                        OryonColors.BorderSubtle
                    }
                    Box(
                        modifier = Modifier
                            .width(184.dp)
                            .clip(RoundedCornerShape(20.dp))
                            .background(OryonColors.Card)
                            .border(BorderStroke(1.dp, cardBorder), RoundedCornerShape(20.dp))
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
    streamingMessageIndex: Int?,
    canContinue: Boolean,
    accentColor: Color,
    onCopyResponse: (String) -> Unit,
    onInspectVerification: (ChatMessage) -> Unit,
    onContinuePaused: (Int) -> Unit,
    onUndoVerifiedChange: (Int, VerifiedChangeRecord) -> Unit,
    onSaveAsMacro: ((ChatMessage) -> Unit)? = null,
    onSelfHealWorkflow: ((CompiledWorkflow) -> Unit)? = null,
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
                    attachmentKind = msg.attachmentKind ?: AttachmentKind.DOCUMENT,
                )
            } else {
                val isLastStreaming = isGenerating && (
                    streamingMessageIndex == index ||
                        (streamingMessageIndex == null && index == messages.lastIndex)
                )
                AssistantMessageTurn(
                    message = msg,
                    isStreamingNow = isLastStreaming,
                    canContinue = canContinue,
                    cursorAlpha = cursorAlpha,
                    accentColor = accentColor,
                    onCopyResponse = onCopyResponse,
                    onInspectVerification = onInspectVerification,
                    onContinuePaused = { onContinuePaused(index) },
                    onUndoChange = { change -> onUndoVerifiedChange(index, change) },
                    onSaveAsMacro = onSaveAsMacro,
                    onSelfHealWorkflow = onSelfHealWorkflow,
                )
            }
        }
    }
}

private fun attachmentIconRes(kind: AttachmentKind): Int = when (kind) {
    AttachmentKind.DOCUMENT -> R.drawable.ic_oryon_folder
    AttachmentKind.IMAGE -> R.drawable.ic_oryon_image
    AttachmentKind.AUDIO -> R.drawable.ic_oryon_mic
}

@Composable
private fun UserMessageBubble(
    text: String,
    attachmentLabel: String?,
    attachmentKind: AttachmentKind,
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
                        painter = painterResource(id = attachmentIconRes(attachmentKind)),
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
    canContinue: Boolean,
    cursorAlpha: Float,
    accentColor: Color,
    onCopyResponse: (String) -> Unit,
    onInspectVerification: (ChatMessage) -> Unit,
    onContinuePaused: () -> Unit,
    onUndoChange: (VerifiedChangeRecord) -> Unit,
    onSaveAsMacro: ((ChatMessage) -> Unit)? = null,
    onSelfHealWorkflow: ((CompiledWorkflow) -> Unit)? = null,
) {
    var stepsExpanded by remember { mutableStateOf(true) }
    var thoughtExpanded by remember { mutableStateOf(false) }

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

        if (!message.thoughtText.isNullOrBlank()) {
            val comfort = LocalOryonComfort.current
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .oryonGlassSurface(
                        shape = RoundedCornerShape(16.dp),
                        reduceTransparency = comfort.reduceTransparency,
                        fillAlpha = 0.05f,
                        borderAlpha = 0.14f,
                    )
                    .clickable { thoughtExpanded = !thoughtExpanded }
                    .padding(horizontal = 13.dp, vertical = 10.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = if (isStreamingNow && message.text.isEmpty()) "Reasoning locally..." else "Reasoning trace",
                        color = OryonColors.Secondary,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Medium,
                    )
                    Image(
                        painter = painterResource(id = R.drawable.ic_oryon_chevron_down),
                        contentDescription = if (thoughtExpanded) "Collapse reasoning" else "Expand reasoning",
                        modifier = Modifier
                            .size(14.dp)
                            .rotate(if (thoughtExpanded) 0f else -90f),
                    )
                }
                AnimatedVisibility(visible = thoughtExpanded || (isStreamingNow && message.text.isEmpty())) {
                    Text(
                        text = message.thoughtText,
                        color = OryonColors.Muted,
                        fontSize = 11.5.sp,
                        lineHeight = 16.sp,
                        fontFamily = FontFamily.Monospace,
                        modifier = Modifier.padding(top = 8.dp),
                    )
                }
            }
        }

        if (message.text.isEmpty() && isStreamingNow) {
            Row(
                verticalAlignment = Alignment.Bottom,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text(
                    text = "Thinking...",
                    color = OryonColors.Secondary,
                    fontSize = 16.5.sp,
                    lineHeight = 25.5.sp,
                )
                Spacer(modifier = Modifier.width(6.dp))
                Box(
                    modifier = Modifier
                        .padding(bottom = 3.dp)
                        .width(2.dp)
                        .height(18.dp)
                        .background(accentColor.copy(alpha = cursorAlpha)),
                )
            }
        } else if (message.text.isNotEmpty()) {
            Column(
                modifier = Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                OryonMarkdownContent(
                    markdown = message.text,
                    accentColor = accentColor,
                    onCopyCode = onCopyResponse,
                )
                if (isStreamingNow) {
                    Box(
                        modifier = Modifier
                            .width(8.dp)
                            .height(2.5.dp)
                            .clip(RoundedCornerShape(1.5.dp))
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

        if (!isStreamingNow && message.wasCancelled) {
            Row(
                modifier = Modifier
                    .padding(top = 2.dp)
                    .alpha(if (canContinue) 1f else 0.45f)
                    .clip(RoundedCornerShape(18.dp))
                    .background(OryonColors.Card)
                    .border(
                        BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)),
                        RoundedCornerShape(18.dp),
                    )
                    .clickable(enabled = canContinue, onClick = onContinuePaused)
                    .padding(horizontal = 13.dp, vertical = 7.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "Continue",
                    color = OryonColors.Primary,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                )
                Spacer(modifier = Modifier.width(5.dp))
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_chevron_right),
                    contentDescription = "Continue generation",
                    colorFilter = ColorFilter.tint(accentColor),
                    modifier = Modifier.size(13.dp),
                )
            }
        }

        if (message.verifiedChanges.isNotEmpty()) {
            VerifiedChangesCard(
                changes = message.verifiedChanges,
                accentColor = accentColor,
                onUndoChange = onUndoChange,
            )
        }

        val failedWorkflow = message.failedWorkflow
        if (!isStreamingNow && failedWorkflow != null && onSelfHealWorkflow != null) {
            val comfort = LocalOryonComfort.current
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .oryonGlassSurface(
                        shape = RoundedCornerShape(18.dp),
                        reduceTransparency = comfort.reduceTransparency,
                        fillAlpha = 0.08f,
                        borderAlpha = 0.35f,
                    )
                    .border(
                        BorderStroke(1.dp, OryonColors.ErrorRed.copy(alpha = 0.45f)),
                        RoundedCornerShape(18.dp),
                    )
                    .padding(horizontal = 14.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    text = "Workflow interrupted (${failedWorkflow.slashCommand})",
                    color = OryonColors.ErrorRed,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                )
                if (failedWorkflow.originalGoalPrompt.isNotBlank()) {
                    Row(
                        modifier = Modifier
                            .clip(RoundedCornerShape(18.dp))
                            .background(OryonColors.Card)
                            .border(
                                BorderStroke(1.dp, accentColor.copy(alpha = 0.50f)),
                                RoundedCornerShape(18.dp),
                            )
                            .clickable(enabled = canContinue) { onSelfHealWorkflow(failedWorkflow) }
                            .padding(horizontal = 13.dp, vertical = 7.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Image(
                            painter = painterResource(id = R.drawable.ic_oryon_fallback_arrows),
                            contentDescription = "Self-Heal with NPU",
                            colorFilter = ColorFilter.tint(accentColor),
                            modifier = Modifier.size(13.dp),
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = "Self-Heal with NPU",
                            color = OryonColors.Primary,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Medium,
                        )
                    }
                }
            }
        }

        if (!isStreamingNow && message.compiledTraceSteps.size >= 2 && onSaveAsMacro != null) {
            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(18.dp))
                    .background(OryonColors.Card)
                    .border(
                        BorderStroke(1.dp, accentColor.copy(alpha = 0.42f)),
                        RoundedCornerShape(18.dp),
                    )
                    .clickable { onSaveAsMacro(message) }
                    .padding(horizontal = 13.dp, vertical = 7.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_shield_check),
                    contentDescription = "Save as Instant Macro",
                    colorFilter = ColorFilter.tint(accentColor),
                    modifier = Modifier.size(13.dp),
                )
                Spacer(modifier = Modifier.width(6.dp))
                Text(
                    text = "Save as Instant Macro · ${message.compiledTraceSteps.size} steps",
                    color = OryonColors.Primary,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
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
    val hasAgentSteps = steps.any { it.isAgentStep }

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
                text = if (hasAgentSteps) "Agent execution" else "On-device execution",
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
    oryonMode: OryonMode,
    modeSwitchEnabled: Boolean,
    showCompactModeBar: Boolean,
    accessibilityEnabled: Boolean,
    onSelectMode: (OryonMode) -> Unit,
    onOpenAccessibilityOnboarding: () -> Unit,
    attachment: OryonAttachment?,
    onRemoveAttachment: () -> Unit,
    onSaveImageToSecondBrain: (() -> Unit)? = null,
    onOpenAttachments: () -> Unit,
    onToggleVoiceRecording: () -> Unit,
    isRecordingVoice: Boolean,
    voiceElapsedMs: Long,
    voiceSupported: Boolean,
    onSend: () -> Unit,
    onStop: () -> Unit,
    isGenerating: Boolean,
    isLoadingModel: Boolean,
    modelReady: Boolean,
    thermalThrottled: Boolean,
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
    val isSlashDraft = inputText.trimStart().startsWith("/") && attachment == null
    val canSend = ((modelReady && !thermalThrottled) || isSlashDraft) &&
        !isLoadingModel &&
        !isRecordingVoice &&
        (inputText.isNotBlank() || attachment != null)
    val agentHighlight = oryonMode == OryonMode.AGENT

    Column(modifier = modifier.fillMaxWidth()) {
        if (showCompactModeBar) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 20.dp)
                    .padding(bottom = 8.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OryonModeSwitcherPill(
                    mode = oryonMode,
                    enabled = modeSwitchEnabled,
                    onSelectMode = onSelectMode,
                    compact = true,
                )
                if (agentHighlight && !accessibilityEnabled) {
                    EnableAccessibilityChip(onClick = onOpenAccessibilityOnboarding)
                }
            }
        }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 20.dp)
                .oryonGlassSurface(
                    shape = RoundedCornerShape(cornerRadius),
                    reduceTransparency = comfort.reduceTransparency,
                    fillAlpha = 0.105f,
                    borderAlpha = 0.30f,
                )
                .then(
                    if (agentHighlight) {
                        Modifier.border(
                            BorderStroke(1.dp, OryonColors.AccentAmber.copy(alpha = 0.42f)),
                            RoundedCornerShape(cornerRadius),
                        )
                    } else {
                        Modifier
                    }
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
                        painter = painterResource(id = attachmentIconRes(attachment.kind)),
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
                    if (attachment.kind == AttachmentKind.IMAGE && onSaveImageToSecondBrain != null) {
                        Box(
                            modifier = Modifier
                                .padding(end = 4.dp)
                                .clip(RoundedCornerShape(10.dp))
                                .background(OryonColors.GlassInset)
                                .border(
                                    BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)),
                                    RoundedCornerShape(10.dp),
                                )
                                .clickable(enabled = !isGenerating) { onSaveImageToSecondBrain() }
                                .padding(horizontal = 8.dp, vertical = 5.dp),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                text = "Save to Second Brain",
                                color = accentColor,
                                fontSize = 10.5.sp,
                                fontWeight = FontWeight.Medium,
                                maxLines = 1,
                            )
                        }
                    }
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
                // + Add to chat button (dimmed cleanly when generating or recording)
                Box(
                    modifier = Modifier
                        .size(48.dp)
                        .alpha(if (isGenerating || isLoadingModel || isRecordingVoice) 0.35f else 1f)
                        .oryonGlassSurface(
                            shape = CircleShape,
                            reduceTransparency = comfort.reduceTransparency,
                            fillAlpha = 0.075f,
                            borderAlpha = 0.28f,
                        )
                        .clickable(
                            enabled = !isGenerating && !isLoadingModel && !isRecordingVoice,
                            onClick = onOpenAttachments,
                        ),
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
                    if (isRecordingVoice) {
                        val secs = (voiceElapsedMs / 1000L).coerceAtLeast(0L)
                        Text(
                            text = "Recording voice %d:%02d · Tap mic to stop".format(secs / 60L, secs % 60L),
                            color = OryonColors.AccentAmber,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Medium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    } else {
                        if (inputText.isEmpty()) {
                            Text(
                                text = when {
                                    thermalThrottled -> "Thermal limit active — cooling..."
                                    isLoadingModel -> "Warming local runtime..."
                                    isGenerating -> "Generating locally..."
                                    !modelReady -> "Load a model in Silicon & model..."
                                    oryonMode == OryonMode.AGENT -> "Automate your phone offline..."
                                    else -> "Ask anything offline..."
                                },
                                color = if (thermalThrottled) OryonColors.ErrorRed else OryonColors.Secondary,
                                fontSize = 13.5.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    BasicTextField(
                        value = inputText,
                        onValueChange = onInputChange,
                        enabled = !isLoadingModel && !isRecordingVoice,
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
            }

            // Local Voice Recorder button using ic_oryon_mic.xml
            if (!isGenerating) {
                Box(
                    modifier = Modifier
                        .padding(end = 6.dp)
                        .size(44.dp)
                        .alpha(if (isLoadingModel || (!voiceSupported && !isRecordingVoice)) 0.35f else 1f)
                        .oryonGlassSurface(
                            shape = CircleShape,
                            reduceTransparency = comfort.reduceTransparency,
                            fillAlpha = if (isRecordingVoice) 0.18f else 0.065f,
                            borderAlpha = if (isRecordingVoice) 0.55f else 0.22f,
                        )
                        .clickable(enabled = !isLoadingModel, onClick = onToggleVoiceRecording),
                    contentAlignment = Alignment.Center,
                ) {
                    Image(
                        painter = painterResource(id = R.drawable.ic_oryon_mic),
                        contentDescription = if (isRecordingVoice) "Stop voice recording" else "Record voice clip",
                        colorFilter = ColorFilter.tint(
                            when {
                                isRecordingVoice -> OryonColors.ErrorRed
                                voiceSupported -> accentColor
                                else -> OryonColors.Secondary
                            }
                        ),
                        modifier = Modifier.size(18.dp),
                    )
                }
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
}

/**
 * Collapsible / inline Verified changes card displayed below assistant replies
 * after local phone-agent mutations (Alarm, DND, SMS handoff) with working Undo pills.
 */
@Composable
fun VerifiedChangesCard(
    changes: List<VerifiedChangeRecord>,
    accentColor: Color,
    onUndoChange: (VerifiedChangeRecord) -> Unit,
    modifier: Modifier = Modifier,
) {
    val comfort = LocalOryonComfort.current

    Column(
        modifier = modifier
            .fillMaxWidth()
            .oryonGlassSurface(
                shape = RoundedCornerShape(22.dp),
                reduceTransparency = comfort.reduceTransparency,
                fillAlpha = 0.065f,
                borderAlpha = 0.18f,
            )
            .padding(horizontal = 15.dp, vertical = 13.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_shield_check),
                    contentDescription = null,
                    colorFilter = ColorFilter.tint(accentColor),
                    modifier = Modifier.size(16.dp),
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = "Verified changes",
                    color = OryonColors.Primary,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
            Text(
                text = if (changes.size == 1) "1 receipt" else "${changes.size} receipts",
                color = OryonColors.Secondary,
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
            )
        }

        changes.forEachIndexed { idx, change ->
            if (idx > 0) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(1.dp)
                        .background(OryonColors.BorderSubtle),
                )
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                val itemIconRes = when {
                    change.statusNote.contains("Paused", ignoreCase = true) -> R.drawable.ic_oryon_pause
                    change.undone -> R.drawable.ic_oryon_fallback_arrows
                    change.kind == UndoableChangeKind.SMS_DRAFT -> R.drawable.ic_oryon_check
                    else -> R.drawable.ic_oryon_check
                }
                Image(
                    painter = painterResource(id = itemIconRes),
                    contentDescription = null,
                    colorFilter = if (change.undone) {
                        ColorFilter.tint(OryonColors.Muted)
                    } else if (change.statusNote.contains("Paused", ignoreCase = true)) {
                        ColorFilter.tint(accentColor)
                    } else {
                        null
                    },
                    modifier = Modifier.size(15.dp),
                )

                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(2.dp),
                ) {
                    Text(
                        text = change.title,
                        color = OryonColors.Primary,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    if (change.detail.isNotBlank()) {
                        Text(
                            text = change.detail,
                            color = OryonColors.Secondary,
                            fontSize = 11.5.sp,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    Text(
                        text = change.statusNote,
                        color = when {
                            change.undone -> OryonColors.Muted
                            change.statusNote.contains("Paused", ignoreCase = true) -> accentColor
                            else -> OryonColors.Secondary
                        },
                        fontSize = 10.5.sp,
                        fontFamily = FontFamily.Monospace,
                    )
                }

                when {
                    change.canUndo && !change.undone -> {
                        Row(
                            modifier = Modifier
                                .clip(RoundedCornerShape(16.dp))
                                .background(OryonColors.Card)
                                .border(
                                    BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)),
                                    RoundedCornerShape(16.dp),
                                )
                                .clickable { onUndoChange(change) }
                                .padding(horizontal = 11.dp, vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Image(
                                painter = painterResource(id = R.drawable.ic_oryon_fallback_arrows),
                                contentDescription = "Undo change",
                                colorFilter = ColorFilter.tint(accentColor),
                                modifier = Modifier.size(12.dp),
                            )
                            Spacer(modifier = Modifier.width(5.dp))
                            Text(
                                text = change.undoActionLabel(),
                                color = OryonColors.Primary,
                                fontSize = 11.5.sp,
                                fontWeight = FontWeight.Medium,
                            )
                        }
                    }

                    change.undone -> {
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(14.dp))
                                .background(OryonColors.Card)
                                .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(14.dp))
                                .padding(horizontal = 9.dp, vertical = 4.dp),
                        ) {
                            Text(
                                text = "Undone",
                                color = OryonColors.Muted,
                                fontSize = 11.sp,
                            )
                        }
                    }
                }
            }
        }
    }
}

/**
 * Quick action strip displayed above the composer when launched from Android's
 * system-wide Highlight-to-Oryon (`ACTION_PROCESS_TEXT`) menu.
 */
@Composable
fun ProcessTextQuickStrip(
    accentColor: Color,
    enabled: Boolean,
    onSummarize: () -> Unit,
    onExplain: () -> Unit,
    onDraftReply: () -> Unit,
    onDismissStrip: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp)
            .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = "HIGHLIGHTED",
            color = accentColor,
            fontSize = 10.sp,
            fontWeight = FontWeight.Medium,
            letterSpacing = 1.1.sp,
        )
        ProcessQuickChip("Summarize", enabled = enabled, accentColor = accentColor, onClick = onSummarize)
        ProcessQuickChip("Explain", enabled = enabled, accentColor = accentColor, onClick = onExplain)
        ProcessQuickChip("Draft reply", enabled = enabled, accentColor = accentColor, onClick = onDraftReply)
        Box(
            modifier = Modifier
                .size(28.dp)
                .clip(CircleShape)
                .background(OryonColors.Card)
                .border(BorderStroke(1.dp, OryonColors.BorderSubtle), CircleShape)
                .clickable(onClick = onDismissStrip),
            contentAlignment = Alignment.Center,
        ) {
            Image(
                painter = painterResource(id = R.drawable.ic_oryon_close),
                contentDescription = "Dismiss quick actions",
                modifier = Modifier.size(12.dp),
            )
        }
    }
}

@Composable
private fun ProcessQuickChip(
    label: String,
    enabled: Boolean,
    accentColor: Color,
    onClick: () -> Unit,
) {
    Box(
        modifier = Modifier
            .alpha(if (enabled) 1f else 0.45f)
            .clip(RoundedCornerShape(16.dp))
            .background(OryonColors.Card)
            .border(BorderStroke(1.dp, accentColor.copy(alpha = 0.35f)), RoundedCornerShape(16.dp))
            .clickable(enabled = enabled, onClick = onClick)
            .padding(horizontal = 12.dp, vertical = 6.dp),
    ) {
        Text(
            text = label,
            color = OryonColors.Primary,
            fontSize = 11.5.sp,
            fontWeight = FontWeight.Medium,
        )
    }
}

/**
 * Compact expandable Tri-Silicon Live Telemetry HUD pill displaying NPU/GPU/CPU state,
 * last decode throughput/TTFT, thermal budget, RAM, compiled macros, Second Brain count,
 * and Local Edge Server status.
 */
@Composable
fun TriSiliconHudPill(
    snapshot: TriSiliconSnapshot,
    accentColor: Color,
    onOpenControls: () -> Unit,
    onOpenEdgeSettings: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val comfort = LocalOryonComfort.current
    var expanded by remember { mutableStateOf(false) }

    val hudTint = when (snapshot.thermalBudget.tier) {
        SiliconThermalTier.CRITICAL -> OryonColors.ErrorRed
        SiliconThermalTier.THROTTLED -> OryonColors.AccentAmber
        else -> accentColor
    }

    Column(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .oryonGlassSurface(
                    shape = RoundedCornerShape(16.dp),
                    reduceTransparency = comfort.reduceTransparency,
                    fillAlpha = 0.065f,
                    borderAlpha = 0.22f,
                )
                .clickable { expanded = !expanded }
                .padding(horizontal = 12.dp, vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.weight(1f),
            ) {
                Box(
                    modifier = Modifier
                        .size(7.dp)
                        .clip(CircleShape)
                        .background(hudTint),
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = "SILICON HUD",
                    color = hudTint,
                    fontSize = 10.sp,
                    fontWeight = FontWeight.SemiBold,
                    letterSpacing = 1.1.sp,
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = snapshot.compactSummaryLine(),
                    color = OryonColors.Secondary,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Text(
                text = if (expanded) "Hide" else "Details",
                color = OryonColors.Muted,
                fontSize = 11.sp,
                fontWeight = FontWeight.Medium,
            )
        }

        if (expanded) {
            Spacer(modifier = Modifier.height(6.dp))
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .oryonGlassSurface(
                        shape = RoundedCornerShape(18.dp),
                        reduceTransparency = comfort.reduceTransparency,
                        fillAlpha = 0.085f,
                        borderAlpha = 0.24f,
                    )
                    .padding(horizontal = 14.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                HudMetricRow("Engine", "${snapshot.acceleratorLabel} · ${snapshot.modelName}")
                val perfDetail = if (snapshot.lastDecodeTokPerSec > 0.0) {
                    "%.1f tok/s · prefill %.1f tok/s · TTFT %d ms".format(
                        Locale.US,
                        snapshot.lastDecodeTokPerSec,
                        snapshot.lastPrefillTokPerSec,
                        snapshot.lastTtftMs,
                    )
                } else {
                    "Idle · ready for zero-TTFT or NPU turn"
                }
                HudMetricRow("Throughput", perfDetail)
                val headroomStr = if (snapshot.thermalBudget.headroom.isNaN()) {
                    "nominal"
                } else {
                    "%.2f".format(Locale.US, snapshot.thermalBudget.headroom)
                }
                HudMetricRow(
                    "Thermal",
                    "${snapshot.thermalBudget.statusBadge} (headroom $headroomStr · cap ${snapshot.thermalBudget.maxOutputTokensCap} tok)",
                )
                HudMetricRow(
                    "RAM",
                    "%.2f GB free / %.2f GB total".format(Locale.US, snapshot.freeRamGb, snapshot.totalRamGb),
                )
                HudMetricRow(
                    "Memory & Flows",
                    "${snapshot.compiledWorkflowCount} compiled macros · ${snapshot.secondBrainCount} Second Brain notes",
                )
                HudMetricRow("Edge Node", snapshot.edgeServerStatus)

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 4.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(14.dp))
                            .background(OryonColors.Card)
                            .border(BorderStroke(1.dp, accentColor.copy(alpha = 0.42f)), RoundedCornerShape(14.dp))
                            .clickable(onClick = onOpenControls)
                            .padding(horizontal = 11.dp, vertical = 6.dp),
                    ) {
                        Text(
                            text = "Silicon Controls",
                            color = OryonColors.Primary,
                            fontSize = 11.5.sp,
                            fontWeight = FontWeight.Medium,
                        )
                    }
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(14.dp))
                            .background(OryonColors.Card)
                            .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(14.dp))
                            .clickable(onClick = onOpenEdgeSettings)
                            .padding(horizontal = 11.dp, vertical = 6.dp),
                    ) {
                        Text(
                            text = "Edge Server",
                            color = OryonColors.Primary,
                            fontSize = 11.5.sp,
                            fontWeight = FontWeight.Medium,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun HudMetricRow(label: String, value: String) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.Top,
    ) {
        Text(
            text = label,
            color = OryonColors.Muted,
            fontSize = 11.sp,
            modifier = Modifier.width(96.dp),
        )
        Text(
            text = value,
            color = OryonColors.Primary,
            fontSize = 11.sp,
            fontFamily = FontFamily.Monospace,
            modifier = Modifier.weight(1f),
        )
    }
}
