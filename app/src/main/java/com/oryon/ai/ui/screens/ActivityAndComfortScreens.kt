package com.oryon.ai.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.oryon.ai.R
import com.oryon.ai.agent.VerifiedChangeRecord
import com.oryon.ai.agent.undoActionLabel
import com.oryon.ai.server.EdgeServerAuth
import com.oryon.ai.server.LocalEdgeServer
import com.oryon.ai.ui.components.ChatSession
import com.oryon.ai.ui.components.SessionStatus
import com.oryon.ai.ui.theme.LocalOryonComfort
import com.oryon.ai.ui.theme.OryonColors
import com.oryon.ai.ui.theme.OryonComfortState
import com.oryon.ai.ui.theme.oryonGlassSurface
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

private enum class ActivityFilter(val label: String) {
    ALL("All"),
    COMPLETED("Completed"),
    NEEDS_ATTENTION("Paused"),
}

/**
 * Screen 15 · Activity & Chat History displaying persisted [ChatSession] threads
 * with filter pills, inline search, New Chat (+), individual deletion, and Clear local history.
 */
@Composable
fun ActivityHistoryScreen(
    sessions: List<ChatSession>,
    activeSessionId: String,
    canClear: Boolean,
    canNewChat: Boolean,
    accentColor: Color,
    onBack: () -> Unit,
    onNewChat: () -> Unit,
    onOpenComfortAccess: () -> Unit,
    onSelectSession: (ChatSession) -> Unit,
    onDeleteSession: (String) -> Unit,
    onUndoSessionChange: (String, VerifiedChangeRecord) -> Unit,
    onClearHistory: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val comfort = LocalOryonComfort.current
    var filter by remember { mutableStateOf(ActivityFilter.ALL) }
    var searchOpen by remember { mutableStateOf(false) }
    var searchQuery by remember { mutableStateOf("") }

    val filtered by remember(sessions, filter, searchQuery) {
        derivedStateOf {
            sessions.filter { session ->
                val matchesFilter = when (filter) {
                    ActivityFilter.ALL -> true
                    ActivityFilter.COMPLETED -> session.status == SessionStatus.COMPLETED
                    ActivityFilter.NEEDS_ATTENTION -> session.status != SessionStatus.COMPLETED
                }
                val q = searchQuery.trim()
                val matchesQuery = q.isEmpty() ||
                    session.title.contains(q, ignoreCase = true) ||
                    session.modelName.contains(q, ignoreCase = true) ||
                    session.acceleratorName.contains(q, ignoreCase = true) ||
                    session.messages.any { it.text.contains(q, ignoreCase = true) }
                matchesFilter && matchesQuery
            }
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .statusBarsPadding()
            .navigationBarsPadding(),
    ) {
        // Navigation bar (`21:1258`)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(56.dp)
                .padding(horizontal = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                modifier = Modifier
                    .size(48.dp)
                    .clip(CircleShape)
                    .clickable(onClick = onBack),
                contentAlignment = Alignment.Center,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_back),
                    contentDescription = "Back to chat",
                    modifier = Modifier.size(22.dp),
                )
            }
            Spacer(modifier = Modifier.width(6.dp))
            Text(
                text = "Activity",
                color = OryonColors.Primary,
                fontSize = 22.sp,
                fontWeight = FontWeight.Medium,
                modifier = Modifier.weight(1f),
            )

            // New Chat (+) action
            Box(
                modifier = Modifier
                    .size(44.dp)
                    .alpha(if (canNewChat) 1f else 0.45f)
                    .oryonGlassSurface(
                        shape = CircleShape,
                        reduceTransparency = comfort.reduceTransparency,
                        fillAlpha = 0.08f,
                        borderAlpha = 0.24f,
                    )
                    .clickable(enabled = canNewChat, onClick = onNewChat),
                contentAlignment = Alignment.Center,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_plus),
                    contentDescription = "New chat",
                    colorFilter = ColorFilter.tint(accentColor),
                    modifier = Modifier.size(19.dp),
                )
            }
            Spacer(modifier = Modifier.width(8.dp))

            // Comfort & access quick entry button
            Box(
                modifier = Modifier
                    .size(44.dp)
                    .oryonGlassSurface(
                        shape = CircleShape,
                        reduceTransparency = comfort.reduceTransparency,
                        fillAlpha = 0.08f,
                        borderAlpha = 0.16f,
                    )
                    .clickable(onClick = onOpenComfortAccess),
                contentAlignment = Alignment.Center,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_sliders),
                    contentDescription = "Comfort & access",
                    colorFilter = ColorFilter.tint(OryonColors.Secondary),
                    modifier = Modifier.size(20.dp),
                )
            }
            Spacer(modifier = Modifier.width(8.dp))

            // Search toggle button
            Box(
                modifier = Modifier
                    .size(48.dp)
                    .oryonGlassSurface(
                        shape = CircleShape,
                        reduceTransparency = comfort.reduceTransparency,
                        fillAlpha = 0.08f,
                        borderAlpha = if (searchOpen) 0.34f else 0.16f,
                    )
                    .clickable {
                        searchOpen = !searchOpen
                        if (!searchOpen) searchQuery = ""
                    },
                contentAlignment = Alignment.Center,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_search),
                    contentDescription = "Search activity",
                    colorFilter = ColorFilter.tint(if (searchOpen) accentColor else OryonColors.Secondary),
                    modifier = Modifier.size(22.dp),
                )
            }
        }

        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .padding(horizontal = 20.dp),
        ) {
            Spacer(modifier = Modifier.height(6.dp))
            Text(
                text = "Your actions, kept on your device.",
                color = OryonColors.Secondary,
                fontSize = 16.sp,
            )

            AnimatedVisibility(
                visible = searchOpen,
                enter = expandVertically() + fadeIn(),
                exit = shrinkVertically() + fadeOut(),
            ) {
                Box(
                    modifier = Modifier
                        .padding(top = 12.dp)
                        .fillMaxWidth()
                        .height(46.dp)
                        .clip(RoundedCornerShape(18.dp))
                        .background(OryonColors.Card)
                        .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(18.dp))
                        .padding(horizontal = 14.dp),
                    contentAlignment = Alignment.CenterStart,
                ) {
                    if (searchQuery.isEmpty()) {
                        Text(
                            text = "Filter prompts, outputs, or accelerators...",
                            color = OryonColors.Muted,
                            fontSize = 13.sp,
                        )
                    }
                    BasicTextField(
                        value = searchQuery,
                        onValueChange = { searchQuery = it },
                        singleLine = true,
                        textStyle = TextStyle(color = OryonColors.Primary, fontSize = 14.sp),
                        cursorBrush = SolidColor(accentColor),
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            }

            Spacer(modifier = Modifier.height(16.dp))

            // Filter pills (`21:1268`)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                ActivityFilter.entries.forEach { item ->
                    val selected = filter == item
                    Box(
                        modifier = Modifier
                            .height(44.dp)
                            .clip(RoundedCornerShape(22.dp))
                            .background(if (selected) OryonColors.Primary else OryonColors.Card)
                            .border(
                                BorderStroke(
                                    1.dp,
                                    if (selected) OryonColors.Primary else OryonColors.BorderSubtle,
                                ),
                                RoundedCornerShape(22.dp),
                            )
                            .clickable { filter = item }
                            .padding(horizontal = 18.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = item.label,
                            color = if (selected) OryonColors.Background else OryonColors.Secondary,
                            fontSize = 14.sp,
                            fontWeight = FontWeight.Medium,
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(22.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "RECENT ON DEVICE",
                    color = OryonColors.Secondary,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                    letterSpacing = 1.5.sp,
                )
                Text(
                    text = "Comfort & access >",
                    color = OryonColors.Primary,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                    modifier = Modifier
                        .clip(RoundedCornerShape(10.dp))
                        .clickable(onClick = onOpenComfortAccess)
                        .padding(horizontal = 6.dp, vertical = 4.dp),
                )
            }

            Spacer(modifier = Modifier.height(12.dp))

            if (filtered.isEmpty()) {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(22.dp))
                        .background(OryonColors.Card)
                        .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(22.dp))
                        .padding(24.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Image(
                            painter = painterResource(id = R.drawable.ic_oryon_lock),
                            contentDescription = null,
                            modifier = Modifier.size(18.dp),
                        )
                        Spacer(modifier = Modifier.height(10.dp))
                        Text(
                            text = if (sessions.isEmpty()) {
                                "No local chats recorded yet.\nSend a prompt to start an offline thread."
                            } else {
                                "No matching local chat sessions."
                            },
                            color = OryonColors.Secondary,
                            fontSize = 14.sp,
                            lineHeight = 20.sp,
                            textAlign = androidx.compose.ui.text.style.TextAlign.Center,
                        )
                    }
                }
            } else {
                LazyColumn(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    contentPadding = PaddingValues(bottom = 12.dp),
                ) {
                    items(filtered, key = { it.id }) { session ->
                        ChatSessionCard(
                            session = session,
                            isActiveSession = session.id == activeSessionId,
                            accentColor = accentColor,
                            onOpen = { onSelectSession(session) },
                            onDelete = { onDeleteSession(session.id) },
                            onUndoChange = { change -> onUndoSessionChange(session.id, change) },
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(12.dp))

            Text(
                text = "Chats stay on device. Tap any thread to continue or clear local history.",
                color = OryonColors.Secondary,
                fontSize = 12.sp,
                lineHeight = 18.sp,
            )

            Spacer(modifier = Modifier.height(14.dp))

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 16.dp)
                    .height(52.dp)
                    .alpha(if (canClear) 1f else 0.38f)
                    .clip(RoundedCornerShape(26.dp))
                    .background(if (canClear) OryonColors.GlassControl else OryonColors.Card)
                    .border(
                        BorderStroke(
                            1.dp,
                            if (canClear) OryonColors.BorderGlassSoft else OryonColors.BorderSubtle,
                        ),
                        RoundedCornerShape(26.dp),
                    )
                    .clickable(enabled = canClear, onClick = onClearHistory),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "Clear local history",
                    color = if (canClear) OryonColors.Primary else OryonColors.Muted,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
        }
    }
}

@Composable
private fun ChatSessionCard(
    session: ChatSession,
    isActiveSession: Boolean,
    accentColor: Color,
    onOpen: () -> Unit,
    onDelete: () -> Unit,
    onUndoChange: (VerifiedChangeRecord) -> Unit,
) {
    val iconRes = when (session.status) {
        SessionStatus.COMPLETED -> R.drawable.ic_oryon_check
        SessionStatus.PAUSED -> R.drawable.ic_oryon_pause
        SessionStatus.ERROR -> R.drawable.ic_oryon_cancel_x
    }
    val msgCount = session.messages.size
    val countLabel = if (msgCount == 1) "1 message" else "$msgCount messages"
    val timeLabel = remember(session.updatedAtMs) {
        SimpleDateFormat("HH:mm", Locale.getDefault()).format(Date(session.updatedAtMs))
    }
    val preview = remember(session.messages) {
        session.messages.lastOrNull { it.text.isNotBlank() }?.text
            ?.replace('\n', ' ')
            ?.trim()
            ?.take(160)
            .orEmpty()
    }
    val changes = remember(session.messages) {
        session.messages.flatMap { it.verifiedChanges }
    }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(22.dp))
            .background(OryonColors.Card)
            .border(
                BorderStroke(
                    1.dp,
                    if (isActiveSession) accentColor.copy(alpha = 0.40f) else OryonColors.BorderSubtle,
                ),
                RoundedCornerShape(22.dp),
            )
            .clickable(onClick = onOpen)
            .padding(start = 17.dp, end = 12.dp, top = 16.dp, bottom = 16.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.Top,
        ) {
            Image(
                painter = painterResource(id = iconRes),
                contentDescription = session.status.name,
                colorFilter = if (session.status == SessionStatus.PAUSED) {
                    ColorFilter.tint(accentColor)
                } else {
                    null
                },
                modifier = Modifier
                    .padding(top = 2.dp)
                    .size(20.dp),
            )
            Spacer(modifier = Modifier.width(12.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = session.title,
                    color = OryonColors.Primary,
                    fontSize = 16.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Spacer(modifier = Modifier.height(3.dp))
                Text(
                    text = if (isActiveSession) "$countLabel · $timeLabel · Active" else "$countLabel · $timeLabel",
                    color = if (isActiveSession) accentColor else OryonColors.Secondary,
                    fontSize = 12.sp,
                )
            }
            Box(
                modifier = Modifier
                    .size(36.dp)
                    .clip(CircleShape)
                    .clickable(onClick = onDelete),
                contentAlignment = Alignment.Center,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_remove_sm),
                    contentDescription = "Delete chat session",
                    colorFilter = ColorFilter.tint(OryonColors.Muted),
                    modifier = Modifier.size(14.dp),
                )
            }
            Box(
                modifier = Modifier
                    .size(36.dp)
                    .clip(CircleShape)
                    .clickable(onClick = onOpen),
                contentAlignment = Alignment.Center,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_chevron_right),
                    contentDescription = "Open chat session",
                    modifier = Modifier.size(18.dp),
                )
            }
        }
        if (preview.isNotEmpty()) {
            Spacer(modifier = Modifier.height(10.dp))
            Text(
                text = preview,
                color = OryonColors.Secondary,
                fontSize = 13.5.sp,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
        }
        val badgeText = listOf(session.modelName, session.acceleratorName)
            .filter { it.isNotBlank() }
            .joinToString(" · ")
        if (badgeText.isNotEmpty()) {
            Spacer(modifier = Modifier.height(6.dp))
            Text(
                text = badgeText,
                color = OryonColors.Muted,
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
        if (changes.isNotEmpty()) {
            Spacer(modifier = Modifier.height(10.dp))
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(14.dp))
                    .background(OryonColors.GlassInset)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(14.dp))
                    .padding(horizontal = 11.dp, vertical = 9.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                changes.forEach { change ->
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = change.title,
                                color = OryonColors.Primary,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.Medium,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            Text(
                                text = change.statusNote,
                                color = if (change.undone) OryonColors.Muted else accentColor,
                                fontSize = 10.5.sp,
                                fontFamily = FontFamily.Monospace,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        if (change.canUndo && !change.undone) {
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(OryonColors.Card)
                                    .border(
                                        BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)),
                                        RoundedCornerShape(12.dp),
                                    )
                                    .clickable { onUndoChange(change) }
                                    .padding(horizontal = 10.dp, vertical = 5.dp),
                            ) {
                                Text(
                                    text = change.undoActionLabel(),
                                    color = OryonColors.Primary,
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.Medium,
                                )
                            }
                        } else if (change.undone) {
                            Text(
                                text = "Undone",
                                color = OryonColors.Muted,
                                fontSize = 10.5.sp,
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
 * Screen 16 · Comfort & access (`21:951`) with Reduce motion + Reduce transparency toggles
 * and Android system display font scale shortcut.
 */
@Composable
fun ComfortAndAccessScreen(
    comfortState: OryonComfortState,
    accessibilityEnabled: Boolean,
    memoryCount: Int,
    docPackCount: Int = 0,
    skillCount: Int = 0,
    notificationIndexingEnabled: Boolean,
    notificationListenerGranted: Boolean,
    activeEmbedderLabel: String = "Deterministic 256d (Default)",
    hasExternalEmbedder: Boolean = false,
    isReindexingMemories: Boolean = false,
    onSelectExternalEmbedder: () -> Unit = {},
    onResetEmbedderToDefault: () -> Unit = {},
    onReindexMemories: () -> Unit = {},
    onImportDocPack: () -> Unit = {},
    onImportSkill: () -> Unit = {},
    edgeServerRunning: Boolean,
    edgeServerPort: Int,
    edgeAllowLan: Boolean,
    edgeRequirePqcOnLan: Boolean = false,
    edgeBearerToken: String,
    accentColor: Color,
    onToggleReduceMotion: (Boolean) -> Unit,
    onToggleReduceTransparency: (Boolean) -> Unit,
    onToggleNotificationIndexing: (Boolean) -> Unit,
    onWipeAllMemories: () -> Unit,
    onToggleEdgeServer: (Boolean) -> Unit,
    onToggleEdgeAllowLan: (Boolean) -> Unit,
    onToggleEdgeRequirePqcOnLan: (Boolean) -> Unit = {},
    onRotateEdgeToken: () -> Unit,
    onCopyText: (label: String, text: String) -> Unit,
    onOpenAndroidDisplaySettings: () -> Unit,
    onOpenAccessibilityOnboarding: () -> Unit,
    onRestoreDefaults: () -> Unit,
    onBack: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val fontScalePct = (LocalDensity.current.fontScale * 100f).roundToInt()

    Column(
        modifier = modifier
            .fillMaxSize()
            .statusBarsPadding()
            .navigationBarsPadding(),
    ) {
        // Navigation bar (`21:1303`)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(56.dp)
                .padding(horizontal = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                modifier = Modifier
                    .size(48.dp)
                    .clip(CircleShape)
                    .clickable(onClick = onBack),
                contentAlignment = Alignment.Center,
            ) {
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_back),
                    contentDescription = "Back",
                    modifier = Modifier.size(22.dp),
                )
            }
            Spacer(modifier = Modifier.width(6.dp))
            Text(
                text = "Comfort & access",
                color = OryonColors.Primary,
                fontSize = 22.sp,
                fontWeight = FontWeight.Medium,
            )
        }

        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp),
        ) {
            Spacer(modifier = Modifier.height(20.dp))
            Text(
                text = "Clarity, your way.",
                color = OryonColors.Primary,
                fontSize = 29.sp,
                lineHeight = 36.sp,
                fontWeight = FontWeight.Medium,
                letterSpacing = (-0.6).sp,
            )
            Spacer(modifier = Modifier.height(10.dp))
            Text(
                text = "Choose a calmer display. Text follows\nyour Android settings.",
                color = OryonColors.Secondary,
                fontSize = 16.sp,
                lineHeight = 24.5.sp,
            )

            Spacer(modifier = Modifier.height(26.dp))

            // Grouped toggle card (`21:1313`)
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(24.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(24.dp))
                    .padding(horizontal = 19.dp, vertical = 18.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.Top,
                ) {
                    Column(modifier = Modifier.weight(1f).padding(end = 14.dp)) {
                        Text(
                            text = "Reduce motion",
                            color = OryonColors.Primary,
                            fontSize = 16.sp,
                            fontWeight = FontWeight.Medium,
                        )
                        Spacer(modifier = Modifier.height(6.dp))
                        Text(
                            text = "Keep generation indicators still.\nBreathing and rotation are off.",
                            color = OryonColors.Secondary,
                            fontSize = 14.sp,
                            lineHeight = 21.sp,
                        )
                    }
                    OryonComfortSwitch(
                        checked = comfortState.reduceMotion,
                        onCheckedChange = onToggleReduceMotion,
                    )
                }

                Spacer(modifier = Modifier.height(18.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(1.dp)
                        .background(OryonColors.BorderSubtle),
                )
                Spacer(modifier = Modifier.height(18.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.Top,
                ) {
                    Column(modifier = Modifier.weight(1f).padding(end = 14.dp)) {
                        Text(
                            text = "Reduce transparency",
                            color = OryonColors.Primary,
                            fontSize = 16.sp,
                            fontWeight = FontWeight.Medium,
                        )
                        Spacer(modifier = Modifier.height(6.dp))
                        Text(
                            text = "Use opaque surfaces behind\ntext and controls.",
                            color = OryonColors.Secondary,
                            fontSize = 14.sp,
                            lineHeight = 21.sp,
                        )
                    }
                    OryonComfortSwitch(
                        checked = comfortState.reduceTransparency,
                        onCheckedChange = onToggleReduceTransparency,
                    )
                }
            }

            Spacer(modifier = Modifier.height(18.dp))

            // Text size card (`21:1330`)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(24.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(24.dp))
                    .clickable(onClick = onOpenAndroidDisplaySettings)
                    .padding(horizontal = 19.dp, vertical = 16.dp),
                verticalAlignment = Alignment.Top,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Text size",
                        color = OryonColors.Primary,
                        fontSize = 16.sp,
                        fontWeight = FontWeight.Medium,
                    )
                    Spacer(modifier = Modifier.height(4.dp))
                    Text(
                        text = "Follows your Android font size ($fontScalePct%).",
                        color = OryonColors.Secondary,
                        fontSize = 14.sp,
                    )
                    Spacer(modifier = Modifier.height(10.dp))
                    Text(
                        text = "Open Android settings",
                        color = OryonColors.Primary,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_chevron_right),
                    contentDescription = "Open settings",
                    modifier = Modifier
                        .padding(top = 4.dp)
                        .size(20.dp),
                )
            }

            Spacer(modifier = Modifier.height(14.dp))

            // Screen Assistant (Accessibility) status card
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(24.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(24.dp))
                    .clickable(onClick = onOpenAccessibilityOnboarding)
                    .padding(horizontal = 19.dp, vertical = 16.dp),
                verticalAlignment = Alignment.Top,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Screen Assistant",
                        color = OryonColors.Primary,
                        fontSize = 16.sp,
                        fontWeight = FontWeight.Medium,
                    )
                    Spacer(modifier = Modifier.height(4.dp))
                    Text(
                        text = if (accessibilityEnabled) {
                            "Active · Reads visible controls locally on demand."
                        } else {
                            "Disabled · Allow local screen context when asked."
                        },
                        color = if (accessibilityEnabled) accentColor else OryonColors.Secondary,
                        fontSize = 14.sp,
                    )
                    Spacer(modifier = Modifier.height(10.dp))
                    Text(
                        text = if (accessibilityEnabled) "Review or manage access" else "Enable Screen Assistant",
                        color = OryonColors.Primary,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
                Image(
                    painter = painterResource(id = R.drawable.ic_oryon_chevron_right),
                    contentDescription = "Manage Screen Assistant",
                    modifier = Modifier
                        .padding(top = 4.dp)
                        .size(20.dp),
                )
            }

            Spacer(modifier = Modifier.height(14.dp))

            // Encrypted Second Brain Memory card
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(24.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(24.dp))
                    .padding(horizontal = 19.dp, vertical = 18.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(
                        text = "Second Brain Memory",
                        color = OryonColors.Primary,
                        fontSize = 16.sp,
                        fontWeight = FontWeight.Medium,
                    )
                    Text(
                        text = if (memoryCount == 1) "1 encrypted note" else "$memoryCount encrypted",
                        color = accentColor,
                        fontSize = 11.sp,
                        fontFamily = FontFamily.Monospace,
                    )
                }
                Spacer(modifier = Modifier.height(4.dp))
                Text(
                    text = "Hardware Keystore AES-256-GCM · Banking/UPI/OTPs excluded.",
                    color = OryonColors.Secondary,
                    fontSize = 12.5.sp,
                    lineHeight = 18.sp,
                )

                Spacer(modifier = Modifier.height(16.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.Top,
                ) {
                    Column(modifier = Modifier.weight(1f).padding(end = 14.dp)) {
                        Text(
                            text = "Notification Indexing",
                            color = OryonColors.Primary,
                            fontSize = 14.5.sp,
                            fontWeight = FontWeight.Medium,
                        )
                        Spacer(modifier = Modifier.height(4.dp))
                        Text(
                            text = when {
                                notificationIndexingEnabled && notificationListenerGranted ->
                                    "Active · Filtering & indexing non-sensitive alerts."
                                notificationIndexingEnabled ->
                                    "Tap to grant Notification Access in Android settings."
                                else ->
                                    "Off by default · Opt in to remember deliveries & reminders."
                            },
                            color = if (notificationIndexingEnabled) accentColor else OryonColors.Secondary,
                            fontSize = 12.5.sp,
                            lineHeight = 18.sp,
                        )
                    }
                    OryonComfortSwitch(
                        checked = notificationIndexingEnabled,
                        onCheckedChange = onToggleNotificationIndexing,
                    )
                }

                Spacer(modifier = Modifier.height(14.dp))
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(16.dp))
                        .background(OryonColors.GlassInset)
                        .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(16.dp))
                        .padding(horizontal = 13.dp, vertical = 11.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(modifier = Modifier.weight(1f).padding(end = 10.dp)) {
                            Text(
                                text = "EMBEDDING ENGINE",
                                color = OryonColors.Muted,
                                fontSize = 9.5.sp,
                                letterSpacing = 1.1.sp,
                            )
                            Spacer(modifier = Modifier.height(2.dp))
                            Text(
                                text = activeEmbedderLabel,
                                color = if (hasExternalEmbedder) accentColor else OryonColors.Primary,
                                fontSize = 12.sp,
                                fontFamily = FontFamily.Monospace,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(OryonColors.Card)
                                    .border(
                                        BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)),
                                        RoundedCornerShape(12.dp),
                                    )
                                    .clickable(onClick = onSelectExternalEmbedder)
                                    .padding(horizontal = 10.dp, vertical = 6.dp),
                            ) {
                                Text(
                                    text = if (hasExternalEmbedder) "Swap .litertlm" else "Load .litertlm",
                                    color = accentColor,
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.Medium,
                                )
                            }
                            if (hasExternalEmbedder) {
                                Box(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(12.dp))
                                        .background(OryonColors.Card)
                                        .border(
                                            BorderStroke(1.dp, OryonColors.BorderSubtle),
                                            RoundedCornerShape(12.dp),
                                        )
                                        .clickable(onClick = onResetEmbedderToDefault)
                                        .padding(horizontal = 10.dp, vertical = 6.dp),
                                ) {
                                    Text("Reset", color = OryonColors.Secondary, fontSize = 11.sp)
                                }
                            }
                        }
                    }

                    val canReindex = memoryCount > 0 && !isReindexingMemories
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(40.dp)
                            .alpha(if (canReindex) 1f else 0.48f)
                            .clip(RoundedCornerShape(14.dp))
                            .background(OryonColors.Card)
                            .border(
                                BorderStroke(
                                    1.dp,
                                    if (canReindex) accentColor.copy(alpha = 0.45f) else OryonColors.BorderSubtle,
                                ),
                                RoundedCornerShape(14.dp),
                            )
                            .clickable(enabled = canReindex, onClick = onReindexMemories),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = if (isReindexingMemories) "Re-indexing vectors..." else "Re-index Memories",
                            color = if (canReindex) accentColor else OryonColors.Muted,
                            fontSize = 12.5.sp,
                            fontWeight = FontWeight.Medium,
                        )
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .height(40.dp)
                                .clip(RoundedCornerShape(14.dp))
                                .background(OryonColors.Card)
                                .border(
                                    BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)),
                                    RoundedCornerShape(14.dp),
                                )
                                .clickable(onClick = onImportDocPack),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                text = "Import Doc Pack (PDF / MD / TXT)",
                                color = accentColor,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.Medium,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        Text(
                            text = "$docPackCount packs",
                            color = OryonColors.Muted,
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                        )
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .height(40.dp)
                                .clip(RoundedCornerShape(14.dp))
                                .background(OryonColors.Card)
                                .border(
                                    BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)),
                                    RoundedCornerShape(14.dp),
                                )
                                .clickable(onClick = onImportSkill),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                text = "Import Skill (.oryon-skill.json)",
                                color = accentColor,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.Medium,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        Text(
                            text = "$skillCount skills",
                            color = OryonColors.Muted,
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                        )
                    }
                }

                Spacer(modifier = Modifier.height(12.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(44.dp)
                        .alpha(if (memoryCount > 0) 1f else 0.45f)
                        .clip(RoundedCornerShape(18.dp))
                        .background(OryonColors.GlassInset)
                        .border(
                            BorderStroke(
                                1.dp,
                                if (memoryCount > 0) OryonColors.ErrorRed.copy(alpha = 0.45f) else OryonColors.BorderSubtle,
                            ),
                            RoundedCornerShape(18.dp),
                        )
                        .clickable(enabled = memoryCount > 0, onClick = onWipeAllMemories),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = if (memoryCount > 0) "Wipe All Memories ($memoryCount)" else "Wipe All Memories",
                        color = if (memoryCount > 0) OryonColors.ErrorRed else OryonColors.Muted,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }

            Spacer(modifier = Modifier.height(14.dp))

            // Authenticated Local OpenAI + Read-Only MCP Edge Server card (OFF by default)
            val displayPort = if (edgeServerPort > 0) edgeServerPort else LocalEdgeServer.DEFAULT_PORT
            val bindHost = if (edgeAllowLan) "0.0.0.0" else "127.0.0.1"
            val sampleHost = if (edgeAllowLan) "<phone-lan-ip>" else "127.0.0.1"
            val curlSample = "curl -s http://$sampleHost:$displayPort/v1/models -H \"Authorization: Bearer $edgeBearerToken\""
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(24.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(24.dp))
                    .padding(horizontal = 19.dp, vertical = 18.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(
                        text = "Local Edge Server",
                        color = OryonColors.Primary,
                        fontSize = 16.sp,
                        fontWeight = FontWeight.Medium,
                    )
                    Text(
                        text = if (edgeServerRunning) "$bindHost:$displayPort" else "Stopped",
                        color = if (edgeServerRunning) accentColor else OryonColors.Muted,
                        fontSize = 11.sp,
                        fontFamily = FontFamily.Monospace,
                    )
                }
                Spacer(modifier = Modifier.height(4.dp))
                Text(
                    text = "OpenAI + read-only MCP node · Bearer auth required · No mutating actions.",
                    color = OryonColors.Secondary,
                    fontSize = 12.5.sp,
                    lineHeight = 18.sp,
                )

                Spacer(modifier = Modifier.height(14.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f).padding(end = 14.dp)) {
                        Text(
                            text = if (edgeServerRunning) "Server Active" else "Enable Edge Server",
                            color = OryonColors.Primary,
                            fontSize = 14.5.sp,
                            fontWeight = FontWeight.Medium,
                        )
                        Text(
                            text = if (edgeServerRunning) {
                                "Serving /v1/models, /v1/chat/completions & read-only MCP"
                            } else {
                                "Off by default · binds loopback 127.0.0.1:$displayPort"
                            },
                            color = OryonColors.Secondary,
                            fontSize = 12.sp,
                            lineHeight = 17.sp,
                        )
                    }
                    OryonComfortSwitch(
                        checked = edgeServerRunning,
                        onCheckedChange = onToggleEdgeServer,
                    )
                }

                Spacer(modifier = Modifier.height(14.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    listOf(
                        false to "Loopback 127.0.0.1",
                        true to "LAN 0.0.0.0",
                    ).forEach { (lanFlag, label) ->
                        val active = edgeAllowLan == lanFlag
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .clip(RoundedCornerShape(14.dp))
                                .background(if (active) accentColor.copy(alpha = 0.14f) else OryonColors.GlassInset)
                                .border(
                                    BorderStroke(
                                        1.dp,
                                        if (active) accentColor.copy(alpha = 0.55f) else OryonColors.BorderSubtle,
                                    ),
                                    RoundedCornerShape(14.dp),
                                )
                                .clickable { onToggleEdgeAllowLan(lanFlag) }
                                .padding(horizontal = 10.dp, vertical = 8.dp),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                text = label,
                                color = if (active) OryonColors.Primary else OryonColors.Secondary,
                                fontSize = 11.5.sp,
                                fontWeight = if (active) FontWeight.Medium else FontWeight.Normal,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                }

                if (edgeAllowLan) {
                    Spacer(modifier = Modifier.height(12.dp))
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(14.dp))
                            .background(OryonColors.AccentAmber.copy(alpha = 0.10f))
                            .border(
                                BorderStroke(1.dp, OryonColors.AccentAmber.copy(alpha = 0.45f)),
                                RoundedCornerShape(14.dp),
                            )
                            .padding(horizontal = 12.dp, vertical = 10.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            text = "LAN binds cleartext HTTP over Wi-Fi. Enable 'Require PQC Envelope on LAN' for ML-KEM-768 encryption.",
                            color = OryonColors.AccentAmber,
                            fontSize = 11.5.sp,
                            lineHeight = 16.sp,
                        )
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
                                Text(
                                    text = "Require PQC Envelope on LAN",
                                    color = OryonColors.Primary,
                                    fontSize = 13.sp,
                                    fontWeight = FontWeight.Medium,
                                )
                                Text(
                                    text = if (edgeRequirePqcOnLan) {
                                        "Enforced · rejects cleartext POST via HTTP 426 (/v1/pqc/envelope only)"
                                    } else {
                                        "Optional · cleartext /v1/chat/completions & /mcp/call allowed on LAN"
                                    },
                                    color = OryonColors.Secondary,
                                    fontSize = 11.sp,
                                    lineHeight = 15.sp,
                                )
                            }
                            OryonComfortSwitch(
                                checked = edgeRequirePqcOnLan,
                                onCheckedChange = onToggleEdgeRequirePqcOnLan,
                            )
                        }
                    }
                }

                Spacer(modifier = Modifier.height(14.dp))
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(14.dp))
                        .background(OryonColors.GlassInset)
                        .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(14.dp))
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = "BEARER TOKEN",
                                color = OryonColors.Muted,
                                fontSize = 9.5.sp,
                                letterSpacing = 1.1.sp,
                            )
                            Text(
                                text = EdgeServerAuth.maskToken(edgeBearerToken),
                                color = OryonColors.Primary,
                                fontSize = 12.sp,
                                fontFamily = FontFamily.Monospace,
                            )
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(OryonColors.Card)
                                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(12.dp))
                                    .clickable { onCopyText("Bearer token", edgeBearerToken) }
                                    .padding(horizontal = 10.dp, vertical = 6.dp),
                            ) {
                                Text("Copy", color = OryonColors.Primary, fontSize = 11.sp)
                            }
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(OryonColors.Card)
                                    .border(
                                        BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)),
                                        RoundedCornerShape(12.dp),
                                    )
                                    .clickable(onClick = onRotateEdgeToken)
                                    .padding(horizontal = 10.dp, vertical = 6.dp),
                            ) {
                                Text("Rotate", color = accentColor, fontSize = 11.sp, fontWeight = FontWeight.Medium)
                            }
                        }
                    }

                    Text(
                        text = curlSample.replace(edgeBearerToken, EdgeServerAuth.maskToken(edgeBearerToken)),
                        color = OryonColors.Secondary,
                        fontSize = 10.5.sp,
                        fontFamily = FontFamily.Monospace,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(12.dp))
                            .background(OryonColors.Card)
                            .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(12.dp))
                            .clickable { onCopyText("curl snippet", curlSample) }
                            .padding(horizontal = 10.dp, vertical = 6.dp),
                    ) {
                        Text(
                            text = "Copy curl test command",
                            color = OryonColors.Primary,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Medium,
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(22.dp))

            Text(
                text = "Actions stay next to their content.\nStatus is always written, never color alone.",
                color = OryonColors.Secondary,
                fontSize = 14.sp,
                lineHeight = 21.5.sp,
            )

            Spacer(modifier = Modifier.height(22.dp))

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 20.dp)
                    .height(52.dp)
                    .clip(RoundedCornerShape(26.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(26.dp))
                    .clickable(onClick = onRestoreDefaults),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "Restore Oryon defaults",
                    color = OryonColors.Primary,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
        }
    }
}

/**
 * Exact 62dp x 32dp Oryon comfort toggle matching polished Figma Screen 16 (`21:1320`),
 * ensuring crisp spacing between the On/Off text label and circular thumb.
 */
@Composable
fun OryonComfortSwitch(
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
) {
    val comfort = LocalOryonComfort.current
    val animMs = if (comfort.reduceMotion) 0 else 180

    val trackColor by animateColorAsState(
        targetValue = if (checked) OryonColors.AccentAmber else Color(0xFF1F2937),
        animationSpec = tween(durationMillis = animMs),
        label = "switchTrack",
    )
    val thumbOffset by animateDpAsState(
        targetValue = if (checked) 34.dp else 4.dp,
        animationSpec = tween(durationMillis = animMs),
        label = "switchThumb",
    )

    Box(
        modifier = modifier
            .alpha(if (enabled) 1f else 0.40f)
            .size(width = 62.dp, height = 32.dp)
            .clip(RoundedCornerShape(16.dp))
            .background(trackColor)
            .border(
                BorderStroke(1.dp, if (checked) OryonColors.AccentAmber else OryonColors.BorderGlassSoft),
                RoundedCornerShape(16.dp),
            )
            .clickable(enabled = enabled) { onCheckedChange(!checked) },
        contentAlignment = Alignment.CenterStart,
    ) {
        if (checked) {
            Text(
                text = "On",
                color = OryonColors.Background,
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium,
                modifier = Modifier.padding(start = 8.dp),
            )
        } else {
            Text(
                text = "Off",
                color = OryonColors.Secondary,
                fontSize = 11.sp,
                fontWeight = FontWeight.Medium,
                modifier = Modifier
                    .align(Alignment.CenterEnd)
                    .padding(end = 8.dp),
            )
        }
        Box(
            modifier = Modifier
                .offset(x = thumbOffset)
                .size(24.dp)
                .clip(CircleShape)
                .background(if (checked) OryonColors.Background else OryonColors.Primary),
        )
    }
}
