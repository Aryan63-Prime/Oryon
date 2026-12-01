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
import com.oryon.ai.ui.theme.LocalOryonComfort
import com.oryon.ai.ui.theme.OryonColors
import com.oryon.ai.ui.theme.OryonComfortState
import com.oryon.ai.ui.theme.oryonGlassSurface
import kotlin.math.roundToInt

enum class ActivityReceiptStatus {
    COMPLETED,
    INTERRUPTED,
    CANCELLED,
}

data class ActivityReceipt(
    val id: String,
    val title: String,
    val timeLabel: String,
    val status: ActivityReceiptStatus,
    val summary: String,
    val telemetry: String,
)

private enum class ActivityFilter(val label: String) {
    ALL("All"),
    COMPLETED("Completed"),
    NEEDS_ATTENTION("Needs attention"),
}

/**
 * Screen 15 · Activity history (`21:902`) displaying real on-device session receipts,
 * live filter pills, inline search, Comfort & access link, and Clear local history.
 */
@Composable
fun ActivityHistoryScreen(
    receipts: List<ActivityReceipt>,
    canClear: Boolean,
    accentColor: Color,
    onBack: () -> Unit,
    onOpenComfortAccess: () -> Unit,
    onSelectReceipt: (ActivityReceipt) -> Unit,
    onClearHistory: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val comfort = LocalOryonComfort.current
    var filter by remember { mutableStateOf(ActivityFilter.ALL) }
    var searchOpen by remember { mutableStateOf(false) }
    var searchQuery by remember { mutableStateOf("") }

    val filtered = remember(receipts, filter, searchQuery) {
        receipts.filter { item ->
            val matchesFilter = when (filter) {
                ActivityFilter.ALL -> true
                ActivityFilter.COMPLETED -> item.status == ActivityReceiptStatus.COMPLETED
                ActivityFilter.NEEDS_ATTENTION -> item.status != ActivityReceiptStatus.COMPLETED
            }
            val q = searchQuery.trim()
            val matchesQuery = q.isEmpty() ||
                item.title.contains(q, ignoreCase = true) ||
                item.summary.contains(q, ignoreCase = true) ||
                item.telemetry.contains(q, ignoreCase = true)
            matchesFilter && matchesQuery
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
                            text = if (receipts.isEmpty()) {
                                "No local runs recorded yet.\nSend a prompt to start an offline log."
                            } else {
                                "No matching local activity."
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
                    items(filtered, key = { it.id }) { item ->
                        ActivityReceiptCard(
                            receipt = item,
                            accentColor = accentColor,
                            onClick = { onSelectReceipt(item) },
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(12.dp))

            Text(
                text = "Receipts stay local. Clearing history removes saved logs and resets the active conversation.",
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
                    .alpha(if (canClear) 1f else 0.45f)
                    .clip(RoundedCornerShape(26.dp))
                    .background(OryonColors.Card)
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(26.dp))
                    .clickable(enabled = canClear, onClick = onClearHistory),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "Clear local history",
                    color = OryonColors.Secondary,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
        }
    }
}

@Composable
private fun ActivityReceiptCard(
    receipt: ActivityReceipt,
    accentColor: Color,
    onClick: () -> Unit,
) {
    val iconRes = when (receipt.status) {
        ActivityReceiptStatus.COMPLETED -> R.drawable.ic_oryon_check
        ActivityReceiptStatus.INTERRUPTED -> R.drawable.ic_oryon_pause
        ActivityReceiptStatus.CANCELLED -> R.drawable.ic_oryon_cancel_x
    }
    val statusWord = when (receipt.status) {
        ActivityReceiptStatus.COMPLETED -> "Completed"
        ActivityReceiptStatus.INTERRUPTED -> "Interrupted"
        ActivityReceiptStatus.CANCELLED -> "Error"
    }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(22.dp))
            .background(OryonColors.Card)
            .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(22.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 17.dp, vertical = 16.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.Top,
        ) {
            Image(
                painter = painterResource(id = iconRes),
                contentDescription = statusWord,
                colorFilter = if (receipt.status == ActivityReceiptStatus.INTERRUPTED) {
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
                    text = receipt.title,
                    color = OryonColors.Primary,
                    fontSize = 16.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Spacer(modifier = Modifier.height(3.dp))
                Text(
                    text = "$statusWord · ${receipt.timeLabel}",
                    color = OryonColors.Secondary,
                    fontSize = 12.sp,
                )
            }
            Spacer(modifier = Modifier.width(8.dp))
            Image(
                painter = painterResource(id = R.drawable.ic_oryon_chevron_right),
                contentDescription = "Inspect",
                modifier = Modifier.size(18.dp),
            )
        }
        Spacer(modifier = Modifier.height(12.dp))
        Text(
            text = receipt.summary,
            color = OryonColors.Secondary,
            fontSize = 13.5.sp,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
        )
        if (receipt.telemetry.isNotBlank()) {
            Spacer(modifier = Modifier.height(6.dp))
            Text(
                text = receipt.telemetry,
                color = OryonColors.Muted,
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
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
    onToggleReduceMotion: (Boolean) -> Unit,
    onToggleReduceTransparency: (Boolean) -> Unit,
    onOpenAndroidDisplaySettings: () -> Unit,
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
            .size(width = 62.dp, height = 32.dp)
            .clip(RoundedCornerShape(16.dp))
            .background(trackColor)
            .border(
                BorderStroke(1.dp, if (checked) OryonColors.AccentAmber else OryonColors.BorderGlassSoft),
                RoundedCornerShape(16.dp),
            )
            .clickable { onCheckedChange(!checked) },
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
