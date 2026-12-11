package com.oryon.ai.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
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
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.oryon.ai.R
import com.oryon.ai.ui.theme.OryonColors
import kotlinx.coroutines.delay

internal sealed interface MarkdownBlock {
    data class Heading(val level: Int, val text: String) : MarkdownBlock
    data class Paragraph(val text: String) : MarkdownBlock
    data class BulletItem(val indentLevel: Int, val text: String) : MarkdownBlock
    data class OrderedItem(val indentLevel: Int, val numberLabel: String, val text: String) : MarkdownBlock
    data class CodeFence(val language: String, val code: String) : MarkdownBlock
}

private val ORDERED_LIST_REGEX = Regex("""^(\s*)(\d{1,4})[.)]\s+(.*)$""")
private val BULLET_LIST_REGEX = Regex("""^(\s*)([-*+•])\s+(.*)$""")
private val HEADING_REGEX = Regex("""^(#{1,6})\s+(.*)$""")

/**
 * Renders an assistant reply supporting headings, **bold**, *italic*, inline `code`,
 * ordered/bulleted lists, and fenced code blocks with one-tap Copy buttons.
 */
@Composable
fun OryonMarkdownContent(
    markdown: String,
    accentColor: Color,
    onCopyCode: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val (finalizedPrefix, activeTail) = remember(markdown) {
        splitFinalizedMarkdownPrefix(markdown)
    }
    val finalizedBlocks = remember(finalizedPrefix) {
        if (finalizedPrefix.isEmpty()) emptyList() else parseMarkdownBlocks(finalizedPrefix)
    }
    val tailBlocks = remember(activeTail) {
        if (activeTail.isEmpty()) emptyList() else parseMarkdownBlocks(activeTail)
    }
    val blocks = remember(finalizedBlocks, tailBlocks) {
        finalizedBlocks + tailBlocks
    }

    Column(
        modifier = modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        blocks.forEach { block ->
            when (block) {
                is MarkdownBlock.CodeFence -> {
                    MarkdownCodeBlockCard(
                        language = block.language,
                        code = block.code,
                        accentColor = accentColor,
                        onCopyCode = onCopyCode,
                    )
                }

                is MarkdownBlock.Heading -> {
                    val headingSize = when (block.level) {
                        1 -> 19.sp
                        2 -> 18.sp
                        else -> 17.sp
                    }
                    val styled = remember(block.text, accentColor) {
                        buildMarkdownInlineAnnotatedString(block.text, accentColor)
                    }
                    SelectionContainer {
                        Text(
                            text = styled,
                            color = OryonColors.Primary,
                            fontSize = headingSize,
                            lineHeight = 25.sp,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }
                }

                is MarkdownBlock.BulletItem -> {
                    val styled = remember(block.text, accentColor) {
                        buildMarkdownInlineAnnotatedString(block.text, accentColor)
                    }
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = (block.indentLevel.coerceAtMost(3) * 14).dp),
                        verticalAlignment = Alignment.Top,
                    ) {
                        Text(
                            text = "•",
                            color = accentColor,
                            fontSize = 16.sp,
                            lineHeight = 24.sp,
                            modifier = Modifier.padding(start = 4.dp, end = 10.dp),
                        )
                        Box(modifier = Modifier.weight(1f)) {
                            SelectionContainer {
                                Text(
                                    text = styled,
                                    color = OryonColors.Primary,
                                    fontSize = 16.sp,
                                    lineHeight = 24.5.sp,
                                )
                            }
                        }
                    }
                }

                is MarkdownBlock.OrderedItem -> {
                    val styled = remember(block.text, accentColor) {
                        buildMarkdownInlineAnnotatedString(block.text, accentColor)
                    }
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = (block.indentLevel.coerceAtMost(3) * 14).dp),
                        verticalAlignment = Alignment.Top,
                    ) {
                        Text(
                            text = "${block.numberLabel}.",
                            color = accentColor,
                            fontSize = 14.5.sp,
                            lineHeight = 24.sp,
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.Medium,
                            modifier = Modifier
                                .widthIn(min = 24.dp)
                                .padding(end = 8.dp),
                        )
                        Box(modifier = Modifier.weight(1f)) {
                            SelectionContainer {
                                Text(
                                    text = styled,
                                    color = OryonColors.Primary,
                                    fontSize = 16.sp,
                                    lineHeight = 24.5.sp,
                                )
                            }
                        }
                    }
                }

                is MarkdownBlock.Paragraph -> {
                    val styled = remember(block.text, accentColor) {
                        buildMarkdownInlineAnnotatedString(block.text, accentColor)
                    }
                    SelectionContainer {
                        Text(
                            text = styled,
                            color = OryonColors.Primary,
                            fontSize = 16.sp,
                            lineHeight = 25.sp,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun MarkdownCodeBlockCard(
    language: String,
    code: String,
    accentColor: Color,
    onCopyCode: (String) -> Unit,
) {
    var copied by remember(code) { mutableStateOf(false) }
    LaunchedEffect(copied) {
        if (copied) {
            delay(1500L)
            copied = false
        }
    }

    val shape = RoundedCornerShape(16.dp)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(Color(0xFF0A0F17))
            .border(BorderStroke(1.dp, OryonColors.BorderSubtle), shape),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = language.ifBlank { "code" }.lowercase(),
                color = OryonColors.Secondary,
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Medium,
            )

            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(10.dp))
                    .background(Color.White.copy(alpha = 0.06f))
                    .border(BorderStroke(1.dp, OryonColors.BorderSubtle), RoundedCornerShape(10.dp))
                    .clickable {
                        onCopyCode(code)
                        copied = true
                    }
                    .padding(horizontal = 10.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Image(
                    painter = painterResource(
                        id = if (copied) R.drawable.ic_oryon_check else R.drawable.ic_oryon_copy,
                    ),
                    contentDescription = "Copy code",
                    colorFilter = ColorFilter.tint(if (copied) accentColor else OryonColors.Secondary),
                    modifier = Modifier.size(13.dp),
                )
                Spacer(modifier = Modifier.width(5.dp))
                Text(
                    text = if (copied) "Copied" else "Copy",
                    color = if (copied) accentColor else OryonColors.Primary,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(1.dp)
                .background(OryonColors.BorderSubtle),
        )

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState())
                .padding(12.dp),
        ) {
            SelectionContainer {
                Text(
                    text = code,
                    color = Color(0xFFE2E8F0),
                    fontSize = 13.sp,
                    lineHeight = 19.sp,
                    fontFamily = FontFamily.Monospace,
                )
            }
        }
    }
}

internal fun splitFinalizedMarkdownPrefix(raw: String): Pair<String, String> {
    val text = if ('\r' in raw) raw.replace("\r\n", "\n") else raw
    if (text.length < 160) return "" to text
    var openFenceMarker: String? = null
    var lastSafeSplit = -1
    var i = 0
    while (i < text.length) {
        val lineStart = i == 0 || text[i - 1] == '\n'
        if (lineStart) {
            var j = i
            while (j < text.length && (text[j] == ' ' || text[j] == '\t')) {
                j++
            }
            if (text.startsWith("```", j)) {
                openFenceMarker = when (openFenceMarker) {
                    null -> "```"
                    "```" -> null
                    else -> openFenceMarker
                }
                i = j + 3
                continue
            }
            if (text.startsWith("~~~", j)) {
                openFenceMarker = when (openFenceMarker) {
                    null -> "~~~"
                    "~~~" -> null
                    else -> openFenceMarker
                }
                i = j + 3
                continue
            }
        }
        if (openFenceMarker == null && text[i] == '\n' && i + 1 < text.length && text[i + 1] == '\n') {
            lastSafeSplit = i + 2
            i += 2
            continue
        }
        i++
    }
    return if (lastSafeSplit > 0) {
        text.substring(0, lastSafeSplit) to text.substring(lastSafeSplit)
    } else {
        "" to text
    }
}

internal fun parseMarkdownBlocks(rawMarkdown: String): List<MarkdownBlock> {
    val lines = rawMarkdown.replace("\r\n", "\n").split('\n')
    val blocks = mutableListOf<MarkdownBlock>()
    val paragraphLines = mutableListOf<String>()

    fun flushParagraph() {
        if (paragraphLines.isNotEmpty()) {
            val joined = paragraphLines.joinToString("\n").trim()
            if (joined.isNotEmpty()) {
                blocks.add(MarkdownBlock.Paragraph(joined))
            }
            paragraphLines.clear()
        }
    }

    var idx = 0
    while (idx < lines.size) {
        val line = lines[idx]
        val trimmed = line.trimStart()

        if (trimmed.startsWith("```") || trimmed.startsWith("~~~")) {
            flushParagraph()
            val fenceMarker = if (trimmed.startsWith("```")) "```" else "~~~"
            val lang = trimmed.removePrefix(fenceMarker).trim().substringBefore(' ')
            val codeLines = mutableListOf<String>()
            idx++
            while (idx < lines.size) {
                val candidate = lines[idx]
                if (candidate.trimStart().startsWith(fenceMarker)) {
                    idx++
                    break
                }
                codeLines.add(candidate)
                idx++
            }
            blocks.add(MarkdownBlock.CodeFence(lang, codeLines.joinToString("\n")))
            continue
        }

        if (line.isBlank()) {
            flushParagraph()
            idx++
            continue
        }

        HEADING_REGEX.matchEntire(trimmed)?.let { m ->
            flushParagraph()
            blocks.add(
                MarkdownBlock.Heading(
                    level = m.groupValues[1].length,
                    text = m.groupValues[2].trim(),
                )
            )
            idx++
            continue
        }

        ORDERED_LIST_REGEX.matchEntire(line)?.let { m ->
            flushParagraph()
            val indent = m.groupValues[1].length / 2
            val num = m.groupValues[2]
            val body = m.groupValues[3]
            blocks.add(MarkdownBlock.OrderedItem(indent, num, body))
            idx++
            continue
        }

        BULLET_LIST_REGEX.matchEntire(line)?.let { m ->
            flushParagraph()
            val indent = m.groupValues[1].length / 2
            val body = m.groupValues[3]
            blocks.add(MarkdownBlock.BulletItem(indent, body))
            idx++
            continue
        }

        paragraphLines.add(line)
        idx++
    }
    flushParagraph()
    return blocks
}

internal fun buildMarkdownInlineAnnotatedString(
    text: String,
    accentColor: Color,
): AnnotatedString = buildAnnotatedString {
    appendMarkdownInline(this, text, 0, text.length, accentColor)
}

private fun appendMarkdownInline(
    builder: AnnotatedString.Builder,
    text: String,
    start: Int,
    end: Int,
    accentColor: Color,
) {
    var i = start
    while (i < end) {
        val c = text[i]

        // Escaped punctuation (\*, \`, \_, \\)
        if (c == '\\' && i + 1 < end && text[i + 1] in charArrayOf('*', '`', '_', '\\', '#')) {
            builder.append(text[i + 1])
            i += 2
            continue
        }

        // Inline code span (`...` or ``...``)
        if (c == '`') {
            var tickCount = 0
            while (i + tickCount < end && text[i + tickCount] == '`') tickCount++
            val marker = "`".repeat(tickCount)
            val closeIdx = text.indexOf(marker, i + tickCount)
            if (closeIdx in (i + tickCount) until end) {
                val content = text.substring(i + tickCount, closeIdx).trim()
                builder.withStyle(
                    SpanStyle(
                        fontFamily = FontFamily.Monospace,
                        fontSize = 14.5.sp,
                        color = accentColor,
                        background = Color(0x1EFFFFFF),
                    )
                ) {
                    append(content)
                }
                i = closeIdx + tickCount
                continue
            }
        }

        // Bold + italic (***...***)
        if (c == '*' && i + 2 < end && text[i + 1] == '*' && text[i + 2] == '*') {
            val closeIdx = findClosingMarker(text, "***", i + 3, end)
            if (closeIdx != -1) {
                builder.withStyle(
                    SpanStyle(
                        fontWeight = FontWeight.SemiBold,
                        fontStyle = FontStyle.Italic,
                        color = OryonColors.Primary,
                    )
                ) {
                    appendMarkdownInline(builder, text, i + 3, closeIdx, accentColor)
                }
                i = closeIdx + 3
                continue
            }
        }

        // Bold (**...** or __...__)
        if ((c == '*' && i + 1 < end && text[i + 1] == '*') ||
            (c == '_' && i + 1 < end && text[i + 1] == '_' && isDelimiterBoundary(text, i, true))
        ) {
            val marker = if (c == '*') "**" else "__"
            val closeIdx = findClosingMarker(text, marker, i + 2, end)
            if (closeIdx != -1 && (c == '*' || isDelimiterBoundary(text, closeIdx + 1, false))) {
                builder.withStyle(
                    SpanStyle(
                        fontWeight = FontWeight.SemiBold,
                        color = OryonColors.Primary,
                    )
                ) {
                    appendMarkdownInline(builder, text, i + 2, closeIdx, accentColor)
                }
                i = closeIdx + 2
                continue
            }
        }

        // Italic (*...* or _..._)
        if (c == '*' && i + 1 < end && !text[i + 1].isWhitespace()) {
            val closeIdx = findSingleAsteriskClose(text, i + 1, end)
            if (closeIdx != -1) {
                builder.withStyle(SpanStyle(fontStyle = FontStyle.Italic)) {
                    appendMarkdownInline(builder, text, i + 1, closeIdx, accentColor)
                }
                i = closeIdx + 1
                continue
            }
        }
        if (c == '_' && i + 1 < end && !text[i + 1].isWhitespace() && isDelimiterBoundary(text, i, true)) {
            val closeIdx = findSingleUnderscoreClose(text, i + 1, end)
            if (closeIdx != -1) {
                builder.withStyle(SpanStyle(fontStyle = FontStyle.Italic)) {
                    appendMarkdownInline(builder, text, i + 1, closeIdx, accentColor)
                }
                i = closeIdx + 1
                continue
            }
        }

        builder.append(c)
        i++
    }
}

private fun isDelimiterBoundary(text: String, index: Int, isOpen: Boolean): Boolean {
    return if (isOpen) {
        index == 0 || !text[index - 1].isLetterOrDigit()
    } else {
        index + 1 >= text.length || !text[index + 1].isLetterOrDigit()
    }
}

private fun findClosingMarker(text: String, marker: String, from: Int, end: Int): Int {
    var pos = from
    while (pos <= end - marker.length) {
        val found = text.indexOf(marker, pos)
        if (found == -1 || found + marker.length > end) return -1
        if (found > from && !text[found - 1].isWhitespace()) {
            return found
        }
        pos = found + 1
    }
    return -1
}

private fun findSingleAsteriskClose(text: String, from: Int, end: Int): Int {
    var pos = from
    while (pos < end) {
        val ch = text[pos]
        if (ch == '*' && !text[pos - 1].isWhitespace()) {
            val prevStar = pos > 0 && text[pos - 1] == '*'
            val nextStar = pos + 1 < end && text[pos + 1] == '*'
            if (!prevStar && !nextStar) return pos
        }
        pos++
    }
    return -1
}

private fun findSingleUnderscoreClose(text: String, from: Int, end: Int): Int {
    var pos = from
    while (pos < end) {
        if (text[pos] == '_' && !text[pos - 1].isWhitespace() && isDelimiterBoundary(text, pos, false)) {
            return pos
        }
        pos++
    }
    return -1
}
