package com.oryon.ai.memory

import java.io.ByteArrayOutputStream
import java.util.zip.Inflater

object DocumentTextExtractor {
    const val MAX_CHUNK_CHARS = 600
    const val OVERLAP_CHARS = 100
    const val MAX_CHUNKS_PER_PACK = 250

    fun extractText(fileName: String, bytes: ByteArray): String {
        if (bytes.isEmpty()) return ""
        val isPdf = fileName.endsWith(".pdf", ignoreCase = true) ||
            (bytes.size >= 4 && bytes[0] == '%'.code.toByte() && bytes[1] == 'P'.code.toByte() &&
                bytes[2] == 'D'.code.toByte() && bytes[3] == 'F'.code.toByte())
        return if (isPdf) extractLightweightPdfText(bytes) else bytes.toString(Charsets.UTF_8)
    }

    /**
     * Zero-dependency lightweight PDF text extractor supporting literal PDF strings
     * inside uncompressed and FlateDecode content streams.
     */
    internal fun extractLightweightPdfText(pdfBytes: ByteArray): String {
        val latin = String(pdfBytes, Charsets.ISO_8859_1)
        val out = StringBuilder()

        // 1. Collect direct text operators outside compressed streams
        extractPdfTextOperators(latin, out)

        // 2. Inflate FlateDecode streams and extract text operators
        var cursor = 0
        while (cursor < latin.length) {
            val streamIdx = latin.indexOf("stream", cursor)
            if (streamIdx < 0) break
            var dataStart = streamIdx + 6
            if (dataStart < latin.length && latin[dataStart] == '\r') dataStart++
            if (dataStart < latin.length && latin[dataStart] == '\n') dataStart++
            val endStreamIdx = latin.indexOf("endstream", dataStart)
            if (endStreamIdx < 0) break
            cursor = endStreamIdx + 9

            val headerWindow = latin.substring((streamIdx - 256).coerceAtLeast(0), streamIdx)
            if (headerWindow.contains("FlateDecode") && dataStart <= endStreamIdx) {
                val rawStream = pdfBytes.copyOfRange(dataStart, endStreamIdx)
                val inflated = tryInflate(rawStream)
                if (inflated != null) {
                    extractPdfTextOperators(String(inflated, Charsets.ISO_8859_1), out)
                }
            }
        }
        return out.toString()
            .replace(MULTI_SPACE_REGEX, " ")
            .replace(MULTI_NEWLINE_REGEX, "\n\n")
            .trim()
    }

    private fun tryInflate(compressed: ByteArray): ByteArray? {
        val inflater = Inflater()
        return try {
            inflater.setInput(compressed)
            val baos = ByteArrayOutputStream()
            val buf = ByteArray(4096)
            var total = 0
            while (!inflater.finished() && total < 2 * 1024 * 1024) {
                val count = inflater.inflate(buf)
                if (count <= 0) break
                baos.write(buf, 0, count)
                total += count
            }
            if (baos.size() > 0) baos.toByteArray() else null
        } catch (_: Throwable) {
            null
        } finally {
            inflater.end()
        }
    }

    private fun extractPdfTextOperators(streamText: String, out: StringBuilder) {
        var i = 0
        while (i < streamText.length) {
            if (streamText[i] == '(') {
                val sb = StringBuilder()
                i++
                var depth = 1
                while (i < streamText.length && depth > 0) {
                    val c = streamText[i]
                    if (c == '\\' && i + 1 < streamText.length) {
                        val next = streamText[i + 1]
                        when (next) {
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            '(', ')', '\\' -> sb.append(next)
                            else -> sb.append(next)
                        }
                        i += 2
                        continue
                    }
                    if (c == '(') {
                        depth++
                    } else if (c == ')') {
                        depth--
                        if (depth == 0) {
                            i++
                            break
                        }
                    }
                    sb.append(c)
                    i++
                }
                val token = sb.toString().trim()
                if (token.length >= 2 && token.any { it.isLetterOrDigit() }) {
                    out.append(token).append(' ')
                }
            } else {
                i++
            }
        }
    }

    fun chunkText(
        rawText: String,
        maxChunkChars: Int = MAX_CHUNK_CHARS,
        overlapChars: Int = OVERLAP_CHARS,
        maxChunks: Int = MAX_CHUNKS_PER_PACK,
    ): List<Pair<String, String>> {
        val normalized = rawText.replace("\r\n", "\n").trim()
        if (normalized.isEmpty()) return emptyList()

        val sections = mutableListOf<Pair<String, String>>()
        var currentHeading = "Section 1"
        val currentBuf = StringBuilder()
        var sectionNum = 1

        for (line in normalized.lines()) {
            val trimmed = line.trim()
            if (trimmed.startsWith("#")) {
                if (currentBuf.isNotBlank()) {
                    sections.add(currentHeading to currentBuf.toString().trim())
                    currentBuf.clear()
                }
                currentHeading = trimmed.trimStart('#').trim().ifBlank { "Section ${++sectionNum}" }
            } else {
                currentBuf.append(line).append('\n')
            }
        }
        if (currentBuf.isNotBlank()) {
            sections.add(currentHeading to currentBuf.toString().trim())
        }

        val chunks = mutableListOf<Pair<String, String>>()
        for ((heading, body) in sections) {
            if (chunks.size >= maxChunks) break
            var start = 0
            while (start < body.length && chunks.size < maxChunks) {
                var end = (start + maxChunkChars).coerceAtMost(body.length)
                if (end < body.length) {
                    val breakIdx = body.lastIndexOfAny(charArrayOf('\n', '.', '!', '?'), end)
                    if (breakIdx > start + maxChunkChars / 2) {
                        end = breakIdx + 1
                    }
                }
                val piece = body.substring(start, end).trim()
                if (piece.length >= 12) {
                    chunks.add(heading to piece)
                }
                if (end >= body.length) break
                start = (end - overlapChars).coerceAtLeast(start + 1)
            }
        }
        return chunks
    }

    private val MULTI_SPACE_REGEX = Regex("[ \\t]+")
    private val MULTI_NEWLINE_REGEX = Regex("\\n{3,}")
}
