package com.oryon.ai.models

import java.io.File
import java.net.URI
import java.net.URLDecoder
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.Locale

enum class ModelPackageFormat {
    LITERT_LM,
    GGUF,
}

data class ValidatedModelImport(
    val downloadUrl: String,
    val host: String,
    val repoPath: String,
    val fileName: String,
    val format: ModelPackageFormat,
    val displayName: String,
    val expectedSha256: String?,
)

sealed class ModelImportParseResult {
    data class Valid(val spec: ValidatedModelImport) : ModelImportParseResult()
    data class Rejected(val reason: String) : ModelImportParseResult()
}

/**
 * Validates Hugging Face `.litertlm` / `.task` / `.gguf` model links and `oryon://import?...`
 * QR payloads using a strict host/scheme/extension allowlist before any user-confirmed download.
 */
object ModelUrlValidator {
    val ALLOWED_HOSTS = setOf(
        "huggingface.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs-us-1.huggingface.co",
        "cdn-lfs-eu-1.huggingface.co",
    )

    val ALLOWED_EXTENSIONS = setOf(".litertlm", ".task", ".gguf")

    private const val MAX_INPUT_CHARS = 2048
    private val SHA256_REGEX = Regex("^[0-9a-fA-F]{64}$")
    private val BLOB_PATH_REGEX = Regex("^/([^/]+/[^/]+)/blob/(.+)$")
    private val RESOLVE_PATH_REGEX = Regex("^/([^/]+/[^/]+)/resolve/(.+)$")

    fun parseAndValidate(rawInput: String): ModelImportParseResult {
        val trimmed = rawInput.trim()
        if (trimmed.isEmpty()) {
            return ModelImportParseResult.Rejected("Model URL or QR payload is blank.")
        }
        if (trimmed.length > MAX_INPUT_CHARS) {
            return ModelImportParseResult.Rejected("Input exceeds $MAX_INPUT_CHARS character limit.")
        }
        if (containsUnsafeCharacters(trimmed)) {
            return ModelImportParseResult.Rejected("Rejected unsafe path or control characters in input.")
        }

        val targetUrl: String
        var expectedSha256: String? = null
        var customName: String? = null

        if (trimmed.startsWith("oryon://", ignoreCase = true)) {
            val qrUri = runCatching { URI(trimmed) }.getOrNull()
                ?: return ModelImportParseResult.Rejected("Malformed oryon:// QR payload.")
            if (!qrUri.rawUserInfo.isNullOrEmpty() || !qrUri.userInfo.isNullOrEmpty()) {
                return ModelImportParseResult.Rejected("Embedded credentials are not permitted in QR payloads.")
            }
            if (!qrUri.host.equals("import", ignoreCase = true)) {
                return ModelImportParseResult.Rejected("Unsupported QR action host '${qrUri.host ?: ""}'. Expected 'import'.")
            }
            val params = parseQueryParams(qrUri.rawQuery.orEmpty())
                ?: return ModelImportParseResult.Rejected("Malformed UTF-8 query encoding in QR payload.")
            val urlParam = params["url"]?.trim().orEmpty()
            if (urlParam.isEmpty()) {
                return ModelImportParseResult.Rejected("QR payload is missing the required 'url' parameter.")
            }
            val shaParam = params["sha256"]?.trim()
            if (!shaParam.isNullOrEmpty()) {
                if (!SHA256_REGEX.matches(shaParam)) {
                    return ModelImportParseResult.Rejected("Invalid sha256 digest in QR payload (expected 64 hex chars).")
                }
                expectedSha256 = shaParam.lowercase(Locale.ROOT)
            }
            customName = params["name"]?.trim()?.ifBlank { null }
            targetUrl = urlParam
        } else {
            targetUrl = trimmed
        }

        if (targetUrl.length > MAX_INPUT_CHARS) {
            return ModelImportParseResult.Rejected("Target URL exceeds $MAX_INPUT_CHARS character limit.")
        }
        if (containsUnsafeCharacters(targetUrl)) {
            return ModelImportParseResult.Rejected("Rejected unsafe characters or path traversal in target URL.")
        }

        val uri = runCatching { URI(targetUrl) }.getOrNull()
            ?: return ModelImportParseResult.Rejected("Malformed model download URL.")

        val scheme = uri.scheme?.lowercase(Locale.ROOT).orEmpty()
        if (scheme != "https") {
            return ModelImportParseResult.Rejected("Only HTTPS URLs are allowed (got '${uri.scheme ?: "none"}').")
        }
        if (!uri.rawUserInfo.isNullOrEmpty() || !uri.userInfo.isNullOrEmpty()) {
            return ModelImportParseResult.Rejected("URLs with embedded userinfo (user:pass@host) are rejected.")
        }
        if (uri.port != -1 && uri.port != 443) {
            return ModelImportParseResult.Rejected("Non-default TCP port (${uri.port}) is rejected.")
        }

        val host = uri.host?.lowercase(Locale.ROOT)?.trimEnd('.').orEmpty()
        if (host.isEmpty() || host !in ALLOWED_HOSTS) {
            return ModelImportParseResult.Rejected(
                "Untrusted host '${host.ifEmpty { "missing" }}'. Allowed: ${ALLOWED_HOSTS.joinToString(", ")}.",
            )
        }

        val rawPath = uri.rawPath.orEmpty()
        val decodedPath = uri.path.orEmpty()
        if (rawPath.isEmpty() || decodedPath.isEmpty()) {
            return ModelImportParseResult.Rejected("Model URL is missing a file path.")
        }
        if (hasPathTraversal(rawPath) || hasPathTraversal(decodedPath)) {
            return ModelImportParseResult.Rejected("Path traversal sequence detected in URL path.")
        }

        val (_, repoPath) = normalizeHfPath(host, decodedPath)
        val (normalizedRawPath, _) = normalizeHfPath(host, rawPath)
        val fileName = decodedPath.substringAfterLast('/')
        if (fileName.isBlank()) {
            return ModelImportParseResult.Rejected("Model URL must point to a file, not a directory.")
        }

        val lowerFileName = fileName.lowercase(Locale.ROOT)
        val matchedExt = ALLOWED_EXTENSIONS.firstOrNull { lowerFileName.endsWith(it) }
            ?: return ModelImportParseResult.Rejected(
                "Disallowed file extension for '$fileName'. Allowed: ${ALLOWED_EXTENSIONS.joinToString(", ")}.",
            )

        val format = if (matchedExt == ".gguf") {
            ModelPackageFormat.GGUF
        } else {
            ModelPackageFormat.LITERT_LM
        }

        val querySuffix = uri.rawQuery?.takeIf { it.isNotEmpty() }?.let { "?$it" }.orEmpty()
        val finalUrl = "https://$host$normalizedRawPath$querySuffix"
        val displayName = customName?.take(80) ?: fileName.substringBeforeLast('.')

        return ModelImportParseResult.Valid(
            ValidatedModelImport(
                downloadUrl = finalUrl,
                host = host,
                repoPath = repoPath,
                fileName = fileName,
                format = format,
                displayName = displayName,
                expectedSha256 = expectedSha256,
            ),
        )
    }

    fun verifyFileSha256(file: File, expectedHex: String): Boolean {
        val cleanHex = expectedHex.trim()
        if (!SHA256_REGEX.matches(cleanHex) || !file.isFile) return false
        val expectedBytes = hexToBytes(cleanHex) ?: return false

        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(64 * 1024)
        file.inputStream().buffered().use { input ->
            while (true) {
                val read = input.read(buffer)
                if (read <= 0) break
                digest.update(buffer, 0, read)
            }
        }
        val actualBytes = digest.digest()
        return MessageDigest.isEqual(actualBytes, expectedBytes)
    }

    fun checkDeviceRamBudget(estimatedSizeMb: Long, totalRamMb: Long = 12_288L): String? {
        val budgetMb = (totalRamMb * 0.65).toLong()
        return if (estimatedSizeMb > budgetMb) {
            "Estimated size ($estimatedSizeMb MB) exceeds 65% RAM safety ceiling ($budgetMb MB of $totalRamMb MB)."
        } else {
            null
        }
    }

    private fun normalizeHfPath(host: String, rawPath: String): Pair<String, String> {
        if (host == "huggingface.co") {
            BLOB_PATH_REGEX.matchEntire(rawPath)?.let { match ->
                val repo = match.groupValues[1]
                val rest = match.groupValues[2]
                return "/$repo/resolve/$rest" to repo
            }
            RESOLVE_PATH_REGEX.matchEntire(rawPath)?.let { match ->
                return rawPath to match.groupValues[1]
            }
        }
        val fallbackRepo = rawPath.trimStart('/').substringBeforeLast('/', host)
        return rawPath to fallbackRepo
    }

    private fun containsUnsafeCharacters(value: String): Boolean =
        value.indexOf('\u0000') >= 0 ||
            value.indexOf('\\') >= 0 ||
            value.contains("%00", ignoreCase = true) ||
            value.contains("%5c", ignoreCase = true)

    private fun hasPathTraversal(path: String): Boolean {
        if (path.contains("..") || path.contains("%2e%2e", ignoreCase = true)) {
            return true
        }
        return path.split('/').any { segment ->
            segment == "." || segment == ".."
        }
    }

    private fun parseQueryParams(rawQuery: String): Map<String, String>? {
        if (rawQuery.isBlank()) return emptyMap()
        val result = LinkedHashMap<String, String>()
        val utf8 = StandardCharsets.UTF_8.name()
        for (pair in rawQuery.split('&')) {
            if (pair.isEmpty()) continue
            val idx = pair.indexOf('=')
            val rawKey = if (idx >= 0) pair.substring(0, idx) else pair
            val rawVal = if (idx >= 0) pair.substring(idx + 1) else ""
            val key = runCatching { URLDecoder.decode(rawKey, utf8) }.getOrNull() ?: return null
            val value = runCatching { URLDecoder.decode(rawVal, utf8) }.getOrNull() ?: return null
            result[key] = value
        }
        return result
    }

    private fun hexToBytes(hex: String): ByteArray? {
        if (hex.length % 2 != 0) return null
        val out = ByteArray(hex.length / 2)
        for (i in out.indices) {
            val hi = Character.digit(hex[i * 2], 16)
            val lo = Character.digit(hex[i * 2 + 1], 16)
            if (hi < 0 || lo < 0) return null
            out[i] = ((hi shl 4) or lo).toByte()
        }
        return out
    }
}
