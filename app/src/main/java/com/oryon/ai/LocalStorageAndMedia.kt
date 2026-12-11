package com.oryon.ai

import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.StatFs
import android.provider.OpenableColumns
import com.oryon.ai.ui.components.AttachmentKind
import com.oryon.ai.ui.components.OryonAttachment
import com.oryon.ai.ui.sheets.DeviceTelemetrySnapshot
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.Locale
import java.util.UUID

internal data class SelectedModelMeta(
    val displayName: String,
    val sizeBytes: Long,
)

private const val MAX_MODEL_FILE_BYTES = 10L * 1024L * 1024L * 1024L
private const val MAX_ATTACHMENT_CHARS = 16 * 1024
private const val MAX_IMAGE_DIM_PX = 1024
private const val MAX_MEDIA_CACHE_FILES = 12
private const val MAX_MEDIA_AGE_MS = 24L * 60L * 60L * 1000L

internal val IMPORTED_MODEL_FILES = listOf(
    "imported_model.litertlm" to "imported_litertlm.meta",
    "imported_model.gguf" to "imported_gguf.meta",
    "imported_model.bin" to "imported_bin.meta",
)

internal fun formatBytesCompact(bytes: Long): String {
    val gb = bytes / (1024.0 * 1024.0 * 1024.0)
    return if (gb >= 0.1) {
        "%.2f GB".format(Locale.US, gb)
    } else {
        val mb = bytes / (1024.0 * 1024.0)
        "%.1f MB".format(Locale.US, mb.coerceAtLeast(0.1))
    }
}

internal fun queryDeviceTelemetry(context: Context): DeviceTelemetrySnapshot {
    val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
    val memInfo = ActivityManager.MemoryInfo()
    am?.getMemoryInfo(memInfo)
    val totalGb = (memInfo.totalMem / (1024.0 * 1024.0 * 1024.0)).toFloat().coerceAtLeast(1f)
    val availGb = (memInfo.availMem / (1024.0 * 1024.0 * 1024.0)).toFloat()
    val usedGb = (totalGb - availGb).coerceIn(0.4f, totalGb)

    val stat = runCatching { StatFs(context.filesDir.absolutePath) }.getOrNull()
    val freeStorageGb = if (stat != null) {
        (stat.availableBytes / (1024.0 * 1024.0 * 1024.0)).toFloat()
    } else {
        0f
    }
    return DeviceTelemetrySnapshot(
        usedRamGb = usedGb,
        totalRamGb = totalGb,
        freeStorageGb = freeStorageGb,
    )
}

internal fun querySelectedModelMeta(context: Context, uri: Uri): SelectedModelMeta {
    var displayName: String? = null
    var sizeBytes = -1L

    context.contentResolver.query(
        uri,
        arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE),
        null,
        null,
        null,
    )?.use { cursor ->
        if (cursor.moveToFirst()) {
            val nameIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (nameIdx >= 0 && !cursor.isNull(nameIdx)) {
                displayName = cursor.getString(nameIdx)
            }
            val sizeIdx = cursor.getColumnIndex(OpenableColumns.SIZE)
            if (sizeIdx >= 0 && !cursor.isNull(sizeIdx)) {
                sizeBytes = cursor.getLong(sizeIdx)
            }
        }
    }

    if (sizeBytes < 0L) {
        sizeBytes = runCatching {
            context.contentResolver.openAssetFileDescriptor(uri, "r")?.use { it.length } ?: -1L
        }.getOrDefault(-1L)
    }

    val resolvedName = displayName?.takeIf { it.isNotBlank() }
        ?: uri.lastPathSegment?.substringAfterLast('/')?.takeIf { it.isNotBlank() }
        ?: "imported_model"
    return SelectedModelMeta(displayName = resolvedName, sizeBytes = sizeBytes)
}

internal fun readTextAttachment(context: Context, uri: Uri): OryonAttachment {
    val meta = querySelectedModelMeta(context, uri)
    val text = context.contentResolver.openInputStream(uri)?.bufferedReader()?.use { reader ->
        val buf = CharArray(MAX_ATTACHMENT_CHARS)
        val n = reader.read(buf)
        if (n > 0) String(buf, 0, n) else ""
    } ?: error("Cannot read selected file")
    if (text.isBlank()) error("Selected file is empty")
    val kb = ((meta.sizeBytes.takeIf { it > 0 } ?: text.length.toLong()) / 1024.0).coerceAtLeast(0.1)
    return OryonAttachment(
        kind = AttachmentKind.DOCUMENT,
        fileName = meta.displayName,
        sizeLabel = "%.1f KB".format(Locale.US, kb),
        content = text.trim(),
    )
}

internal fun readDocumentPackBytes(
    context: Context,
    uri: Uri,
    maxBytes: Int = 8 * 1024 * 1024,
): Pair<String, ByteArray> {
    val meta = querySelectedModelMeta(context, uri)
    val bytes = context.contentResolver.openInputStream(uri)?.use { input ->
        val out = java.io.ByteArrayOutputStream()
        val buf = ByteArray(8192)
        var total = 0
        while (total < maxBytes) {
            val read = input.read(buf, 0, minOf(buf.size, maxBytes - total))
            if (read <= 0) break
            out.write(buf, 0, read)
            total += read
        }
        out.toByteArray()
    } ?: error("Cannot open selected document")
    if (bytes.isEmpty()) error("Selected document is empty")
    return meta.displayName to bytes
}

internal fun prepareImageAttachmentFromUri(
    context: Context,
    uri: Uri,
    fallbackName: String = "photo.jpg",
): OryonAttachment {
    pruneChatMediaCache(context)
    val meta = querySelectedModelMeta(context, uri)
    val displayName = meta.displayName.takeIf { it.isNotBlank() && it != "imported_model" } ?: fallbackName
    val mediaDir = File(context.cacheDir, "chat_media").apply { mkdirs() }
    val dstFile = File(mediaDir, "img_${UUID.randomUUID().toString().take(8)}.jpg")

    val source = ImageDecoder.createSource(context.contentResolver, uri)
    val decoded = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
        val srcW = info.size.width
        val srcH = info.size.height
        val maxSide = maxOf(srcW, srcH)
        if (maxSide > MAX_IMAGE_DIM_PX && maxSide > 0) {
            val scale = MAX_IMAGE_DIM_PX.toFloat() / maxSide.toFloat()
            decoder.setTargetSize(
                (srcW * scale).toInt().coerceAtLeast(1),
                (srcH * scale).toInt().coerceAtLeast(1),
            )
        }
        decoder.isMutableRequired = false
    }
    val outW = decoded.width
    val outH = decoded.height
    try {
        FileOutputStream(dstFile).use { fos ->
            if (!decoded.compress(Bitmap.CompressFormat.JPEG, 90, fos)) {
                error("Failed to encode image attachment")
            }
            fos.flush()
        }
    } finally {
        if (!decoded.isRecycled) {
            decoded.recycle()
        }
    }
    return OryonAttachment(
        kind = AttachmentKind.IMAGE,
        fileName = displayName,
        sizeLabel = "${formatBytesCompact(dstFile.length())} · ${outW}×${outH}",
        localFilePath = dstFile.absolutePath,
    )
}

internal fun createCameraCaptureFile(context: Context): File {
    pruneChatMediaCache(context)
    val sharedMediaDir = File(context.cacheDir, "shared_media").apply { mkdirs() }
    return File(sharedMediaDir, "cam_raw_${UUID.randomUUID().toString().take(8)}.jpg")
}

internal fun pruneChatMediaCache(context: Context, clearAll: Boolean = false) {
    val chatMediaDir = File(context.cacheDir, "chat_media")
    val sharedMediaDir = File(context.cacheDir, "shared_media")
    val dirs = listOf(chatMediaDir, sharedMediaDir).filter { it.exists() }
    if (dirs.isEmpty()) return
    if (clearAll) {
        dirs.forEach { dir -> dir.listFiles()?.forEach { it.delete() } }
        return
    }
    val now = System.currentTimeMillis()
    val files = dirs.flatMap { it.listFiles()?.toList().orEmpty() }
    val survivors = files.filter { file ->
        val tooOld = now - file.lastModified() > MAX_MEDIA_AGE_MS
        val isRawTemp = file.name.startsWith("cam_raw_") && now - file.lastModified() > 5 * 60_000L
        if (tooOld || isRawTemp) {
            file.delete()
            false
        } else {
            true
        }
    }
    if (survivors.size > MAX_MEDIA_CACHE_FILES) {
        survivors.sortedBy { it.lastModified() }
            .take(survivors.size - MAX_MEDIA_CACHE_FILES)
            .forEach { it.delete() }
    }
}

private const val MAX_INACTIVE_MODELS_TO_KEEP = 1
private const val MODEL_COPY_HEADROOM_BYTES = 512L * 1024L * 1024L
private const val MIN_UFS_HEADROOM_BYTES = 4L * 1024L * 1024L * 1024L

/**
 * LRU-prunes cached external model files in [Context.getFilesDir] whenever another
 * model is selected or when reclaiming UFS storage before copying.
 */
internal fun pruneInactiveModelFiles(
    context: Context,
    keepTargetName: String,
    requiredBytes: Long = 0L,
) {
    // Remove orphaned partial transfers immediately.
    IMPORTED_MODEL_FILES.forEach { (fileName, _) ->
        File(context.filesDir, "$fileName.part").delete()
    }

    val inactiveEntries = IMPORTED_MODEL_FILES
        .filter { (fileName, _) -> fileName != keepTargetName }
        .mapNotNull { (fileName, metaName) ->
            val modelFile = File(context.filesDir, fileName)
            val metaFile = File(context.filesDir, metaName)
            if (modelFile.exists() || metaFile.exists()) {
                val lastUsed = maxOf(
                    metaFile.takeIf { it.exists() }?.lastModified() ?: 0L,
                    modelFile.takeIf { it.exists() }?.lastModified() ?: 0L,
                )
                Triple(modelFile, metaFile, lastUsed)
            } else {
                null
            }
        }
        .sortedBy { it.third } // Least-recently used first

    var remainingCount = inactiveEntries.size
    for ((modelFile, metaFile, _) in inactiveEntries) {
        val usable = context.filesDir.usableSpace
        val needSpace = requiredBytes > 0L && usable < requiredBytes + MIN_UFS_HEADROOM_BYTES
        val overCount = remainingCount > MAX_INACTIVE_MODELS_TO_KEEP
        val lowFreeSpace = usable < MIN_UFS_HEADROOM_BYTES
        if (overCount || needSpace || lowFreeSpace) {
            modelFile.delete()
            metaFile.delete()
            remainingCount--
        }
    }
}

internal fun cacheUriToFile(
    context: Context,
    uri: Uri,
    meta: SelectedModelMeta,
    targetFileName: String,
    metaFileName: String,
): File {
    if (meta.sizeBytes == 0L) {
        throw IllegalStateException("Selected model '${meta.displayName}' is empty (0 bytes).")
    }
    if (meta.sizeBytes > MAX_MODEL_FILE_BYTES) {
        throw IllegalStateException("Model exceeds 10 GiB safety limit (${meta.sizeBytes} bytes).")
    }
    val dst = File(context.filesDir, targetFileName)
    val metaFile = File(context.filesDir, metaFileName)
    val expectedSignature = "${uri}|${meta.displayName}|${meta.sizeBytes}"

    val cacheMatches = dst.exists() &&
        meta.sizeBytes > 0L &&
        dst.length() == meta.sizeBytes &&
        metaFile.exists() &&
        runCatching { metaFile.readText() == expectedSignature }.getOrDefault(false)

    if (cacheMatches) {
        val now = System.currentTimeMillis()
        dst.setLastModified(now)
        metaFile.setLastModified(now)
        return dst
    }

    pruneInactiveModelFiles(
        context = context,
        keepTargetName = targetFileName,
        requiredBytes = (meta.sizeBytes.coerceAtLeast(0L)) + MODEL_COPY_HEADROOM_BYTES,
    )

    val availableUfsBytes = runCatching { StatFs(context.filesDir.absolutePath).availableBytes }
        .getOrElse { context.filesDir.usableSpace }
    val existingReplaceBytes = if (dst.exists()) dst.length() else 0L
    val requiredWithHeadroom = if (meta.sizeBytes > 0L) {
        meta.sizeBytes + MODEL_COPY_HEADROOM_BYTES
    } else {
        MODEL_COPY_HEADROOM_BYTES
    }
    if (availableUfsBytes + existingReplaceBytes < requiredWithHeadroom) {
        throw IllegalStateException(
            "Insufficient UFS storage for ${meta.displayName} " +
                "(${formatBytesCompact(availableUfsBytes)} free, need ${formatBytesCompact(requiredWithHeadroom)} including 512 MB headroom)."
        )
    }

    val partFile = File(context.filesDir, "$targetFileName.part")
    try {
        var totalCopied = 0L
        val buf = ByteArray(64 * 1024)
        val inputStream = runCatching { context.contentResolver.openInputStream(uri) }.getOrElse { err ->
            throw IllegalStateException("Unable to open ${meta.displayName}: ${err.message ?: "permission denied"}")
        } ?: throw IllegalStateException("Unable to open selected model stream for ${meta.displayName}")

        inputStream.use { input ->
            FileOutputStream(partFile).use { output ->
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    totalCopied += n
                    if (totalCopied > MAX_MODEL_FILE_BYTES) {
                        throw IllegalStateException("Model stream exceeded 10 GiB limit")
                    }
                    if (meta.sizeBytes > 0L && totalCopied > meta.sizeBytes) {
                        throw IllegalStateException("Model stream exceeded advertised size (${meta.sizeBytes} bytes)")
                    }
                    output.write(buf, 0, n)
                }
                output.flush()
                output.fd.sync()
            }
        }

        if (totalCopied <= 0L) {
            throw IllegalStateException("Selected model '${meta.displayName}' is empty (0 bytes read).")
        }
        if (meta.sizeBytes > 0L && totalCopied != meta.sizeBytes) {
            throw IllegalStateException("Truncated model copy ($totalCopied of ${meta.sizeBytes} bytes)")
        }

        val moved = runCatching {
            Files.move(
                partFile.toPath(),
                dst.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE,
            )
            true
        }.recoverCatching {
            Files.move(
                partFile.toPath(),
                dst.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
            )
            true
        }.getOrDefault(false)
        if (!moved && !partFile.renameTo(dst)) {
            if (dst.exists()) dst.delete()
            partFile.copyTo(dst, overwrite = true)
        }
        metaFile.writeText(expectedSignature)
    } catch (e: IOException) {
        throw IllegalStateException(
            "Storage error caching ${meta.displayName}: ${e.message ?: "read/write interrupted"}",
            e,
        )
    } finally {
        if (partFile.exists()) {
            partFile.delete()
        }
    }
    return dst
}

internal fun copyAssetToFiles(context: Context, name: String): File {
    val outFile = File(context.filesDir, name)
    val partFile = File(context.filesDir, "$name.part")
    val expectedSize = runCatching {
        context.assets.openFd(name).use { it.length }
    }.getOrDefault(-1L)

    if (outFile.exists() && (expectedSize <= 0L || outFile.length() == expectedSize)) {
        return outFile
    }
    try {
        context.assets.open(name).use { input ->
            partFile.outputStream().use { output -> input.copyTo(output) }
        }
        if (expectedSize > 0L && partFile.length() != expectedSize) {
            error("Bundled asset $name copy size mismatch")
        }
        if (outFile.exists()) {
            outFile.delete()
        }
        if (!partFile.renameTo(outFile)) {
            partFile.copyTo(outFile, overwrite = true)
        }
    } finally {
        if (partFile.exists()) {
            partFile.delete()
        }
    }
    return outFile
}
