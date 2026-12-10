package com.oryon.ai.memory

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONArray
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

interface MemoryCipher {
    fun encrypt(plaintext: ByteArray): ByteArray
    fun decrypt(ciphertext: ByteArray): ByteArray
}

class AndroidKeystoreMemoryCipher(
    private val keyAlias: String = "oryon_second_brain_aes256_gcm",
) : MemoryCipher {

    private fun getOrCreateKey(): SecretKey {
        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        val existing = ks.getKey(keyAlias, null) as? SecretKey
        if (existing != null) return existing

        val keyGen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        val spec = KeyGenParameterSpec.Builder(
            keyAlias,
            KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
        )
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256)
            .build()
        keyGen.init(spec)
        return keyGen.generateKey()
    }

    override fun encrypt(plaintext: ByteArray): ByteArray {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, getOrCreateKey())
        val iv = cipher.iv
        val encrypted = cipher.doFinal(plaintext)
        return ByteArray(1 + iv.size + encrypted.size).apply {
            this[0] = iv.size.toByte()
            System.arraycopy(iv, 0, this, 1, iv.size)
            System.arraycopy(encrypted, 0, this, 1 + iv.size, encrypted.size)
        }
    }

    override fun decrypt(ciphertext: ByteArray): ByteArray {
        require(ciphertext.size > 13) { "Corrupted encrypted memory payload" }
        val ivLen = ciphertext[0].toInt() and 0xFF
        require(ivLen == 12 && ciphertext.size > 1 + ivLen) { "Invalid GCM IV length" }
        val iv = ciphertext.copyOfRange(1, 1 + ivLen)
        val body = ciphertext.copyOfRange(1 + ivLen, ciphertext.size)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.DECRYPT_MODE, getOrCreateKey(), GCMParameterSpec(128, iv))
        return cipher.doFinal(body)
    }
}

/**
 * Mutex-serialized encrypted disk store for [MemoryEntry] items in `filesDir/oryon_second_brain.enc`.
 * Writes atomically via a temporary `.tmp` file with `fd.sync()` + `ATOMIC_MOVE` so encrypted
 * state never tears across crashes.
 */
class EncryptedMemoryStore(
    private val storageFile: File,
    private val cipher: MemoryCipher,
    private val maxEntries: Int = DEFAULT_MAX_ENTRIES,
) {
    private val storeMutex = Mutex()
    private val tempFile: File
        get() = File(storageFile.parentFile ?: File("."), "${storageFile.name}.tmp")

    suspend fun loadEntries(): List<MemoryEntry> = storeMutex.withLock {
        withContext(Dispatchers.IO) {
            if (!storageFile.exists()) return@withContext emptyList()
            val ciphertext = runCatching { storageFile.readBytes() }.getOrNull() ?: return@withContext emptyList()
            if (ciphertext.isEmpty()) return@withContext emptyList()
            val rawJson = runCatching {
                cipher.decrypt(ciphertext).toString(Charsets.UTF_8)
            }.getOrNull() ?: return@withContext emptyList()
            parseEntriesJson(rawJson)
        }
    }

    suspend fun saveEntries(entries: List<MemoryEntry>) {
        storeMutex.withLock {
            withContext(Dispatchers.IO) {
                val tmp = tempFile
                if (entries.isEmpty()) {
                    tmp.delete()
                    storageFile.delete()
                    return@withContext
                }
                storageFile.parentFile?.mkdirs()
                val plaintext = serializeEntriesJson(entries, maxEntries).toByteArray(Charsets.UTF_8)
                val encrypted = cipher.encrypt(plaintext)
                try {
                    FileOutputStream(tmp).use { fos ->
                        fos.write(encrypted)
                        fos.flush()
                        fos.fd.sync()
                    }
                    val moved = runCatching {
                        Files.move(
                            tmp.toPath(),
                            storageFile.toPath(),
                            StandardCopyOption.REPLACE_EXISTING,
                            StandardCopyOption.ATOMIC_MOVE,
                        )
                        true
                    }.recoverCatching {
                        Files.move(
                            tmp.toPath(),
                            storageFile.toPath(),
                            StandardCopyOption.REPLACE_EXISTING,
                        )
                        true
                    }.getOrDefault(false)
                    if (!moved && !tmp.renameTo(storageFile)) {
                        tmp.copyTo(storageFile, overwrite = true)
                    }
                } catch (_: Throwable) {
                    // Keep prior encrypted store intact if disk write fails.
                } finally {
                    if (tmp.exists()) {
                        tmp.delete()
                    }
                }
            }
        }
    }

    suspend fun clearAll() {
        storeMutex.withLock {
            withContext(Dispatchers.IO) {
                tempFile.delete()
                storageFile.delete()
            }
        }
    }

    companion object {
        const val DEFAULT_FILE_NAME = "oryon_second_brain.enc"
        const val DEFAULT_MAX_ENTRIES = 500

        fun forContext(context: Context): EncryptedMemoryStore = EncryptedMemoryStore(
            storageFile = File(context.applicationContext.filesDir, DEFAULT_FILE_NAME),
            cipher = AndroidKeystoreMemoryCipher(),
        )

        internal fun serializeEntriesJson(entries: List<MemoryEntry>, limit: Int = DEFAULT_MAX_ENTRIES): String {
            val arr = JSONArray()
            entries
                .sortedByDescending { it.timestampMs }
                .take(limit)
                .forEach { arr.put(it.toJson()) }
            return arr.toString()
        }

        internal fun parseEntriesJson(raw: String): List<MemoryEntry> {
            if (raw.isBlank()) return emptyList()
            val arr = runCatching { JSONArray(raw) }.getOrNull() ?: return emptyList()
            return buildList(arr.length()) {
                for (i in 0 until arr.length()) {
                    val obj = runCatching { arr.optJSONObject(i) }.getOrNull() ?: continue
                    runCatching { MemoryEntry.fromJson(obj) }.getOrNull()?.let { add(it) }
                }
            }.sortedByDescending { it.timestampMs }
        }
    }
}
