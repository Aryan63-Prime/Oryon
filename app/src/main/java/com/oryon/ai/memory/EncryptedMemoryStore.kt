package com.oryon.ai.memory

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import com.oryon.ai.crypto.OryonPqcEnvelopeCipher
import com.oryon.ai.crypto.OryonPqcVault
import com.oryon.ai.crypto.VaultLoadResult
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
    private val pqcCipher: OryonPqcEnvelopeCipher? = null,
) {
    private val storeMutex = Mutex()
    private val tempFile: File
        get() = File(storageFile.parentFile ?: File("."), "${storageFile.name}.tmp")

    suspend fun loadEntriesResult(): VaultLoadResult<List<MemoryEntry>> = storeMutex.withLock {
        withContext(Dispatchers.IO) {
            if (!storageFile.exists()) return@withContext VaultLoadResult.NotFound
            val raw = try {
                storageFile.readBytes()
            } catch (e: Throwable) {
                return@withContext VaultLoadResult.CorruptOrLocked("Unable to read Second Brain file", e)
            }
            if (raw.isEmpty()) return@withContext VaultLoadResult.NotFound
            val isPqc = OryonPqcEnvelopeCipher.isPqcEnvelope(raw)
            val decryptedBytes = try {
                when {
                    pqcCipher != null && isPqc -> pqcCipher.decrypt(raw, SECOND_BRAIN_DOMAIN)
                    isPqc -> return@withContext VaultLoadResult.CorruptOrLocked(
                        "Second Brain vault requires PQC cipher — preserving existing file",
                    )
                    else -> cipher.decrypt(raw)
                }
            } catch (e: Throwable) {
                return@withContext VaultLoadResult.CorruptOrLocked(
                    "Second Brain vault locked or corrupted — preserving existing file",
                    e,
                )
            }
            val migrated = pqcCipher != null && !isPqc
            return@withContext try {
                val parsed = parseEntriesJsonStrict(decryptedBytes.toString(Charsets.UTF_8))
                VaultLoadResult.Success(parsed, migratedFromLegacy = migrated)
            } catch (e: Throwable) {
                VaultLoadResult.CorruptOrLocked("Corrupt Second Brain JSON payload", e)
            }
        }
    }

    suspend fun loadEntries(): List<MemoryEntry> = when (val res = loadEntriesResult()) {
        is VaultLoadResult.Success -> res.value
        VaultLoadResult.NotFound, is VaultLoadResult.CorruptOrLocked -> emptyList()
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
                val encrypted = try {
                    pqcCipher?.encrypt(plaintext, SECOND_BRAIN_DOMAIN) ?: cipher.encrypt(plaintext)
                } catch (_: Throwable) {
                    // Keep prior encrypted store intact if encryption fails (e.g., Keystore locked).
                    return@withContext
                }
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
        const val SECOND_BRAIN_DOMAIN = "oryon:second_brain:v1"

        fun forContext(
            context: Context,
            pqcCipher: OryonPqcEnvelopeCipher? = OryonPqcVault.getCipher(context),
        ): EncryptedMemoryStore = EncryptedMemoryStore(
            storageFile = File(context.applicationContext.filesDir, DEFAULT_FILE_NAME),
            cipher = AndroidKeystoreMemoryCipher(),
            pqcCipher = pqcCipher,
        )

        internal fun serializeEntriesJson(entries: List<MemoryEntry>, limit: Int = DEFAULT_MAX_ENTRIES): String {
            val arr = JSONArray()
            entries
                .sortedByDescending { it.timestampMs }
                .take(limit)
                .forEach { arr.put(it.toJson()) }
            return arr.toString()
        }

        internal fun parseEntriesJsonStrict(raw: String): List<MemoryEntry> {
            if (raw.isBlank()) return emptyList()
            val arr = JSONArray(raw)
            return buildList(arr.length()) {
                for (i in 0 until arr.length()) {
                    val obj = arr.optJSONObject(i) ?: continue
                    MemoryEntry.fromJson(obj)?.let { add(it) }
                }
            }.sortedByDescending { it.timestampMs }
        }

        internal fun parseEntriesJson(raw: String): List<MemoryEntry> =
            runCatching { parseEntriesJsonStrict(raw) }.getOrDefault(emptyList())
    }
}
