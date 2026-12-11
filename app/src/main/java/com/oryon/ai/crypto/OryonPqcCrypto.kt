package com.oryon.ai.crypto

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.bouncycastle.crypto.digests.SHA3Digest
import org.bouncycastle.crypto.generators.HKDFBytesGenerator
import org.bouncycastle.crypto.generators.MLKEMKeyPairGenerator
import org.bouncycastle.crypto.kems.MLKEMExtractor
import org.bouncycastle.crypto.kems.MLKEMGenerator
import org.bouncycastle.crypto.params.HKDFParameters
import org.bouncycastle.crypto.params.MLKEMKeyGenerationParameters
import org.bouncycastle.crypto.params.MLKEMParameters
import org.bouncycastle.crypto.params.MLKEMPrivateKeyParameters
import org.bouncycastle.crypto.params.MLKEMPublicKeyParameters
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.KeyStore
import java.security.SecureRandom
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.SecretKeySpec

sealed class VaultLoadResult<out T> {
    data class Success<T>(val value: T, val migratedFromLegacy: Boolean = false) : VaultLoadResult<T>()
    data object NotFound : VaultLoadResult<Nothing>()
    data class CorruptOrLocked(val reason: String, val cause: Throwable? = null) : VaultLoadResult<Nothing>()
}

interface RootKeySealer {
    fun seal(plaintext: ByteArray, aad: ByteArray): ByteArray
    fun unseal(blob: ByteArray, aad: ByteArray): ByteArray
}

internal object PqcStorageHelpers {
    private const val SEALED_IV_LEN = 12
    private const val GCM_TAG_BITS = 128

    fun sealWithSecretKey(key: SecretKey, plaintext: ByteArray, aad: ByteArray, explicitIv: ByteArray? = null): ByteArray {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        if (explicitIv != null) {
            require(explicitIv.size == SEALED_IV_LEN) { "Unexpected GCM IV length: ${explicitIv.size}" }
            cipher.init(Cipher.ENCRYPT_MODE, key, GCMParameterSpec(GCM_TAG_BITS, explicitIv))
        } else {
            cipher.init(Cipher.ENCRYPT_MODE, key)
        }
        cipher.updateAAD(aad)
        val iv = cipher.iv
        require(iv.size == SEALED_IV_LEN) { "Unexpected GCM IV length: ${iv.size}" }
        val ct = cipher.doFinal(plaintext)
        return ByteBuffer.allocate(1 + iv.size + ct.size)
            .put(iv.size.toByte())
            .put(iv)
            .put(ct)
            .array()
    }

    fun unsealWithSecretKey(key: SecretKey, blob: ByteArray, aad: ByteArray): ByteArray {
        require(blob.size > 1 + SEALED_IV_LEN + 16) { "Sealed key blob too short" }
        val ivLen = blob[0].toInt() and 0xFF
        require(ivLen == SEALED_IV_LEN && blob.size > 1 + ivLen + 16) { "Invalid sealed key IV length" }
        val iv = blob.copyOfRange(1, 1 + ivLen)
        val ct = blob.copyOfRange(1 + ivLen, blob.size)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(GCM_TAG_BITS, iv))
        cipher.updateAAD(aad)
        return cipher.doFinal(ct)
    }

    fun writeAtomicDurable(target: File, bytes: ByteArray) {
        target.parentFile?.mkdirs()
        val tmp = File(target.parentFile ?: File("."), "${target.name}.tmp.${System.nanoTime()}")
        try {
            FileOutputStream(tmp).use { fos ->
                fos.write(bytes)
                fos.flush()
                runCatching { fos.fd.sync() }
            }
            val moved = runCatching {
                Files.move(
                    tmp.toPath(),
                    target.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE,
                )
                true
            }.recoverCatching {
                Files.move(
                    tmp.toPath(),
                    target.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                )
                true
            }.getOrDefault(false)
            if (!moved && !tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
            }
        } finally {
            if (tmp.exists()) {
                tmp.delete()
            }
        }
    }
}

class AndroidKeystoreRootSealer(
    private val keyAlias: String = "oryon_pqc_root_kek_v1",
) : RootKeySealer {

    private fun getOrCreateKey(): SecretKey {
        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (ks.getKey(keyAlias, null) as? SecretKey)?.let { return it }
        val keyGen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        val spec = KeyGenParameterSpec.Builder(
            keyAlias,
            KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
        )
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256)
            .setRandomizedEncryptionRequired(true)
            .build()
        keyGen.init(spec)
        return keyGen.generateKey()
    }

    override fun seal(plaintext: ByteArray, aad: ByteArray): ByteArray =
        PqcStorageHelpers.sealWithSecretKey(getOrCreateKey(), plaintext, aad)

    override fun unseal(blob: ByteArray, aad: ByteArray): ByteArray =
        PqcStorageHelpers.unsealWithSecretKey(getOrCreateKey(), blob, aad)
}

/**
 * Software AES-256-GCM [RootKeySealer] for JVM unit tests only (never used in production Android builds).
 */
class InMemoryTestRootSealer(
    rawKey32: ByteArray = ByteArray(32).also { SecureRandom().nextBytes(it) },
) : RootKeySealer {
    private val key = SecretKeySpec(rawKey32.copyOf(32), "AES")
    private val rng = SecureRandom()

    override fun seal(plaintext: ByteArray, aad: ByteArray): ByteArray {
        val iv = ByteArray(12).also { rng.nextBytes(it) }
        return PqcStorageHelpers.sealWithSecretKey(key, plaintext, aad, explicitIv = iv)
    }

    override fun unseal(blob: ByteArray, aad: ByteArray): ByteArray =
        PqcStorageHelpers.unsealWithSecretKey(key, blob, aad)
}

class OryonPqcKeyManager(
    private val identityFile: File,
    private val rootSealer: RootKeySealer,
    private val secureRandom: SecureRandom = SecureRandom(),
) {
    companion object {
        private val IDENTITY_MAGIC = "ORYONID1".toByteArray(Charsets.US_ASCII)
        private val IDENTITY_AAD = "oryon:pqc:mlkem768:identity:v1".toByteArray(Charsets.UTF_8)
        const val SUITE_NAME = "ML-KEM-768+HKDF-SHA3-256+AES-256-GCM"
    }

    private val lock = Any()

    @Volatile
    private var cachedPublicKey: MLKEMPublicKeyParameters? = null

    @Volatile
    private var cachedPrivateKey: MLKEMPrivateKeyParameters? = null

    private fun ensureLoadedLocked() {
        if (cachedPublicKey != null && cachedPrivateKey != null) return
        if (identityFile.exists()) {
            // Fail closed: NEVER regenerate and overwrite an existing identity file if Keystore is locked.
            val raw = identityFile.readBytes()
            require(raw.size > IDENTITY_MAGIC.size + 8) { "Corrupt PQC identity file" }
            val magic = raw.copyOfRange(0, IDENTITY_MAGIC.size)
            require(magic.contentEquals(IDENTITY_MAGIC)) { "Invalid PQC identity magic" }
            DataInputStream(raw.inputStream(IDENTITY_MAGIC.size, raw.size - IDENTITY_MAGIC.size)).use { dis ->
                val ekLen = dis.readInt()
                require(ekLen in 64..4096) { "Invalid ML-KEM public key length: $ekLen" }
                val ekBytes = ByteArray(ekLen).also { dis.readFully(it) }
                val sealedDkLen = dis.readInt()
                require(sealedDkLen in 64..8192) { "Invalid sealed ML-KEM private key length: $sealedDkLen" }
                val sealedDk = ByteArray(sealedDkLen).also { dis.readFully(it) }
                val dkBytes = rootSealer.unseal(sealedDk, IDENTITY_AAD)
                try {
                    cachedPublicKey = MLKEMPublicKeyParameters(MLKEMParameters.ml_kem_768, ekBytes)
                    cachedPrivateKey = MLKEMPrivateKeyParameters(MLKEMParameters.ml_kem_768, dkBytes)
                } finally {
                    dkBytes.fill(0)
                }
            }
            return
        }

        val kpg = MLKEMKeyPairGenerator()
        kpg.init(MLKEMKeyGenerationParameters(secureRandom, MLKEMParameters.ml_kem_768))
        val kp = kpg.generateKeyPair()
        val pub = kp.public as MLKEMPublicKeyParameters
        val priv = kp.private as MLKEMPrivateKeyParameters
        val ekBytes = pub.encoded
        val dkBytes = priv.encoded
        try {
            val sealedDk = rootSealer.seal(dkBytes, IDENTITY_AAD)
            val baos = ByteArrayOutputStream()
            baos.write(IDENTITY_MAGIC)
            DataOutputStream(baos).use { dos ->
                dos.writeInt(ekBytes.size)
                dos.write(ekBytes)
                dos.writeInt(sealedDk.size)
                dos.write(sealedDk)
            }
            PqcStorageHelpers.writeAtomicDurable(identityFile, baos.toByteArray())
            cachedPublicKey = pub
            cachedPrivateKey = priv
        } finally {
            dkBytes.fill(0)
        }
    }

    fun publicKey(): MLKEMPublicKeyParameters = synchronized(lock) {
        ensureLoadedLocked()
        requireNotNull(cachedPublicKey)
    }

    fun publicKeyBytes(): ByteArray = publicKey().encoded

    fun decapsulate(kemCiphertext: ByteArray): ByteArray = synchronized(lock) {
        ensureLoadedLocked()
        val priv = requireNotNull(cachedPrivateKey)
        val extractor = MLKEMExtractor(priv)
        extractor.extractSecret(kemCiphertext)
    }
}

class OryonPqcEnvelopeCipher(
    private val keyManager: OryonPqcKeyManager,
    private val secureRandom: SecureRandom = SecureRandom(),
) {
    companion object {
        val MAGIC: ByteArray = "ORYONPQ1".toByteArray(Charsets.US_ASCII)
        const val VERSION: Byte = 1
        private const val SALT_LEN = 32
        private const val IV_LEN = 12
        private const val GCM_TAG_BITS = 128

        fun isPqcEnvelope(bytes: ByteArray): Boolean {
            if (bytes.size < MAGIC.size + 1 + 2 + SALT_LEN + IV_LEN + 16) return false
            for (i in MAGIC.indices) {
                if (bytes[i] != MAGIC[i]) return false
            }
            return bytes[MAGIC.size] == VERSION
        }

        fun deriveAes256KeySha3(sharedSecret: ByteArray, salt: ByteArray, domainAad: String): ByteArray {
            val hkdf = HKDFBytesGenerator(SHA3Digest(256))
            val info = "ORYON-PQC-V1:$domainAad".toByteArray(Charsets.UTF_8)
            hkdf.init(HKDFParameters(sharedSecret, salt, info))
            val out = ByteArray(32)
            hkdf.generateBytes(out, 0, out.size)
            return out
        }

        /**
         * Encapsulates and encrypts a payload to an arbitrary ML-KEM-768 public key
         * (used by LAN Edge clients and unit tests).
         */
        fun encryptToPublicKey(
            publicKeyBytes: ByteArray,
            plaintext: ByteArray,
            domainAad: String,
            secureRandom: SecureRandom = SecureRandom(),
        ): ByteArray {
            val pub = MLKEMPublicKeyParameters(MLKEMParameters.ml_kem_768, publicKeyBytes)
            return encryptWithPublicKey(pub, plaintext, domainAad, secureRandom)
        }

        internal fun encryptWithPublicKey(
            pub: MLKEMPublicKeyParameters,
            plaintext: ByteArray,
            domainAad: String,
            secureRandom: SecureRandom,
        ): ByteArray {
            val encap = MLKEMGenerator(secureRandom).generateEncapsulated(pub)
            val kemCt = encap.encapsulation.copyOf()
            val sharedSecret = encap.secret.copyOf()
            runCatching { encap.destroy() }
            val salt = ByteArray(SALT_LEN).also { secureRandom.nextBytes(it) }
            val iv = ByteArray(IV_LEN).also { secureRandom.nextBytes(it) }
            val dek = deriveAes256KeySha3(sharedSecret, salt, domainAad)
            try {
                val headerLen = MAGIC.size + 1 + 2 + kemCt.size + SALT_LEN
                val header = ByteBuffer.allocate(headerLen)
                    .put(MAGIC)
                    .put(VERSION)
                    .putShort(kemCt.size.toShort())
                    .put(kemCt)
                    .put(salt)
                    .array()
                val domainBytes = domainAad.toByteArray(Charsets.UTF_8)
                val fullAad = ByteArray(header.size + domainBytes.size).apply {
                    System.arraycopy(header, 0, this, 0, header.size)
                    System.arraycopy(domainBytes, 0, this, header.size, domainBytes.size)
                }
                val cipher = Cipher.getInstance("AES/GCM/NoPadding")
                cipher.init(Cipher.ENCRYPT_MODE, SecretKeySpec(dek, "AES"), GCMParameterSpec(GCM_TAG_BITS, iv))
                cipher.updateAAD(fullAad)
                val ciphertext = cipher.doFinal(plaintext)
                return ByteBuffer.allocate(header.size + iv.size + ciphertext.size)
                    .put(header)
                    .put(iv)
                    .put(ciphertext)
                    .array()
            } finally {
                sharedSecret.fill(0)
                dek.fill(0)
            }
        }
    }

    fun encrypt(plaintext: ByteArray, domainAad: String): ByteArray =
        encryptWithPublicKey(keyManager.publicKey(), plaintext, domainAad, secureRandom)

    fun decrypt(envelope: ByteArray, domainAad: String): ByteArray {
        require(isPqcEnvelope(envelope)) { "Not a valid ORYONPQ1 envelope" }
        val buf = ByteBuffer.wrap(envelope)
        buf.position(MAGIC.size + 1)
        val kemCtLen = buf.short.toInt() and 0xFFFF
        val headerLen = MAGIC.size + 1 + 2 + kemCtLen + SALT_LEN
        require(kemCtLen in 64..4096 && envelope.size > headerLen + IV_LEN + 16) {
            "Malformed ORYONPQ1 header (kemCtLen=$kemCtLen)"
        }
        val kemCt = ByteArray(kemCtLen).also { buf.get(it) }
        val salt = ByteArray(SALT_LEN).also { buf.get(it) }
        val iv = ByteArray(IV_LEN).also { buf.get(it) }
        val ciphertext = ByteArray(buf.remaining()).also { buf.get(it) }

        val sharedSecret = keyManager.decapsulate(kemCt)
        val dek = deriveAes256KeySha3(sharedSecret, salt, domainAad)
        try {
            val header = envelope.copyOfRange(0, headerLen)
            val domainBytes = domainAad.toByteArray(Charsets.UTF_8)
            val fullAad = ByteArray(header.size + domainBytes.size).apply {
                System.arraycopy(header, 0, this, 0, header.size)
                System.arraycopy(domainBytes, 0, this, header.size, domainBytes.size)
            }
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.DECRYPT_MODE, SecretKeySpec(dek, "AES"), GCMParameterSpec(GCM_TAG_BITS, iv))
            cipher.updateAAD(fullAad)
            return cipher.doFinal(ciphertext)
        } finally {
            sharedSecret.fill(0)
            dek.fill(0)
        }
    }

    fun publicKeyBytes(): ByteArray = keyManager.publicKeyBytes()
}

/**
 * Mutex-serialized atomic PQC file store with zero-data-loss legacy migration.
 */
class OryonPqcFileStore(
    private val cipher: OryonPqcEnvelopeCipher,
) {
    private val ioMutex = Mutex()

    suspend fun writeUtf8(file: File, content: String, domainAad: String) = ioMutex.withLock {
        val encrypted = cipher.encrypt(content.toByteArray(Charsets.UTF_8), domainAad)
        PqcStorageHelpers.writeAtomicDurable(file, encrypted)
    }

    suspend fun readUtf8(
        file: File,
        domainAad: String,
        legacyPlaintextFile: File? = null,
        legacyCipherDecrypt: ((ByteArray) -> ByteArray)? = null,
    ): VaultLoadResult<String> = ioMutex.withLock {
        if (file.exists()) {
            val raw = try {
                file.readBytes()
            } catch (e: Throwable) {
                return@withLock VaultLoadResult.CorruptOrLocked("Failed reading ${file.name}", e)
            }
            if (raw.isEmpty()) return@withLock VaultLoadResult.NotFound
            if (OryonPqcEnvelopeCipher.isPqcEnvelope(raw)) {
                return@withLock try {
                    val plain = cipher.decrypt(raw, domainAad)
                    VaultLoadResult.Success(plain.toString(Charsets.UTF_8), migratedFromLegacy = false)
                } catch (e: Throwable) {
                    VaultLoadResult.CorruptOrLocked("PQC decrypt failed for ${file.name}", e)
                }
            }
            if (legacyCipherDecrypt != null) {
                return@withLock try {
                    val plain = legacyCipherDecrypt(raw)
                    VaultLoadResult.Success(plain.toString(Charsets.UTF_8), migratedFromLegacy = true)
                } catch (e: Throwable) {
                    VaultLoadResult.CorruptOrLocked("Legacy decrypt failed for ${file.name}", e)
                }
            }
            return@withLock try {
                VaultLoadResult.Success(raw.toString(Charsets.UTF_8), migratedFromLegacy = true)
            } catch (e: Throwable) {
                VaultLoadResult.CorruptOrLocked("Legacy plaintext read failed for ${file.name}", e)
            }
        }

        if (legacyPlaintextFile != null && legacyPlaintextFile.exists()) {
            return@withLock try {
                val plainText = legacyPlaintextFile.readText(Charsets.UTF_8)
                val encrypted = cipher.encrypt(plainText.toByteArray(Charsets.UTF_8), domainAad)
                PqcStorageHelpers.writeAtomicDurable(file, encrypted)
                legacyPlaintextFile.delete()
                VaultLoadResult.Success(plainText, migratedFromLegacy = true)
            } catch (e: Throwable) {
                VaultLoadResult.CorruptOrLocked("Legacy migration failed for ${legacyPlaintextFile.name}", e)
            }
        }

        VaultLoadResult.NotFound
    }

    suspend fun deleteBoth(file: File, legacyPlaintextFile: File? = null) = ioMutex.withLock {
        file.delete()
        legacyPlaintextFile?.delete()
    }
}

/**
 * Process-wide singleton owner for the device's hardware-keystore-sealed ML-KEM-768 identity,
 * shared across MainActivity and background services (e.g., OryonNotificationMemoryService).
 */
object OryonPqcVault {
    const val IDENTITY_FILE_NAME = "oryon_pqc_identity.bin"

    private val vaultLock = Any()

    @Volatile
    private var keyManager: OryonPqcKeyManager? = null

    @Volatile
    private var envelopeCipher: OryonPqcEnvelopeCipher? = null

    @Volatile
    private var fileStore: OryonPqcFileStore? = null

    fun getKeyManager(context: Context): OryonPqcKeyManager {
        keyManager?.let { return it }
        return synchronized(vaultLock) {
            keyManager ?: OryonPqcKeyManager(
                identityFile = File(context.applicationContext.filesDir, IDENTITY_FILE_NAME),
                rootSealer = AndroidKeystoreRootSealer(),
            ).also { keyManager = it }
        }
    }

    fun getCipher(context: Context): OryonPqcEnvelopeCipher {
        envelopeCipher?.let { return it }
        return synchronized(vaultLock) {
            envelopeCipher ?: OryonPqcEnvelopeCipher(getKeyManager(context)).also {
                envelopeCipher = it
            }
        }
    }

    fun getFileStore(context: Context): OryonPqcFileStore {
        fileStore?.let { return it }
        return synchronized(vaultLock) {
            fileStore ?: OryonPqcFileStore(getCipher(context)).also {
                fileStore = it
            }
        }
    }
}
