package com.oryon.ai.server

import com.oryon.ai.crypto.OryonPqcFileStore
import com.oryon.ai.crypto.VaultLoadResult
import java.io.File
import java.security.MessageDigest
import java.security.SecureRandom

object EdgeServerAuth {
    private const val EDGE_AUTH_FILE = "edge_server_auth.pq.enc"
    private const val EDGE_AUTH_DOMAIN = "oryon:edge_auth:v1"
    private val secureRandom = SecureRandom()

    fun generateBearerToken(): String {
        val bytes = ByteArray(32)
        secureRandom.nextBytes(bytes)
        return bytes.joinToString("") { "%02x".format(it) }
    }

    suspend fun loadOrCreatePersistedToken(
        filesDir: File,
        pqcFileStore: OryonPqcFileStore,
    ): String {
        val tokenFile = File(filesDir, EDGE_AUTH_FILE)
        when (val res = pqcFileStore.readUtf8(tokenFile, EDGE_AUTH_DOMAIN)) {
            is VaultLoadResult.Success -> {
                val existing = res.value.trim()
                if (existing.length >= 32) return existing
            }
            VaultLoadResult.NotFound -> Unit
            is VaultLoadResult.CorruptOrLocked -> {
                // Fail closed: preserve existing sealed token file instead of overwriting.
                return generateBearerToken()
            }
        }
        val created = generateBearerToken()
        runCatching { pqcFileStore.writeUtf8(tokenFile, created, EDGE_AUTH_DOMAIN) }
        return created
    }

    suspend fun rotatePersistedToken(
        filesDir: File,
        pqcFileStore: OryonPqcFileStore,
    ): String {
        val tokenFile = File(filesDir, EDGE_AUTH_FILE)
        val rotated = generateBearerToken()
        runCatching { pqcFileStore.writeUtf8(tokenFile, rotated, EDGE_AUTH_DOMAIN) }
        return rotated
    }

    fun isAuthorized(authHeader: String?, expectedToken: String): Boolean {
        if (authHeader.isNullOrBlank() || expectedToken.isBlank()) return false
        val prefix = "Bearer "
        if (!authHeader.startsWith(prefix, ignoreCase = true)) return false
        val provided = authHeader.substring(prefix.length).trim()
        if (provided.isEmpty()) return false
        return MessageDigest.isEqual(
            provided.toByteArray(Charsets.UTF_8),
            expectedToken.toByteArray(Charsets.UTF_8),
        )
    }

    fun maskToken(token: String): String {
        if (token.length <= 12) return "••••••••"
        return "${token.take(6)}••••••${token.takeLast(4)}"
    }
}
