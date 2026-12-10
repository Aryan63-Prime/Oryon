package com.oryon.ai.server

import java.security.MessageDigest
import java.security.SecureRandom

object EdgeServerAuth {
    private val secureRandom = SecureRandom()

    fun generateBearerToken(): String {
        val bytes = ByteArray(32)
        secureRandom.nextBytes(bytes)
        return bytes.joinToString("") { "%02x".format(it) }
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
