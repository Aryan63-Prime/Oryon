package com.oryon.ai.memory

object MemoryPrivacyFilter {

    private val blockedPackageExact = setOf(
        "com.google.android.apps.nbu.paisa.user", // Google Pay
        "com.phonepe.app",
        "net.one97.paytm",
        "in.org.npci.upiapp",
        "com.csam.icici.bank.imobile",
        "com.axis.mobile",
        "com.sbi.lotusintouch",
        "com.snapwork.hdfc",
        "com.google.android.apps.authenticator2",
        "com.authy.authy",
        "com.x8bit.bitwarden",
        "com.onepassword.android",
        "keepass2android.keepass2android",
        "com.lastpass.lpandroid",
        "com.dashlane",
    )

    private val blockedPackageKeywords = listOf(
        "bank",
        "wallet",
        "upi",
        "pay",
        "authenticator",
        "keypass",
        "keepass",
        "password",
        "vault",
    )

    private val sensitiveContentRegex = Regex(
        "\\b(otp|one[ -]?time[ -]?password|verification\\s+code|security\\s+code|cvv|cvc|mpin|upi\\s+pin|tpin|atm\\s+pin|passcode|password|seed\\s+phrase|recovery\\s+phrase)\\b" +
            "|\\bpin\\s*(?:is|:|=)\\s*\\d{4,6}\\b" +
            "|\\b\\d{4}[- ]?\\d{4}[- ]?\\d{4}[- ]?\\d{4}\\b" +
            "|(?:ओटीपी|यूपीआई\\s*पिन|एटीएम\\s*पिन)",
        RegexOption.IGNORE_CASE,
    )

    fun isPackageBlocked(packageName: String?): Boolean {
        if (packageName.isNullOrBlank()) return false
        val pkg = packageName.trim().lowercase()
        if (pkg in blockedPackageExact) return true
        return blockedPackageKeywords.any { kw -> pkg.contains(kw) }
    }

    fun isContentSensitive(text: String): Boolean =
        sensitiveContentRegex.containsMatchIn(text)

    fun shouldAllowIndexing(text: String, sourcePackage: String? = null): Boolean {
        val trimmed = text.trim()
        if (trimmed.length < 4) return false
        if (isPackageBlocked(sourcePackage)) return false
        if (isContentSensitive(trimmed)) return false
        return true
    }

    fun rejectionReason(text: String, sourcePackage: String? = null): String? {
        val trimmed = text.trim()
        return when {
            trimmed.length < 4 -> "Memory note must be at least 4 characters."
            isPackageBlocked(sourcePackage) -> "Blocked sensitive banking/UPI/password package."
            isContentSensitive(trimmed) -> "Rejected sensitive OTP, PIN, CVV, card, or password content."
            else -> null
        }
    }
}
