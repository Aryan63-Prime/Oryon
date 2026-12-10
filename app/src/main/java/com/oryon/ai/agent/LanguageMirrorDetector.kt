package com.oryon.ai.agent

object LanguageMirrorDetector {

    private val devanagariRegex = Regex("[\\u0900-\\u097F]")
    private val splitRegex = Regex("[^a-z0-9]+")

    // High-signal Romanized Hindi tokens that do not collide with common English words.
    private val strongHinglishMarkers = setOf(
        "karo", "kardo", "karna", "chalu", "jalao", "bujhao",
        "baje", "laga", "lagao", "bhejo", "kholo", "batao", "dikhao",
        "mera", "meri", "mere", "bhai", "yaar", "abhi", "jaldi", "haan",
        "nahi", "kya", "kaise", "kitna", "kitni", "kitne", "subah",
        "shaam", "raat", "kal", "aaj", "mein", "hai", "gaya", "chahiye",
        "kripya", "kahan", "kaun", "bhej", "khol", "bandh",
    )

    // Ambiguous short tokens ("band", "par", "pe", "ho", "kar", "ko") require reinforcement
    // so ordinary English prose like "rock band" or "on par with" stays ENGLISH.
    private val secondaryHinglishMarkers = setOf(
        "band", "par", "pe", "ho", "kar", "ko",
    )

    private val slashCommandHinglishTargets = setOf(
        "flash", "torch", "dnd", "silent",
    )

    fun detect(input: String): UserLanguage {
        val trimmed = input.trim()
        if (trimmed.isEmpty()) return UserLanguage.ENGLISH
        if (devanagariRegex.containsMatchIn(trimmed)) {
            return UserLanguage.HINDI_DEVANAGARI
        }
        val tokens = trimmed
            .lowercase()
            .split(splitRegex)
            .filter { it.isNotEmpty() }

        if (tokens.isEmpty()) return UserLanguage.ENGLISH

        if (tokens.any { it in strongHinglishMarkers }) {
            return UserLanguage.HINGLISH
        }

        val secondaryHits = tokens.count { it in secondaryHinglishMarkers }
        if (secondaryHits >= 2) {
            return UserLanguage.HINGLISH
        }

        if (trimmed.startsWith("/") &&
            tokens.firstOrNull() in slashCommandHinglishTargets &&
            tokens.getOrNull(1) == "band"
        ) {
            return UserLanguage.HINGLISH
        }

        return UserLanguage.ENGLISH
    }

    fun systemPromptDirective(language: UserLanguage): String = when (language) {
        UserLanguage.ENGLISH ->
            "Reply strictly in natural, concise English. Do not use Hindi or Hinglish."
        UserLanguage.HINGLISH ->
            "Reply naturally in concise Hinglish (Romanized Hindi + English) matching the user's tone."
        UserLanguage.HINDI_DEVANAGARI ->
            "Reply strictly in clear, concise Hindi using Devanagari script."
    }

    fun formatHardwareConfirmation(
        language: UserLanguage,
        englishText: String,
        hinglishText: String,
        hindiText: String,
    ): String = when (language) {
        UserLanguage.ENGLISH -> englishText
        UserLanguage.HINGLISH -> hinglishText
        UserLanguage.HINDI_DEVANAGARI -> hindiText
    }
}
