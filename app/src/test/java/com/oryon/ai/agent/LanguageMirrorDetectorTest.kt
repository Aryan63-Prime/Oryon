package com.oryon.ai.agent

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LanguageMirrorDetectorTest {

    @Test
    fun detectsEnglishWithoutFalsePositivesOnPleaseOrCommonWords() {
        assertEquals(UserLanguage.ENGLISH, LanguageMirrorDetector.detect("Turn on the flashlight"))
        assertEquals(UserLanguage.ENGLISH, LanguageMirrorDetector.detect("Please check battery percentage"))
        assertEquals(UserLanguage.ENGLISH, LanguageMirrorDetector.detect("This score is on par with desktop speed"))
        assertEquals(UserLanguage.ENGLISH, LanguageMirrorDetector.detect("Play a rock band song"))
        assertEquals(UserLanguage.ENGLISH, LanguageMirrorDetector.detect(""))
    }

    @Test
    fun detectsHinglishMarkersAccurately() {
        assertEquals(UserLanguage.HINGLISH, LanguageMirrorDetector.detect("flashlight on karo"))
        assertEquals(UserLanguage.HINGLISH, LanguageMirrorDetector.detect("kal subah 6 baje alarm lagao"))
        assertEquals(UserLanguage.HINGLISH, LanguageMirrorDetector.detect("mera battery kitna hai"))
        assertEquals(UserLanguage.HINGLISH, LanguageMirrorDetector.detect("flashlight band kar do"))
        assertEquals(UserLanguage.HINGLISH, LanguageMirrorDetector.detect("/flash chalu"))
        assertEquals(UserLanguage.HINGLISH, LanguageMirrorDetector.detect("/flash band"))
    }

    @Test
    fun detectsHindiDevanagariScript() {
        assertEquals(UserLanguage.HINDI_DEVANAGARI, LanguageMirrorDetector.detect("फ्लैशलाइट चालू करो"))
        assertEquals(UserLanguage.HINDI_DEVANAGARI, LanguageMirrorDetector.detect("मेरी बैटरी कितनी है?"))
    }

    @Test
    fun directivesAndHardwareConfirmationsMirrorDetectedLanguage() {
        val enDirective = LanguageMirrorDetector.systemPromptDirective(UserLanguage.ENGLISH)
        val hiDirective = LanguageMirrorDetector.systemPromptDirective(UserLanguage.HINGLISH)
        val devDirective = LanguageMirrorDetector.systemPromptDirective(UserLanguage.HINDI_DEVANAGARI)

        assertTrue(enDirective.contains("English", ignoreCase = true))
        assertTrue(hiDirective.contains("Hinglish", ignoreCase = true))
        assertTrue(devDirective.contains("Devanagari", ignoreCase = true))

        assertEquals(
            "Flashlight turned on.",
            PromptReActAgent.formatDirectToolSummary(
                toolName = "toggle_flashlight",
                args = JSONObject().put("enabled", "true"),
                resultJson = """{"status":"ok","flashlight_enabled":true}""",
                language = UserLanguage.ENGLISH,
            ),
        )
        assertEquals(
            "Flashlight on kar diya hai.",
            PromptReActAgent.formatDirectToolSummary(
                toolName = "toggle_flashlight",
                args = JSONObject().put("enabled", "true"),
                resultJson = """{"status":"ok","flashlight_enabled":true}""",
                language = UserLanguage.HINGLISH,
            ),
        )
        val devSummary = PromptReActAgent.formatDirectToolSummary(
            toolName = "toggle_flashlight",
            args = JSONObject().put("enabled", "true"),
            resultJson = """{"status":"ok","flashlight_enabled":true}""",
            language = UserLanguage.HINDI_DEVANAGARI,
        )
        assertEquals(UserLanguage.HINDI_DEVANAGARI, LanguageMirrorDetector.detect(devSummary))

        val combined = PromptReActAgent.combineChatPrompt("", enDirective)
        assertTrue(combined.contains("[ACTIVE TURN LANGUAGE RULE]"))
        assertFalse(PromptReActAgent.looksLikeHinglishOrHindi("Explain Vulkan shaders cleanly."))
    }
}
