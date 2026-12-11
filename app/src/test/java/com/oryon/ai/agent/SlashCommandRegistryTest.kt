package com.oryon.ai.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SlashCommandRegistryTest {

    @Test
    fun filtersPrefixAndAliasSuggestionsOnlyForLeadingSlash() {
        assertTrue(SlashCommandRegistry.filterSuggestions("flash").isEmpty())
        assertEquals(SlashCommandRegistry.commands.size, SlashCommandRegistry.filterSuggestions("/").size)

        val flashMatches = SlashCommandRegistry.filterSuggestions("/fl")
        assertEquals(listOf("/flash"), flashMatches.map { it.command })

        val aliasMatches = SlashCommandRegistry.filterSuggestions("/to")
        assertEquals(listOf("/flash"), aliasMatches.map { it.command })

        val silentMatches = SlashCommandRegistry.filterSuggestions("/sil")
        assertEquals(listOf("/dnd"), silentMatches.map { it.command })
    }

    @Test
    fun parsesHardwareToggleCommandsAndAliases() {
        val now = System.nanoTime()
        val flashOn = SlashCommandRegistry.parse("/flash on", UserLanguage.ENGLISH, now)
        assertNotNull(flashOn)
        assertEquals(RouteIntent.DIRECT_TOOL, flashOn!!.intent)
        assertEquals(ActionRiskLevel.SAFE_REVERSIBLE, flashOn.riskLevel)
        assertEquals(RouterTier.SLASH_COMMAND, flashOn.tier)
        assertEquals(1.0f, flashOn.confidence)
        assertTrue(flashOn.canAutoExecute())
        assertEquals("toggle_flashlight", flashOn.directTool?.toolName)
        assertEquals("true", flashOn.directTool?.args?.get("enabled"))

        val torchBand = SlashCommandRegistry.parse("/torch band", UserLanguage.HINGLISH, now)
        assertEquals("toggle_flashlight", torchBand?.directTool?.toolName)
        assertEquals("false", torchBand?.directTool?.args?.get("enabled"))

        val dndChalu = SlashCommandRegistry.parse("/silent chalu", UserLanguage.HINGLISH, now)
        assertEquals("set_do_not_disturb", dndChalu?.directTool?.toolName)
        assertEquals("true", dndChalu?.directTool?.args?.get("enabled"))

        assertNull(SlashCommandRegistry.parse("/flash maybe", UserLanguage.ENGLISH, now))
        assertNull(SlashCommandRegistry.parse("/dnd", UserLanguage.ENGLISH, now))
    }

    @Test
    fun parsesAlarmStatusScreenOpenAndSmsWithCorrectRiskGates() {
        val now = System.nanoTime()

        val alarm = SlashCommandRegistry.parse("/alarm 06:30 Morning Walk", UserLanguage.ENGLISH, now)!!
        assertEquals("set_alarm", alarm.directTool?.toolName)
        assertEquals("6", alarm.directTool?.args?.get("hour"))
        assertEquals("30", alarm.directTool?.args?.get("minute"))
        assertEquals("Morning Walk", alarm.directTool?.args?.get("label"))
        assertTrue(alarm.canAutoExecute())

        assertNull(SlashCommandRegistry.parse("/alarm 25:99 invalid", UserLanguage.ENGLISH, now))

        val status = SlashCommandRegistry.parse("/status", UserLanguage.ENGLISH, now)!!
        assertEquals("get_device_status", status.directTool?.toolName)
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, status.riskLevel)
        assertTrue(status.canAutoExecute())

        val screen = SlashCommandRegistry.parse("/read", UserLanguage.ENGLISH, now)!!
        assertEquals("read_active_screen", screen.directTool?.toolName)
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, screen.riskLevel)

        val openApp = SlashCommandRegistry.parse("/open YouTube Music", UserLanguage.ENGLISH, now)!!
        assertEquals("open_app", openApp.directTool?.toolName)
        assertEquals("YouTube Music", openApp.directTool?.args?.get("app_name"))
        assertEquals(0.98f, openApp.confidence)
        assertEquals(ActionRiskLevel.EXTERNAL_CONFIRM, openApp.riskLevel)
        assertFalse(openApp.canAutoExecute())
        val openSpec = SlashCommandRegistry.commands.first { it.command == "/open" }
        assertEquals(ActionRiskLevel.EXTERNAL_CONFIRM, openSpec.riskLevel)
        assertNull(SlashCommandRegistry.parse("/open   ", UserLanguage.ENGLISH, now))

        val sms = SlashCommandRegistry.parse("/sms Mom Running 10m late", UserLanguage.ENGLISH, now)!!
        assertEquals("prepare_sms_draft", sms.directTool?.toolName)
        assertEquals("Mom", sms.directTool?.args?.get("recipient"))
        assertEquals("Running 10m late", sms.directTool?.args?.get("message"))
        assertEquals(ActionRiskLevel.EXTERNAL_CONFIRM, sms.riskLevel)
        assertFalse(sms.canAutoExecute())

        val eyesSuggestions = SlashCommandRegistry.filterSuggestions("/ey")
        assertEquals(listOf("/eyes"), eyesSuggestions.map { it.command })
        val visionAliasSuggestions = SlashCommandRegistry.filterSuggestions("/vi")
        assertEquals(listOf("/eyes"), visionAliasSuggestions.map { it.command })

        val eyesBare = SlashCommandRegistry.parse("/eyes", UserLanguage.ENGLISH, now)!!
        assertEquals("capture_annotated_screen", eyesBare.directTool?.toolName)
        assertEquals(ActionRiskLevel.SAFE_READ_ONLY, eyesBare.riskLevel)
        assertTrue(eyesBare.canAutoExecute())
        assertNull(eyesBare.directTool?.args?.get("prompt"))

        val visionPrompt = SlashCommandRegistry.parse("/vision which button saves this?", UserLanguage.ENGLISH, now)!!
        assertEquals("capture_annotated_screen", visionPrompt.directTool?.toolName)
        assertEquals("which button saves this?", visionPrompt.directTool?.args?.get("prompt"))
        assertTrue(visionPrompt.canAutoExecute())
    }
}
