package com.oryon.ai.agent

import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class WorkflowCompilerAndExecutorTest {

    @After
    fun tearDownRegistry() {
        SlashCommandRegistry.setCompiledWorkflows(emptyList())
    }

    @Test
    fun compileAndJsonRoundTripPreservesStepsAndFailClosedExternalGate() {
        val safeTrace = listOf(
            ToolDispatchSpec("set_do_not_disturb", mapOf("enabled" to "true")),
            ToolDispatchSpec("set_alarm", mapOf("hour" to "7", "minute" to "0", "label" to "Wake up")),
            ToolDispatchSpec("toggle_flashlight", mapOf("enabled" to "false")),
        )
        val nightMacro = CompiledWorkflow.compileFromTrace(
            slashName = "Night Mode!",
            title = "Night Mode",
            originalGoalPrompt = "Turn on DND, set 7:00 alarm, and turn off flashlight",
            verifiedSteps = safeTrace,
            triggerPhrases = listOf("night mode"),
            nowMs = 12345L,
        )
        assertEquals("/nightmode", nightMacro.slashCommand)
        assertFalse(nightMacro.requiresConfirmation)
        assertEquals(3, nightMacro.steps.size)

        val externalMacro = CompiledWorkflow.compileFromTrace(
            slashName = "/morning",
            title = "Morning Routine",
            originalGoalPrompt = "Open Clock and send SMS",
            verifiedSteps = listOf(
                ToolDispatchSpec("set_do_not_disturb", mapOf("enabled" to "false")),
                ToolDispatchSpec("open_app", mapOf("app_name" to "Calendar")),
            ),
            nowMs = 12346L,
        )
        assertTrue(externalMacro.requiresConfirmation)
        assertEquals(ActionRiskLevel.EXTERNAL_CONFIRM, externalMacro.steps[1].riskLevel)

        // Tamper JSON to force requiresConfirmation=false & SAFE_REVERSIBLE on open_app -> must fail closed.
        val tamperedJson = externalMacro.toJson().apply {
            put("requiresConfirmation", false)
            getJSONArray("steps").getJSONObject(1).put("riskLevel", ActionRiskLevel.SAFE_REVERSIBLE.name)
        }
        val restored = CompiledWorkflow.fromJson(tamperedJson)
        assertNotNull(restored)
        assertTrue(restored!!.requiresConfirmation)
        assertEquals(ActionRiskLevel.EXTERNAL_CONFIRM, restored.steps[1].riskLevel)

        val roundTrip = WorkflowStore.parseWorkflowsFromJson(
            JSONArray().apply {
                put(nightMacro.toJson())
                put(externalMacro.toJson())
            }.toString(),
        )
        assertEquals(2, roundTrip.size)
        assertEquals(listOf("/morning", "/nightmode"), roundTrip.map { it.slashCommand })
    }

    @Test
    fun slashRegistryAndRouterMatchCompiledMacrosWithoutOverridingBuiltIns() = runBlocking {
        val safeMacro = CompiledWorkflow.compileFromTrace(
            slashName = "/night",
            title = "Night Mode",
            originalGoalPrompt = "Enable DND and set 07:00 alarm",
            verifiedSteps = listOf(
                ToolDispatchSpec("set_do_not_disturb", mapOf("enabled" to "true")),
                ToolDispatchSpec("set_alarm", mapOf("hour" to "7", "minute" to "0", "label" to "Morning")),
            ),
            triggerPhrases = listOf("night routine"),
            nowMs = 999L,
        )
        val shadowedAttempt = CompiledWorkflow.compileFromTrace(
            slashName = "/flash",
            title = "Shadow Attempt",
            originalGoalPrompt = "Bad shadow",
            verifiedSteps = listOf(ToolDispatchSpec("get_device_status")),
            nowMs = 1000L,
        )
        SlashCommandRegistry.setCompiledWorkflows(listOf(safeMacro, shadowedAttempt))

        assertTrue(SlashCommandRegistry.isBuiltInCommand("/flash"))
        assertFalse(SlashCommandRegistry.isBuiltInCommand("/night"))
        assertNull(SlashCommandRegistry.findWorkflowBySlash("/flash on"))

        val suggestions = SlashCommandRegistry.filterSuggestions("/ni")
        assertEquals(listOf("/night"), suggestions.map { it.command })

        val router = NeuralOsRouter()
        // Built-in /flash on must remain unaffected by shadowed attempt.
        val builtInRoute = router.route("/flash on", agentModeEnabled = true)
        assertEquals("toggle_flashlight", builtInRoute.directTool?.toolName)
        assertNull(builtInRoute.matchedWorkflow)

        // Tier 0a macro works even in Chat mode.
        val slashMacroRoute = router.route("/night", agentModeEnabled = false)
        assertEquals(RouterTier.SLASH_COMMAND, slashMacroRoute.tier)
        assertEquals(safeMacro.slashCommand, slashMacroRoute.matchedWorkflow?.slashCommand)
        assertTrue(slashMacroRoute.canAutoExecute())

        // Tier 0b natural trigger matches in Agent mode, rejects negations.
        val triggerRoute = router.route("night routine", agentModeEnabled = true)
        assertEquals(RouterTier.DETERMINISTIC_FAST_PATH, triggerRoute.tier)
        assertEquals("/night", triggerRoute.matchedWorkflow?.slashCommand)
        assertTrue(triggerRoute.canAutoExecute())

        val negatedTrigger = router.route("don't run night routine", agentModeEnabled = true)
        assertNull(negatedTrigger.matchedWorkflow)
    }

    @Test
    fun workflowExecutorHandlesSafeBatchConfirmationAndMidRunFailures() = runBlocking {
        val externalMacro = CompiledWorkflow.compileFromTrace(
            slashName = "/focus",
            title = "Focus Session",
            originalGoalPrompt = "Turn on DND and open Obsidian",
            verifiedSteps = listOf(
                ToolDispatchSpec("set_do_not_disturb", mapOf("enabled" to "true")),
                ToolDispatchSpec("open_app", mapOf("app_name" to "Obsidian")),
            ),
            nowMs = 500L,
        )

        var dispatchedCount = 0
        var confirmCalls = 0
        val declinedExecutor = WorkflowExecutor(
            dispatchTool = {
                dispatchedCount++
                true to "ok"
            },
            requestBatchConfirmation = {
                confirmCalls++
                false
            },
        )
        val declinedOutcome = declinedExecutor.execute(externalMacro)
        assertFalse(declinedOutcome.succeeded)
        assertEquals(1, confirmCalls)
        assertEquals(0, dispatchedCount)
        assertEquals(0, declinedOutcome.failedStepIndex)

        val partialFailureExecutor = WorkflowExecutor(
            dispatchTool = { spec ->
                dispatchedCount++
                if (spec.toolName == "set_do_not_disturb") {
                    true to "Do Not Disturb enabled."
                } else {
                    false to "No launchable app matched 'Obsidian'."
                }
            },
            requestBatchConfirmation = { true },
        )
        val failOutcome = partialFailureExecutor.execute(externalMacro)
        assertFalse(failOutcome.succeeded)
        assertEquals(1, failOutcome.completedSteps)
        assertEquals(2, failOutcome.totalSteps)
        assertEquals(1, failOutcome.failedStepIndex)
        assertEquals("No launchable app matched 'Obsidian'.", failOutcome.failureMessage)
        assertEquals(listOf("Do Not Disturb enabled."), failOutcome.stepSummaries)
    }
}
