package com.oryon.ai.agent

object SlashCommandRegistry {

    private val alarmTimeRegex = Regex("^(\\d{1,2}):(\\d{2})$")
    private val whitespaceRegex = Regex("\\s+")
    private val trailingPunctuationRegex = Regex("[?!.,।]+$")

    @Volatile
    private var compiledWorkflows: List<CompiledWorkflow> = emptyList()

    @Volatile
    private var customSkills: List<OryonSkillDefinition> = emptyList()

    val commands: List<SlashCommandSpec> = listOf(
        SlashCommandSpec(
            command = "/flash",
            aliases = listOf("/torch"),
            usage = "/flash on | off",
            description = "Toggle camera flashlight instantly (0 LLM tokens)",
            riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
        ),
        SlashCommandSpec(
            command = "/dnd",
            aliases = listOf("/silent"),
            usage = "/dnd on | off",
            description = "Toggle Do Not Disturb mode with Undo receipt",
            riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
        ),
        SlashCommandSpec(
            command = "/alarm",
            aliases = emptyList(),
            usage = "/alarm HH:MM [label]",
            description = "Set a device alarm (24h format)",
            riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
        ),
        SlashCommandSpec(
            command = "/status",
            aliases = listOf("/device"),
            usage = "/status",
            description = "Read live battery, RAM, thermal & DND status",
            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
        ),
        SlashCommandSpec(
            command = "/screen",
            aliases = listOf("/read"),
            usage = "/screen",
            description = "Capture privacy-filtered active screen snapshot",
            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
        ),
        SlashCommandSpec(
            command = "/open",
            aliases = emptyList(),
            usage = "/open <app name>",
            description = "Launch an installed app by name (requires confirmation)",
            riskLevel = ActionRiskLevel.EXTERNAL_CONFIRM,
        ),
        SlashCommandSpec(
            command = "/sms",
            aliases = emptyList(),
            usage = "/sms <recipient> <message>",
            description = "Prepare an SMS draft (requires confirmation)",
            riskLevel = ActionRiskLevel.EXTERNAL_CONFIRM,
        ),
        SlashCommandSpec(
            command = "/remember",
            aliases = listOf("/note"),
            usage = "/remember <text>",
            description = "Save encrypted note to offline Second Brain (0 tok)",
            riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
        ),
        SlashCommandSpec(
            command = "/recall",
            aliases = listOf("/memory"),
            usage = "/recall [@docs|@photos] <query>",
            description = "Search Second Brain, Doc Packs (@docs), or Photos (@photos) (0 tok)",
            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
        ),
        SlashCommandSpec(
            command = "/docs",
            aliases = emptyList(),
            usage = "/docs [remove <title>]",
            description = "List or remove PQC-encrypted offline Knowledge Packs (0 tok)",
            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
        ),
        SlashCommandSpec(
            command = "/forget",
            aliases = emptyList(),
            usage = "/forget <query>",
            description = "Delete matching memories from Second Brain (0 tok)",
            riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
        ),
        SlashCommandSpec(
            command = "/eyes",
            aliases = listOf("/vision"),
            usage = "/eyes [question]",
            description = "Capture privacy-masked Dual-Eyes SoM screenshot",
            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
        ),
        SlashCommandSpec(
            command = "/decide",
            aliases = emptyList(),
            usage = "/decide <prompt> | opt1, opt2  (or /decide score <prompt>)",
            description = "Zero-token calibrated Boolean, Choice, or Score decision",
            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
        ),
        SlashCommandSpec(
            command = "/live",
            aliases = emptyList(),
            usage = "/live [off]",
            description = "Start/stop Oryon Live offline voice conversation (STT + streaming TTS)",
            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
        ),
        SlashCommandSpec(
            command = "/scribe",
            aliases = emptyList(),
            usage = "/scribe [stop]",
            description = "Start/stop offline Audio Scribe memo -> PQC Second Brain",
            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
        ),
        SlashCommandSpec(
            command = "/scan",
            aliases = emptyList(),
            usage = "/scan [receipt|whiteboard]",
            description = "Live camera receipt/whiteboard/visual check via local VLM",
            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
        ),
        SlashCommandSpec(
            command = "/import",
            aliases = emptyList(),
            usage = "/import <hf-url-or-qr>",
            description = "Validate Hugging Face .litertlm/.gguf link or QR before download",
            riskLevel = ActionRiskLevel.EXTERNAL_CONFIRM,
        ),
        SlashCommandSpec(
            command = "/skills",
            aliases = emptyList(),
            usage = "/skills [remove <id>]",
            description = "List or remove PQC-encrypted custom skills (0 tok)",
            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
        ),
        SlashCommandSpec(
            command = "/do",
            aliases = emptyList(),
            usage = "/do <task> | /do stop",
            description = "Run multi-step autonomous cross-app UI task (stops before Pay/Checkout)",
            riskLevel = ActionRiskLevel.EXTERNAL_CONFIRM,
        ),
        SlashCommandSpec(
            command = "/lora",
            aliases = emptyList(),
            usage = "/lora [status|unload|<path>]",
            description = "Hot-swap, inspect, or unload native ORYLORA1 LoRA cartridge (0 tok)",
            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
        ),
        SlashCommandSpec(
            command = "/bench",
            aliases = emptyList(),
            usage = "/bench [run|status]",
            description = "Run 10-iteration ML-KEM-768 + thermal micro-benchmark (0 tok)",
            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
        ),
    )

    fun isBuiltInCommand(slashName: String): Boolean {
        val norm = "/" + slashName.trim().removePrefix("/").lowercase()
        return commands.any { spec ->
            spec.command.equals(norm, ignoreCase = true) ||
                spec.aliases.any { it.equals(norm, ignoreCase = true) }
        }
    }

    fun setCompiledWorkflows(workflows: List<CompiledWorkflow>) {
        compiledWorkflows = workflows.filterNot { isBuiltInCommand(it.slashCommand) }
    }

    fun getCompiledWorkflows(): List<CompiledWorkflow> = compiledWorkflows

    fun setCustomSkills(skills: List<OryonSkillDefinition>) {
        customSkills = skills.filterNot { isBuiltInCommand(it.triggerCommand) }
    }

    fun getCustomSkills(): List<OryonSkillDefinition> = customSkills

    fun allCommands(): List<SlashCommandSpec> {
        val macroSpecs = compiledWorkflows.map { wf ->
            SlashCommandSpec(
                command = wf.slashCommand,
                aliases = emptyList(),
                usage = wf.slashCommand,
                description = "Macro (${wf.steps.size} steps): ${wf.title} · 0 tok",
                riskLevel = if (wf.requiresConfirmation) {
                    ActionRiskLevel.EXTERNAL_CONFIRM
                } else {
                    ActionRiskLevel.SAFE_REVERSIBLE
                },
            )
        }
        val skillSpecs = customSkills.map { skill ->
            SlashCommandSpec(
                command = skill.triggerCommand,
                aliases = emptyList(),
                usage = "${skill.triggerCommand} [input]",
                description = "Skill (${skill.name}): ${skill.description.ifBlank { "Custom local prompt" }}",
                riskLevel = skill.riskLevel,
            )
        }
        return commands + macroSpecs + skillSpecs
    }

    fun filterSuggestions(input: String): List<SlashCommandSpec> {
        if (!input.startsWith("/")) return emptyList()
        val token = input.substringBefore(" ").lowercase()
        return allCommands().filter { spec ->
            spec.command.startsWith(token) || spec.aliases.any { it.startsWith(token) }
        }
    }

    fun findWorkflowBySlash(input: String): CompiledWorkflow? {
        val trimmed = input.trim()
        if (!trimmed.startsWith("/")) return null
        val cmd = trimmed.substringBefore(" ").lowercase()
        if (isBuiltInCommand(cmd)) return null
        return compiledWorkflows.firstOrNull { it.slashCommand.equals(cmd, ignoreCase = true) }
    }

    fun findWorkflowByTrigger(input: String): CompiledWorkflow? {
        val normalizedInput = normalizeTriggerText(input)
        if (normalizedInput.isEmpty() || normalizedInput.startsWith("/")) return null
        return compiledWorkflows.firstOrNull { wf ->
            val titleMatch = wf.title.trim()
                .takeIf { it.isNotEmpty() && !it.startsWith("/") }
                ?.let { normalizeTriggerText(it) == normalizedInput } == true
            val goalMatch = wf.originalGoalPrompt.trim()
                .takeIf { it.isNotEmpty() }
                ?.let { normalizeTriggerText(it) == normalizedInput } == true
            val triggerMatch = wf.triggerPhrases.any { phrase ->
                normalizeTriggerText(phrase) == normalizedInput
            }
            triggerMatch || goalMatch || titleMatch
        }
    }

    private fun normalizeTriggerText(raw: String): String =
        raw.trim()
            .lowercase()
            .replace(whitespaceRegex, " ")
            .replace(trailingPunctuationRegex, "")
            .trim()

    fun parse(input: String, language: UserLanguage, startNs: Long): DecisionRouteResult? {
        val trimmed = input.trim()
        if (!trimmed.startsWith("/")) return null
        val parts = trimmed.split(whitespaceRegex, limit = 3)
        val cmd = parts[0].lowercase()
        val arg1 = parts.getOrNull(1)?.lowercase().orEmpty()
        val rest = parts.getOrNull(2).orEmpty().trim()
        val elapsedMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(1L)

        return when (cmd) {
            "/flash", "/torch" -> {
                val enabled = parseBooleanStateArg(arg1) ?: return null
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec("toggle_flashlight", mapOf("enabled" to enabled)),
                    rationale = "Exact slash command",
                )
            }
            "/dnd", "/silent" -> {
                val enabled = parseBooleanStateArg(arg1) ?: return null
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec("set_do_not_disturb", mapOf("enabled" to enabled)),
                    rationale = "Exact slash command",
                )
            }
            "/alarm" -> {
                val match = alarmTimeRegex.matchEntire(arg1) ?: return null
                val hour = match.groupValues[1].toIntOrNull()?.takeIf { it in 0..23 } ?: return null
                val minute = match.groupValues[2].toIntOrNull()?.takeIf { it in 0..59 } ?: return null
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec(
                        "set_alarm",
                        mapOf(
                            "hour" to hour.toString(),
                            "minute" to minute.toString(),
                            "label" to rest.ifBlank { "Oryon Alarm" },
                        ),
                    ),
                    rationale = "Exact slash command",
                )
            }
            "/status", "/device" -> DecisionRouteResult(
                intent = RouteIntent.DIRECT_TOOL,
                riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                confidence = 1.0f,
                language = language,
                tier = RouterTier.SLASH_COMMAND,
                latencyMs = elapsedMs,
                directTool = ToolDispatchSpec("get_device_status"),
                rationale = "Exact slash command",
            )
            "/screen", "/read" -> DecisionRouteResult(
                intent = RouteIntent.DIRECT_TOOL,
                riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                confidence = 1.0f,
                language = language,
                tier = RouterTier.SLASH_COMMAND,
                latencyMs = elapsedMs,
                directTool = ToolDispatchSpec("read_active_screen"),
                rationale = "Exact slash command",
            )
            "/open" -> {
                val appName = trimmed.drop(cmd.length).trim()
                if (appName.isEmpty()) return null
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.EXTERNAL_CONFIRM,
                    confidence = 0.98f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec("open_app", mapOf("app_name" to appName)),
                    rationale = "External app launch requires user confirmation",
                )
            }
            "/sms" -> {
                if (arg1.isEmpty() || rest.isBlank()) return null
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.EXTERNAL_CONFIRM,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec(
                        "prepare_sms_draft",
                        mapOf("recipient" to parts[1], "message" to rest),
                    ),
                    rationale = "External SMS requires user confirmation",
                )
            }
            "/remember", "/note" -> {
                val noteText = trimmed.drop(cmd.length).trim()
                if (noteText.isEmpty()) return null
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec("memory_remember", mapOf("text" to noteText)),
                    rationale = "Encrypted Second Brain memory store",
                )
            }
            "/recall", "/memory" -> {
                val rawQuery = trimmed.drop(cmd.length).trim()
                if (rawQuery.isEmpty()) return null
                val (scope, scopedQuery) = when {
                    rawQuery.equals("@docs", ignoreCase = true) ||
                        rawQuery.startsWith("@docs ", ignoreCase = true) ->
                        "docs" to rawQuery.drop(5).trim()
                    rawQuery.equals("@photos", ignoreCase = true) ||
                        rawQuery.startsWith("@photos ", ignoreCase = true) ->
                        "photos" to rawQuery.drop(7).trim()
                    else -> "all" to rawQuery
                }
                if (scopedQuery.isEmpty()) return null
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec(
                        "memory_recall",
                        mapOf("query" to scopedQuery, "scope" to scope),
                    ),
                    rationale = when (scope) {
                        "docs" -> "PQC Knowledge Pack search (@docs)"
                        "photos" -> "Encrypted Photo & Visual Note search (@photos)"
                        else -> "Encrypted Second Brain vector + temporal recall"
                    },
                )
            }
            "/docs" -> {
                val argRaw = trimmed.drop(cmd.length).trim()
                when {
                    argRaw.isEmpty() -> DecisionRouteResult(
                        intent = RouteIntent.DIRECT_TOOL,
                        riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                        confidence = 1.0f,
                        language = language,
                        tier = RouterTier.SLASH_COMMAND,
                        latencyMs = elapsedMs,
                        directTool = ToolDispatchSpec("doc_packs_list"),
                        rationale = "List encrypted offline Knowledge Packs",
                    )
                    argRaw.startsWith("remove ", ignoreCase = true) -> {
                        val targetTitle = argRaw.drop(7).trim()
                        if (targetTitle.isEmpty()) return null
                        DecisionRouteResult(
                            intent = RouteIntent.DIRECT_TOOL,
                            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                            confidence = 1.0f,
                            language = language,
                            tier = RouterTier.SLASH_COMMAND,
                            latencyMs = elapsedMs,
                            directTool = ToolDispatchSpec("doc_packs_remove", mapOf("query" to targetTitle)),
                            rationale = "Remove encrypted Knowledge Pack",
                        )
                    }
                    else -> null
                }
            }
            "/forget" -> {
                val query = trimmed.drop(cmd.length).trim()
                if (query.isEmpty()) return null
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec("memory_forget", mapOf("query" to query)),
                    rationale = "Encrypted Second Brain selective erase",
                )
            }
            "/eyes", "/vision" -> {
                val promptArg = trimmed.drop(cmd.length).trim()
                val args = if (promptArg.isNotEmpty()) mapOf("prompt" to promptArg) else emptyMap()
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec("capture_annotated_screen", args),
                    rationale = "Live Dual-Eyes Set-of-Mark capture",
                )
            }
            "/decide" -> {
                val raw = trimmed.drop(cmd.length).trim()
                if (raw.isEmpty()) return null
                val pipeIdx = raw.indexOf('|')
                val mode: String
                val question: String
                val optionsJoined: String
                if (pipeIdx >= 0) {
                    val qPart = raw.substring(0, pipeIdx).trim()
                    val optsPart = raw.substring(pipeIdx + 1)
                    val parsedOpts = optsPart.split(',').map { it.trim() }.filter { it.isNotEmpty() }
                    if (qPart.isEmpty() || parsedOpts.size < 2) return null
                    mode = "choice"
                    question = qPart
                    optionsJoined = parsedOpts.joinToString(",")
                } else if (raw.startsWith("score ", ignoreCase = true)) {
                    val qPart = raw.drop(6).trim()
                    if (qPart.isEmpty()) return null
                    mode = "score"
                    question = qPart
                    optionsJoined = ""
                } else {
                    mode = "yesno"
                    question = raw
                    optionsJoined = ""
                }
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                    confidence = 0.99f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec(
                        "local_decide",
                        mapOf("mode" to mode, "prompt" to question, "options" to optionsJoined),
                    ),
                    rationale = "Instant zero-token decision command",
                )
            }
            "/live" -> {
                val arg = trimmed.drop(cmd.length).trim().lowercase()
                val action = when (arg) {
                    "off", "stop" -> "off"
                    "" -> "toggle"
                    else -> return null
                }
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec("live_voice_toggle", mapOf("action" to action)),
                    rationale = "Oryon Live offline voice toggle",
                )
            }
            "/scribe" -> {
                val arg = trimmed.drop(cmd.length).trim().lowercase()
                val action = when (arg) {
                    "stop", "save", "off" -> "stop"
                    "" -> "toggle"
                    else -> return null
                }
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec("audio_scribe_toggle", mapOf("action" to action)),
                    rationale = "Offline Audio Scribe toggle",
                )
            }
            "/scan" -> {
                val raw = trimmed.drop(cmd.length).trim()
                val firstToken = raw.substringBefore(' ').lowercase()
                val (mode, note) = when (firstToken) {
                    "receipt", "bill", "invoice" -> "receipt" to raw.drop(firstToken.length).trim()
                    "whiteboard", "board", "notes", "diagram" -> "whiteboard" to raw.drop(firstToken.length).trim()
                    "general" -> "general" to raw.drop(firstToken.length).trim()
                    else -> "general" to raw
                }
                val args = buildMap {
                    put("mode", mode)
                    if (note.isNotEmpty()) put("note", note)
                }
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec("camera_vision_check", args),
                    rationale = "Live thermal-guarded camera vision check",
                )
            }
            "/import" -> {
                val raw = trimmed.drop(cmd.length).trim()
                if (raw.isEmpty()) return null
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.EXTERNAL_CONFIRM,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec("model_import_validate", mapOf("raw" to raw)),
                    rationale = "Verify Hugging Face model link / QR before download",
                )
            }
            "/skills" -> {
                val argRaw = trimmed.drop(cmd.length).trim()
                when {
                    argRaw.isEmpty() -> DecisionRouteResult(
                        intent = RouteIntent.DIRECT_TOOL,
                        riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                        confidence = 1.0f,
                        language = language,
                        tier = RouterTier.SLASH_COMMAND,
                        latencyMs = elapsedMs,
                        directTool = ToolDispatchSpec("skill_manage", mapOf("action" to "list")),
                        rationale = "List PQC-encrypted custom skills",
                    )
                    argRaw.startsWith("remove ", ignoreCase = true) -> {
                        val targetId = argRaw.drop(7).trim()
                        if (targetId.isEmpty()) return null
                        DecisionRouteResult(
                            intent = RouteIntent.DIRECT_TOOL,
                            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                            confidence = 1.0f,
                            language = language,
                            tier = RouterTier.SLASH_COMMAND,
                            latencyMs = elapsedMs,
                            directTool = ToolDispatchSpec(
                                "skill_manage",
                                mapOf("action" to "remove", "id" to targetId),
                            ),
                            rationale = "Remove custom skill",
                        )
                    }
                    else -> null
                }
            }
            "/do" -> {
                val goal = trimmed.drop(cmd.length).trim()
                if (goal.isEmpty()) return null
                if (goal.equals("stop", ignoreCase = true) || goal.equals("cancel", ignoreCase = true)) {
                    DecisionRouteResult(
                        intent = RouteIntent.DIRECT_TOOL,
                        riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                        confidence = 1.0f,
                        language = language,
                        tier = RouterTier.SLASH_COMMAND,
                        latencyMs = elapsedMs,
                        directTool = ToolDispatchSpec("autonomous_ui_task", mapOf("action" to "stop")),
                        rationale = "Stop active autonomous UI task",
                    )
                } else {
                    DecisionRouteResult(
                        intent = RouteIntent.DIRECT_TOOL,
                        riskLevel = ActionRiskLevel.EXTERNAL_CONFIRM,
                        confidence = 1.0f,
                        language = language,
                        tier = RouterTier.SLASH_COMMAND,
                        latencyMs = elapsedMs,
                        directTool = ToolDispatchSpec(
                            "autonomous_ui_task",
                            mapOf("action" to "start", "goal" to goal),
                        ),
                        rationale = "Autonomous cross-app UI task (requires confirmation & stops before Pay)",
                    )
                }
            }
            "/lora" -> {
                val argRaw = trimmed.drop(cmd.length).trim()
                when {
                    argRaw.isEmpty() || argRaw.equals("status", ignoreCase = true) -> DecisionRouteResult(
                        intent = RouteIntent.DIRECT_TOOL,
                        riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                        confidence = 1.0f,
                        language = language,
                        tier = RouterTier.SLASH_COMMAND,
                        latencyMs = elapsedMs,
                        directTool = ToolDispatchSpec("lora_manage", mapOf("action" to "status")),
                        rationale = "Inspect active native LoRA cartridge",
                    )
                    argRaw.equals("unload", ignoreCase = true) || argRaw.equals("off", ignoreCase = true) ->
                        DecisionRouteResult(
                            intent = RouteIntent.DIRECT_TOOL,
                            riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                            confidence = 1.0f,
                            language = language,
                            tier = RouterTier.SLASH_COMMAND,
                            latencyMs = elapsedMs,
                            directTool = ToolDispatchSpec("lora_manage", mapOf("action" to "unload")),
                            rationale = "Unload active native LoRA cartridge",
                        )
                    else -> DecisionRouteResult(
                        intent = RouteIntent.DIRECT_TOOL,
                        riskLevel = ActionRiskLevel.SAFE_REVERSIBLE,
                        confidence = 1.0f,
                        language = language,
                        tier = RouterTier.SLASH_COMMAND,
                        latencyMs = elapsedMs,
                        directTool = ToolDispatchSpec("lora_manage", mapOf("action" to "load", "path" to argRaw)),
                        rationale = "Hot-swap native ORYLORA1 LoRA cartridge",
                    )
                }
            }
            "/bench" -> {
                val arg = trimmed.drop(cmd.length).trim().lowercase()
                val action = when (arg) {
                    "", "run" -> "run"
                    "status" -> "status"
                    else -> return null
                }
                DecisionRouteResult(
                    intent = RouteIntent.DIRECT_TOOL,
                    riskLevel = ActionRiskLevel.SAFE_READ_ONLY,
                    confidence = 1.0f,
                    language = language,
                    tier = RouterTier.SLASH_COMMAND,
                    latencyMs = elapsedMs,
                    directTool = ToolDispatchSpec("silicon_bench", mapOf("action" to action)),
                    rationale = "Silicon PQC & thermal benchmark",
                )
            }
            else -> null
        }
    }

    private fun parseBooleanStateArg(arg: String): String? = when (arg) {
        "on", "true", "1", "chalu", "चालू" -> "true"
        "off", "false", "0", "band", "बंद" -> "false"
        else -> null
    }
}
