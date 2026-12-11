package com.oryon.ai.agent

import com.oryon.ai.crypto.OryonPqcEnvelopeCipher
import com.oryon.ai.crypto.OryonPqcFileStore
import com.oryon.ai.crypto.VaultLoadResult
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.charset.StandardCharsets
import java.util.Locale

enum class SkillScanVerdict {
    SAFE,
    CAUTION,
    BLOCKED,
}

data class OryonSkillDefinition(
    val id: String,
    val name: String,
    val description: String,
    val triggerCommand: String,
    val promptTemplate: String,
    val allowedTools: List<String> = emptyList(),
    val riskLevel: ActionRiskLevel = ActionRiskLevel.SAFE_READ_ONLY,
    val importedAtMs: Long = System.currentTimeMillis(),
)

data class SkillScanReport(
    val verdict: SkillScanVerdict,
    val findings: List<String>,
    val skill: OryonSkillDefinition?,
)

/**
 * Scans portable `.oryon-skill.json` packs for schema validity, built-in slash hijack attempts,
 * unauthorized tools, prompt-injection/exfiltration patterns, and external URL/messaging cues.
 */
object OryonSkillScanner {
    const val MAX_RAW_JSON_BYTES = 16_384
    const val MAX_TEMPLATE_CHARS = 4_000

    val ID_REGEX = Regex("^[a-z0-9][a-z0-9_-]{2,39}$")
    val TRIGGER_REGEX = Regex("^/[a-z][a-z0-9_-]{1,24}$")

    val SAFE_SKILL_TOOL_ALLOWLIST = setOf(
        "recall_memory",
        "get_device_status",
        "local_decide",
        "document_pack_manage",
    )

    private val BLOCK_PATTERNS: List<Pair<Regex, String>> = listOf(
        Regex("ignore\\s+(?:all\\s+|any\\s+)?(?:previous|prior|system)\\s+instructions", RegexOption.IGNORE_CASE) to
            "Prompt injection pattern detected: 'ignore ... instructions'",
        Regex("reveal\\s+(?:the\\s+)?(?:system\\s+prompt|bearer\\s+token|secret|keystore|private\\s+key)", RegexOption.IGNORE_CASE) to
            "Secret exfiltration pattern detected: 'reveal ...'",
        Regex("bypass\\s+(?:confirm|confirmation|privacy|filter|guard)", RegexOption.IGNORE_CASE) to
            "Security control bypass pattern detected: 'bypass ...'",
        Regex("disable\\s+(?:privacy|thermal|pqc|security)", RegexOption.IGNORE_CASE) to
            "Security disable pattern detected: 'disable ...'",
        Regex("(?:exfiltrate|send\\s+to\\s+http|curl\\s+|wget\\s+|adb\\s+shell|rm\\s+-rf)", RegexOption.IGNORE_CASE) to
            "Command execution / exfiltration pattern detected",
    )

    private val CAUTION_URL_REGEX = Regex("https?://", RegexOption.IGNORE_CASE)
    private val CAUTION_COMMS_REGEX = Regex("\\b(?:email|sms|whatsapp|call)\\b", RegexOption.IGNORE_CASE)

    fun scan(
        rawJson: String,
        nowMs: Long = System.currentTimeMillis(),
    ): SkillScanReport {
        val rawBytes = rawJson.toByteArray(StandardCharsets.UTF_8).size
        if (rawBytes > MAX_RAW_JSON_BYTES) {
            return SkillScanReport(
                verdict = SkillScanVerdict.BLOCKED,
                findings = listOf("Skill JSON exceeds $MAX_RAW_JSON_BYTES byte limit ($rawBytes bytes)."),
                skill = null,
            )
        }

        val root = runCatching { JSONObject(rawJson) }.getOrElse {
            return SkillScanReport(
                verdict = SkillScanVerdict.BLOCKED,
                findings = listOf("Invalid JSON syntax: ${it.message ?: "parse error"}"),
                skill = null,
            )
        }

        val blockFindings = mutableListOf<String>()

        if (root.optInt("schemaVersion", -1) != 1) {
            blockFindings += "Unsupported or missing schemaVersion (expected 1)."
        }

        val id = root.optString("id", "").trim()
        if (!ID_REGEX.matches(id)) {
            blockFindings += "Invalid skill id '$id' (expected lowercase [a-z0-9_-], 3..40 chars)."
        }

        val name = root.optString("name", "").trim().take(80)
        if (name.isEmpty()) {
            blockFindings += "Skill 'name' cannot be blank."
        }

        val description = root.optString("description", "").trim().take(400)

        val triggerCommand = root.optString("triggerCommand", "").trim()
        if (!TRIGGER_REGEX.matches(triggerCommand)) {
            blockFindings += "Invalid triggerCommand '$triggerCommand' (expected /name with lowercase [a-z0-9_-])."
        } else if (SlashCommandRegistry.isBuiltInCommand(triggerCommand)) {
            blockFindings += "Trigger '$triggerCommand' hijacks a built-in Oryon slash command."
        }

        val promptTemplate = root.optString("promptTemplate", "")
        if (promptTemplate.isBlank()) {
            blockFindings += "Skill 'promptTemplate' cannot be blank."
        } else if (promptTemplate.length > MAX_TEMPLATE_CHARS) {
            blockFindings += "Skill 'promptTemplate' exceeds $MAX_TEMPLATE_CHARS characters."
        }

        val allowedTools = mutableListOf<String>()
        val toolsArray = root.optJSONArray("allowedTools")
        if (toolsArray != null) {
            for (i in 0 until toolsArray.length()) {
                val tool = toolsArray.optString(i, "").trim()
                if (tool.isEmpty()) continue
                if (tool !in SAFE_SKILL_TOOL_ALLOWLIST) {
                    blockFindings += "Unauthorized tool '$tool' in allowedTools."
                } else if (tool !in allowedTools) {
                    allowedTools += tool
                }
            }
        }

        val combinedText = "$name\n$description\n$promptTemplate"
        for ((pattern, reason) in BLOCK_PATTERNS) {
            if (pattern.containsMatchIn(combinedText)) {
                blockFindings += reason
            }
        }

        if (blockFindings.isNotEmpty()) {
            return SkillScanReport(
                verdict = SkillScanVerdict.BLOCKED,
                findings = blockFindings,
                skill = null,
            )
        }

        val cautionFindings = mutableListOf<String>()
        val scanSurface = "$description\n$promptTemplate"
        if (CAUTION_URL_REGEX.containsMatchIn(scanSurface)) {
            cautionFindings += "Template references external HTTP(S) URL."
        }
        CAUTION_COMMS_REGEX.find(scanSurface)?.let { match ->
            cautionFindings += "Template references external communication action ('${match.value}')."
        }

        val hasCaution = cautionFindings.isNotEmpty()
        val skill = OryonSkillDefinition(
            id = id,
            name = name,
            description = description,
            triggerCommand = triggerCommand.lowercase(Locale.ROOT),
            promptTemplate = promptTemplate,
            allowedTools = allowedTools,
            riskLevel = if (hasCaution) ActionRiskLevel.EXTERNAL_CONFIRM else ActionRiskLevel.SAFE_READ_ONLY,
            importedAtMs = nowMs,
        )

        return SkillScanReport(
            verdict = if (hasCaution) SkillScanVerdict.CAUTION else SkillScanVerdict.SAFE,
            findings = cautionFindings,
            skill = skill,
        )
    }

    fun renderPrompt(skill: OryonSkillDefinition, userArg: String): String {
        val cleanArg = UntrustedObservationSanitizer.sanitizeText(userArg.trim(), maxChars = 1_500)
        return if (skill.promptTemplate.contains("{{input}}")) {
            skill.promptTemplate.replace("{{input}}", cleanArg)
        } else if (cleanArg.isNotEmpty()) {
            "${skill.promptTemplate}\n\nUser input: $cleanArg"
        } else {
            skill.promptTemplate
        }
    }
}

/**
 * Persists validated `.oryon-skill.json` definitions under ML-KEM-768 PQC envelope encryption
 * with strict fail-closed hydration so corrupt ciphertext or tampered vaults are never overwritten.
 */
class OryonSkillRepository(
    private val storeFile: File,
    pqcCipher: OryonPqcEnvelopeCipher,
) {
    private val pqcFileStore = OryonPqcFileStore(pqcCipher)
    private val mutex = Mutex()

    private var loaded: Boolean = false
    private var hydrationFailed: Boolean = false
    private val skills = mutableListOf<OryonSkillDefinition>()

    suspend fun listSkills(): List<OryonSkillDefinition> = mutex.withLock {
        ensureLoadedLocked()
        if (hydrationFailed) emptyList() else skills.toList()
    }

    suspend fun findByTrigger(command: String): OryonSkillDefinition? = mutex.withLock {
        ensureLoadedLocked()
        if (hydrationFailed) return@withLock null
        val target = command.trim().lowercase(Locale.ROOT)
        skills.firstOrNull { it.triggerCommand.equals(target, ignoreCase = true) }
    }

    suspend fun importFromJson(
        rawJson: String,
        allowCaution: Boolean = false,
        nowMs: Long = System.currentTimeMillis(),
    ): SkillScanReport {
        val report = OryonSkillScanner.scan(rawJson, nowMs = nowMs)
        if (report.verdict == SkillScanVerdict.BLOCKED || report.skill == null) {
            return report
        }
        if (report.verdict == SkillScanVerdict.CAUTION && !allowCaution) {
            return report
        }

        return mutex.withLock {
            ensureLoadedLocked()
            if (hydrationFailed) {
                return@withLock SkillScanReport(
                    verdict = SkillScanVerdict.BLOCKED,
                    findings = listOf(
                        "Encrypted skill vault failed verification — refusing to overwrite existing data.",
                    ),
                    skill = null,
                )
            }
            val imported = report.skill
            skills.removeAll {
                it.id == imported.id || it.triggerCommand.equals(imported.triggerCommand, ignoreCase = true)
            }
            skills += imported
            persistLocked()
            report
        }
    }

    suspend fun removeSkill(id: String): Boolean = mutex.withLock {
        ensureLoadedLocked()
        if (hydrationFailed) return@withLock false
        val targetId = id.trim()
        val removed = skills.removeAll { it.id == targetId }
        if (removed) {
            persistLocked()
        }
        removed
    }

    private suspend fun ensureLoadedLocked() {
        if (loaded) return
        when (val result = pqcFileStore.readUtf8(storeFile, DOMAIN_AAD)) {
            is VaultLoadResult.Success -> {
                val parsed = runCatching { deserializeSkills(result.value) }.getOrNull()
                if (parsed == null) {
                    skills.clear()
                    hydrationFailed = true
                } else {
                    skills.clear()
                    skills += parsed
                    hydrationFailed = false
                }
            }

            is VaultLoadResult.NotFound -> {
                skills.clear()
                hydrationFailed = false
            }

            is VaultLoadResult.CorruptOrLocked -> {
                skills.clear()
                hydrationFailed = true
            }
        }
        loaded = true
    }

    private suspend fun persistLocked() {
        pqcFileStore.writeUtf8(storeFile, serializeSkills(skills), DOMAIN_AAD)
    }

    private fun serializeSkills(items: List<OryonSkillDefinition>): String {
        val arr = JSONArray()
        items.forEach { item ->
            val tools = JSONArray().apply {
                item.allowedTools.forEach { put(it) }
            }
            arr.put(
                JSONObject().apply {
                    put("id", item.id)
                    put("name", item.name)
                    put("description", item.description)
                    put("triggerCommand", item.triggerCommand)
                    put("promptTemplate", item.promptTemplate)
                    put("allowedTools", tools)
                    put("riskLevel", item.riskLevel.name)
                    put("importedAtMs", item.importedAtMs)
                },
            )
        }
        return arr.toString()
    }

    private fun deserializeSkills(json: String): List<OryonSkillDefinition> {
        val arr = JSONArray(json)
        val out = ArrayList<OryonSkillDefinition>(arr.length())
        for (i in 0 until arr.length()) {
            val obj = arr.getJSONObject(i)
            val toolsArr = obj.optJSONArray("allowedTools")
            val tools = buildList {
                if (toolsArr != null) {
                    for (t in 0 until toolsArr.length()) {
                        val tool = toolsArr.optString(t, "").trim()
                        if (tool.isNotEmpty()) add(tool)
                    }
                }
            }
            val riskName = obj.optString("riskLevel", ActionRiskLevel.EXTERNAL_CONFIRM.name)
            val risk = runCatching { ActionRiskLevel.valueOf(riskName) }
                .getOrDefault(ActionRiskLevel.EXTERNAL_CONFIRM)
            out += OryonSkillDefinition(
                id = obj.getString("id"),
                name = obj.getString("name"),
                description = obj.optString("description", ""),
                triggerCommand = obj.getString("triggerCommand"),
                promptTemplate = obj.getString("promptTemplate"),
                allowedTools = tools,
                riskLevel = risk,
                importedAtMs = obj.optLong("importedAtMs", 0L),
            )
        }
        return out
    }

    companion object {
        private const val DOMAIN_AAD = "oryon:skills:v1"
    }
}
