package com.oryon.ai.server

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL

class LocalEdgeServerTest {

    private data class HttpResp(val code: Int, val body: String)

    private fun request(
        port: Int,
        method: String,
        path: String,
        token: String? = null,
        jsonBody: String? = null,
    ): HttpResp {
        val url = URL("http://127.0.0.1:$port$path")
        val conn = (url.openConnection() as HttpURLConnection).apply {
            requestMethod = method
            connectTimeout = 5000
            readTimeout = 5000
            if (token != null) {
                setRequestProperty("Authorization", "Bearer $token")
            }
            if (jsonBody != null) {
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
                outputStream.use { it.write(jsonBody.toByteArray(Charsets.UTF_8)) }
            }
        }
        val code = conn.responseCode
        val stream = if (code >= 400) conn.errorStream else conn.inputStream
        val body = stream?.use { BufferedReader(InputStreamReader(it, Charsets.UTF_8)).readText() }.orEmpty()
        conn.disconnect()
        return HttpResp(code, body)
    }

    @Test
    fun edgeServerEnforcesBearerAuthOpenAiSchemaAndReadOnlyMcpStrictAllowlist() {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        var chatCalls = 0
        var thermalCritical = false
        val server = LocalEdgeServer(
            scope = scope,
            activeModelProvider = { "gemma-4-E2B-sm8750.litertlm" to "Hexagon HTP V79" },
            completeChat = { prompt, maxTok ->
                chatCalls++
                "Echo ($maxTok): $prompt"
            },
            readDeviceStatus = { """{"battery_percent":88,"thermal_status":"Nominal"}""" },
            recallSecondBrain = { query, topK -> """{"query":"$query","top_k":$topK,"hits":[]}""" },
            isThermalCritical = { thermalCritical },
        )

        try {
            val port = server.start(port = 0, allowLan = false)
            assertTrue(port > 0)
            assertTrue(server.isRunning)
            assertEquals(64, server.bearerToken.length)
            assertFalse(EdgeServerAuth.isAuthorized(null, server.bearerToken))
            assertFalse(EdgeServerAuth.isAuthorized("Bearer wrong", server.bearerToken))
            assertTrue(EdgeServerAuth.isAuthorized("bearer ${server.bearerToken}", server.bearerToken))

            // 1. /health accessible without auth
            val health = request(port, "GET", "/health")
            assertEquals(200, health.code)
            assertEquals("ok", JSONObject(health.body).getString("status"))

            // 2. Protected routes reject missing & invalid Bearer token with 401
            assertEquals(401, request(port, "GET", "/v1/models").code)
            assertEquals(401, request(port, "GET", "/v1/models", token = "bad_token").code)
            assertEquals(401, request(port, "GET", "/mcp/tools", token = "bad_token").code)

            // 3. Valid Bearer token serves /v1/models and /v1/chat/completions
            val token = server.bearerToken
            val models = request(port, "GET", "/v1/models", token = token)
            assertEquals(200, models.code)
            val modelId = JSONObject(models.body).getJSONArray("data").getJSONObject(0).getString("id")
            assertEquals("gemma-4-E2B-sm8750.litertlm", modelId)

            val chatReq = JSONObject()
                .put("max_tokens", 128)
                .put(
                    "messages",
                    JSONArray().put(JSONObject().put("role", "user").put("content", "Hello Oryon")),
                )
                .toString()
            val chat = request(port, "POST", "/v1/chat/completions", token = token, jsonBody = chatReq)
            assertEquals(200, chat.code)
            val assistantMsg = JSONObject(chat.body)
                .getJSONArray("choices")
                .getJSONObject(0)
                .getJSONObject("message")
                .getString("content")
            assertTrue(assistantMsg.contains("Hello Oryon"))
            assertEquals(1, chatCalls)

            // 4. /mcp/tools lists ONLY read-only safe tools
            val mcpTools = request(port, "GET", "/mcp/tools", token = token)
            assertEquals(200, mcpTools.code)
            val toolsArr = JSONObject(mcpTools.body).getJSONArray("tools")
            val toolNames = (0 until toolsArr.length()).map { toolsArr.getJSONObject(it).getString("name") }.toSet()
            assertEquals(setOf("get_device_status", "second_brain_recall"), toolNames)

            // 5. Read-only MCP tools succeed
            val statusCall = request(
                port,
                "POST",
                "/mcp/call",
                token = token,
                jsonBody = """{"name":"get_device_status","arguments":{}}""",
            )
            assertEquals(200, statusCall.code)
            assertTrue(statusCall.body.contains("battery_percent"))

            val recallCall = request(
                port,
                "POST",
                "/mcp/call",
                token = token,
                jsonBody = """{"name":"second_brain_recall","arguments":{"query":"flight","top_k":3}}""",
            )
            assertEquals(200, recallCall.code)
            assertTrue(recallCall.body.contains("flight"))

            // 6. Mutating tools strictly forbidden with 403
            val forbiddenTools = listOf(
                "click_element",
                "type_text",
                "open_app",
                "prepare_sms_draft",
                "set_alarm",
                "set_do_not_disturb",
                "toggle_flashlight",
            )
            for (badTool in forbiddenTools) {
                val res = request(
                    port,
                    "POST",
                    "/mcp/call",
                    token = token,
                    jsonBody = """{"name":"$badTool","arguments":{}}""",
                )
                assertEquals("Expected 403 for network MCP tool $badTool", 403, res.code)
            }

            // 7. Critical thermal guard blocks /v1/chat/completions with 503 while read-only MCP stays up
            thermalCritical = true
            val thermalRes = request(port, "POST", "/v1/chat/completions", token = token, jsonBody = chatReq)
            assertEquals(503, thermalRes.code)
            assertEquals(200, request(port, "POST", "/mcp/call", token = token, jsonBody = """{"name":"get_device_status"}""").code)

            // 8. Token rotation immediately revokes old Bearer token
            val newToken = server.rotateToken()
            assertNotEquals(token, newToken)
            assertEquals(401, request(port, "GET", "/v1/models", token = token).code)
            assertEquals(200, request(port, "GET", "/v1/models", token = newToken).code)
        } finally {
            server.stop()
            assertFalse(server.isRunning)
            scope.cancel()
        }
    }
}
