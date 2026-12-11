package com.oryon.ai.server

import com.oryon.ai.crypto.InMemoryTestRootSealer
import com.oryon.ai.crypto.OryonPqcEnvelopeCipher
import com.oryon.ai.crypto.OryonPqcKeyManager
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
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.Socket
import java.net.URL
import java.util.Base64

class LocalEdgeServerTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private data class HttpResp(val code: Int, val body: String, val pqcHeader: String? = null)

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
        val pqcHeader = conn.getHeaderField("X-Oryon-PQC-Suite")
        val stream = if (code >= 400) conn.errorStream else conn.inputStream
        val body = stream?.use { BufferedReader(InputStreamReader(it, Charsets.UTF_8)).readText() }.orEmpty()
        conn.disconnect()
        return HttpResp(code, body, pqcHeader)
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

    @Test
    fun enforcesStrictHeaderFramingPqcLanTunnelAndSlowlorisCap() {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        val km = OryonPqcKeyManager(File(tempFolder.root, "edge_id.bin"), InMemoryTestRootSealer())
        val pqcCipher = OryonPqcEnvelopeCipher(km)
        var requirePqcOnLan = false

        val server = LocalEdgeServer(
            scope = scope,
            activeModelProvider = { "gemma-4-E2B-sm8750.litertlm" to "Hexagon HTP V79" },
            completeChat = { prompt, _ -> "PQC reply: $prompt" },
            readDeviceStatus = { """{"battery_percent":91,"thermal_status":"Nominal"}""" },
            recallSecondBrain = { query, topK -> """{"query":"$query","top_k":$topK,"hits":[]}""" },
            pqcCipher = pqcCipher,
            requirePqcOnLan = { requirePqcOnLan },
        )

        val slowlorisSockets = mutableListOf<Socket>()
        try {
            val port = server.start(port = 0, allowLan = true)
            val token = server.bearerToken

            // 1. Truncated headers without \r\n\r\n must fail fast with 400 Bad Request
            Socket("127.0.0.1", port).use { raw ->
                raw.soTimeout = 5000
                raw.getOutputStream().write("GET /health HTTP/1.1\r\nHost: localhost\r\n".toByteArray(Charsets.US_ASCII))
                raw.getOutputStream().flush()
                raw.shutdownOutput()
                val firstLine = BufferedReader(InputStreamReader(raw.getInputStream(), Charsets.UTF_8)).readLine().orEmpty()
                assertTrue("Expected 400 Bad Request on truncated headers, got: $firstLine", firstLine.contains("400"))
            }

            // 2. /v1/pqc/public-key exposes PQC suite header and 1184-byte ML-KEM-768 key
            val pkResp = request(port, "GET", "/v1/pqc/public-key", token = token)
            assertEquals(200, pkResp.code)
            assertEquals(OryonPqcKeyManager.SUITE_NAME, pkResp.pqcHeader)
            val pkJson = JSONObject(pkResp.body)
            val serverEk = Base64.getDecoder().decode(pkJson.getString("public_key_b64"))
            assertEquals(1184, serverEk.size)

            // 3. Plaintext LAN call returns 426 when requirePqcOnLan=true; PQC without reply key returns 400; bidirectional PQC succeeds
            requirePqcOnLan = true
            val cleartextMcp = request(
                port,
                "POST",
                "/mcp/call",
                token = token,
                jsonBody = """{"name":"get_device_status","arguments":{}}""",
            )
            assertEquals(426, cleartextMcp.code)

            val oneWayPayload = JSONObject()
                .put("path", "/mcp/call")
                .put("body", JSONObject().put("name", "get_device_status").put("arguments", JSONObject()))
                .toString()
            val oneWayEnv = OryonPqcEnvelopeCipher.encryptToPublicKey(
                serverEk,
                oneWayPayload.toByteArray(Charsets.UTF_8),
                LocalEdgeServer.PQC_LAN_DOMAIN,
            )
            val missingReplyKeyResp = request(
                port,
                "POST",
                "/v1/pqc/envelope",
                token = token,
                jsonBody = JSONObject().put("envelope_b64", Base64.getEncoder().encodeToString(oneWayEnv)).toString(),
            )
            assertEquals(400, missingReplyKeyResp.code)

            // Full bidirectional ML-KEM-768 LAN encryption with client ephemeral reply key
            val clientKm = OryonPqcKeyManager(File(tempFolder.root, "client_reply_id.bin"), InMemoryTestRootSealer())
            val clientCipher = OryonPqcEnvelopeCipher(clientKm)
            val clientReplyEkB64 = Base64.getEncoder().encodeToString(clientCipher.publicKeyBytes())

            val allowedPayload = JSONObject()
                .put("path", "/mcp/call")
                .put("reply_public_key_b64", clientReplyEkB64)
                .put("body", JSONObject().put("name", "get_device_status").put("arguments", JSONObject()))
                .toString()
            val encEnvelope = OryonPqcEnvelopeCipher.encryptToPublicKey(
                serverEk,
                allowedPayload.toByteArray(Charsets.UTF_8),
                LocalEdgeServer.PQC_LAN_DOMAIN,
            )
            val envReq = JSONObject().put("envelope_b64", Base64.getEncoder().encodeToString(encEnvelope)).toString()
            val envResp = request(port, "POST", "/v1/pqc/envelope", token = token, jsonBody = envReq)
            assertEquals(200, envResp.code)
            assertFalse("Wire response must not leak plaintext battery_percent", envResp.body.contains("battery_percent"))
            val wireJson = JSONObject(envResp.body)
            val respEnvBytes = Base64.getDecoder().decode(wireJson.getString("envelope_b64"))
            val decryptedWire = JSONObject(
                clientCipher.decrypt(respEnvBytes, LocalEdgeServer.PQC_LAN_DOMAIN).toString(Charsets.UTF_8),
            )
            assertEquals(200, decryptedWire.getInt("status"))
            assertTrue(decryptedWire.getJSONObject("body").toString().contains("battery_percent"))

            // 4. PQC envelope still enforces strict read-only MCP allowlist (403 inside encrypted reply on mutating tool)
            val forbiddenPayload = JSONObject()
                .put("path", "/mcp/call")
                .put("reply_public_key_b64", clientReplyEkB64)
                .put("body", JSONObject().put("name", "toggle_flashlight").put("arguments", JSONObject()))
                .toString()
            val forbiddenEnv = OryonPqcEnvelopeCipher.encryptToPublicKey(
                serverEk,
                forbiddenPayload.toByteArray(Charsets.UTF_8),
                LocalEdgeServer.PQC_LAN_DOMAIN,
            )
            val forbiddenResp = request(
                port,
                "POST",
                "/v1/pqc/envelope",
                token = token,
                jsonBody = JSONObject().put("envelope_b64", Base64.getEncoder().encodeToString(forbiddenEnv)).toString(),
            )
            assertEquals(200, forbiddenResp.code)
            val forbiddenDecrypted = JSONObject(
                clientCipher.decrypt(
                    Base64.getDecoder().decode(JSONObject(forbiddenResp.body).getString("envelope_b64")),
                    LocalEdgeServer.PQC_LAN_DOMAIN,
                ).toString(Charsets.UTF_8),
            )
            assertEquals(403, forbiddenDecrypted.getInt("status"))

            // 5. Connection cap (8 permits) rejects excess stalled clients with 503
            repeat(LocalEdgeServer.MAX_CONCURRENT_CONNECTIONS) {
                val stalled = Socket("127.0.0.1", port)
                stalled.soTimeout = 5000
                stalled.getOutputStream().write("GET /".toByteArray(Charsets.US_ASCII))
                stalled.getOutputStream().flush()
                slowlorisSockets.add(stalled)
            }
            Thread.sleep(150)
            var overflowCodeLine = ""
            repeat(3) {
                if (!overflowCodeLine.contains("503")) {
                    Socket("127.0.0.1", port).use { excess ->
                        excess.soTimeout = 3000
                        excess.getOutputStream().write("GET /health HTTP/1.1\r\n\r\n".toByteArray(Charsets.US_ASCII))
                        excess.getOutputStream().flush()
                        overflowCodeLine = BufferedReader(InputStreamReader(excess.getInputStream(), Charsets.UTF_8))
                            .readLine()
                            .orEmpty()
                    }
                }
            }
            assertTrue("Expected 503 Service Unavailable beyond connection cap, got: $overflowCodeLine", overflowCodeLine.contains("503"))
        } finally {
            slowlorisSockets.forEach { runCatching { it.close() } }
            server.stop()
            scope.cancel()
        }
    }
}
