package com.oryon.ai.server

import com.oryon.ai.crypto.OryonPqcEnvelopeCipher
import com.oryon.ai.crypto.OryonPqcKeyManager
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketException
import java.util.Base64

/**
 * Authenticated local OpenAI-compatible (`/v1/models`, `/v1/chat/completions`), strictly
 * read-only MCP (`/mcp/tools`, `/mcp/call`), and post-quantum encrypted LAN tunnel
 * (`/v1/pqc/public-key`, `/v1/pqc/envelope`) HTTP/1.1 Edge Node bound to `127.0.0.1:11435`
 * by default (or optional `0.0.0.0:11435` over USB-C/LAN when explicitly toggled by user).
 */
class LocalEdgeServer(
    private val scope: CoroutineScope,
    private val activeModelProvider: () -> Pair<String, String>, // (modelId, backendName)
    private val completeChat: suspend (prompt: String, maxTokens: Int) -> String,
    private val readDeviceStatus: suspend () -> String,
    private val recallSecondBrain: suspend (query: String, topK: Int) -> String,
    private val isThermalCritical: () -> Boolean = { false },
    private val pqcCipher: OryonPqcEnvelopeCipher? = null,
    private val requirePqcOnLan: () -> Boolean = { false },
) {
    companion object {
        const val DEFAULT_PORT = 11435
        const val MAX_BODY_BYTES = 64 * 1024
        const val MAX_HEADER_BYTES = 16 * 1024
        const val MAX_CONCURRENT_CONNECTIONS = 8
        const val PQC_LAN_DOMAIN = "oryon:edge_lan:v1"
        val allowedReadOnlyMcpTools = setOf("get_device_status", "second_brain_recall")
    }

    // Semaphore(1) avoids ReentrantLock thread-ownership crashes across coroutines.
    private val inferenceGate = Semaphore(permits = 1)
    private val connectionSlots = Semaphore(permits = MAX_CONCURRENT_CONNECTIONS)

    @Volatile
    private var serverSocket: ServerSocket? = null

    @Volatile
    private var acceptJob: Job? = null

    @Volatile
    var bearerToken: String = EdgeServerAuth.generateBearerToken()
        private set

    @Volatile
    var allowLanBind: Boolean = false
        private set

    val isRunning: Boolean
        get() = serverSocket?.isClosed == false

    val boundPort: Int
        get() = serverSocket?.localPort ?: -1

    fun updateBearerToken(token: String) {
        val clean = token.trim()
        if (clean.isNotEmpty()) {
            bearerToken = clean
        }
    }

    fun rotateToken(): String {
        bearerToken = EdgeServerAuth.generateBearerToken()
        return bearerToken
    }

    fun start(port: Int = DEFAULT_PORT, allowLan: Boolean = false): Int {
        stop()
        val bindAddr = if (allowLan) {
            InetAddress.getByName("0.0.0.0")
        } else {
            InetAddress.getByName("127.0.0.1")
        }
        val socket = ServerSocket(port, 16, bindAddr)
        allowLanBind = allowLan
        serverSocket = socket
        acceptJob = scope.launch(Dispatchers.IO) {
            while (isActive && !socket.isClosed) {
                val client = try {
                    socket.accept()
                } catch (_: SocketException) {
                    break
                } catch (_: Throwable) {
                    continue
                }
                if (!connectionSlots.tryAcquire()) {
                    try {
                        client.getOutputStream().write(
                            "HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 23\r\n\r\nToo many connections\r\n"
                                .toByteArray(Charsets.US_ASCII),
                        )
                    } catch (_: Throwable) {
                    } finally {
                        runCatching { client.close() }
                    }
                    continue
                }
                launch(Dispatchers.IO) {
                    try {
                        handleClient(client)
                    } catch (ce: CancellationException) {
                        throw ce
                    } catch (_: Throwable) {
                        // Drop malformed client connections without disrupting accept loop.
                    } finally {
                        connectionSlots.release()
                    }
                }
            }
        }
        return socket.localPort
    }

    fun stop() {
        acceptJob?.cancel()
        acceptJob = null
        runCatching { serverSocket?.close() }
        serverSocket = null
        allowLanBind = false
    }

    private suspend fun handleClient(socket: Socket) {
        socket.use { client ->
            client.soTimeout = 15_000
            val input = BufferedInputStream(client.getInputStream())
            val output = BufferedOutputStream(client.getOutputStream())

            val headerText = readHeaders(input)
            if (headerText == null) {
                runCatching {
                    writeJson(output, 400, JSONObject().put("error", "Malformed or truncated HTTP headers"))
                }
                return
            }
            val lines = headerText.split("\r\n")
            val reqLine = lines.firstOrNull()?.split(" ") ?: return
            if (reqLine.size < 2) {
                writeJson(output, 400, JSONObject().put("error", "Malformed HTTP request line"))
                return
            }
            val method = reqLine[0].uppercase()
            val path = reqLine[1].substringBefore("?")

            val headers = lines.drop(1).mapNotNull { line ->
                val idx = line.indexOf(':')
                if (idx <= 0) null
                else line.substring(0, idx).trim().lowercase() to line.substring(idx + 1).trim()
            }.toMap()

            if (method == "GET" && path == "/health") {
                writeJson(output, 200, JSONObject().put("status", "ok").put("app", "Oryon AI"))
                return
            }

            if (!EdgeServerAuth.isAuthorized(headers["authorization"], bearerToken)) {
                writeJson(output, 401, JSONObject().put("error", "Unauthorized"))
                return
            }

            val rawLength = headers["content-length"]?.trim()
            val contentLength = if (rawLength != null) {
                val parsed = rawLength.toLongOrNull()
                if (parsed == null || parsed < 0L) {
                    writeJson(output, 400, JSONObject().put("error", "Invalid Content-Length"))
                    return
                }
                if (parsed > MAX_BODY_BYTES.toLong()) {
                    writeJson(output, 413, JSONObject().put("error", "Payload too large"))
                    return
                }
                parsed.toInt()
            } else {
                0
            }

            val bodyBytes = if (contentLength > 0) readExact(input, contentLength) else ByteArray(0)
            val bodyStr = bodyBytes.toString(Charsets.UTF_8)

            if (allowLanBind &&
                requirePqcOnLan() &&
                method == "POST" &&
                (path == "/v1/chat/completions" || path == "/mcp/call")
            ) {
                writeJson(
                    output,
                    426,
                    JSONObject().put("error", "LAN mode requires ML-KEM-768 encrypted /v1/pqc/envelope"),
                )
                return
            }

            when {
                method == "GET" && path == "/v1/models" -> {
                    val (modelId, backend) = activeModelProvider()
                    val data = JSONArray().put(
                        JSONObject()
                            .put("id", modelId)
                            .put("object", "model")
                            .put("owned_by", "oryon-ai")
                            .put("backend", backend),
                    )
                    writeJson(output, 200, JSONObject().put("object", "list").put("data", data))
                }
                method == "GET" && path == "/v1/pqc/public-key" -> {
                    if (pqcCipher == null) {
                        writeJson(output, 503, JSONObject().put("error", "PQC suite unavailable"))
                        return
                    }
                    val ekB64 = Base64.getEncoder().encodeToString(pqcCipher.publicKeyBytes())
                    writeJson(
                        output,
                        200,
                        JSONObject()
                            .put("suite", OryonPqcKeyManager.SUITE_NAME)
                            .put("public_key_b64", ekB64),
                    )
                }
                method == "POST" && path == "/v1/pqc/envelope" -> handlePqcEnvelope(bodyStr, output)
                method == "POST" && path == "/v1/chat/completions" -> {
                    val (code, json) = executeChatCompletion(bodyStr)
                    writeJson(output, code, json)
                }
                method == "GET" && path == "/mcp/tools" -> {
                    val tools = JSONArray()
                        .put(JSONObject().put("name", "get_device_status").put("readOnly", true))
                        .put(JSONObject().put("name", "second_brain_recall").put("readOnly", true))
                    writeJson(output, 200, JSONObject().put("tools", tools))
                }
                method == "POST" && path == "/mcp/call" -> {
                    val (code, json) = executeMcpCall(bodyStr)
                    writeJson(output, code, json)
                }
                else -> writeJson(output, 404, JSONObject().put("error", "Not found"))
            }
        }
    }

    private suspend fun handlePqcEnvelope(bodyStr: String, output: BufferedOutputStream) {
        val cipher = pqcCipher
        if (cipher == null) {
            writeJson(output, 503, JSONObject().put("error", "PQC suite unavailable"))
            return
        }
        val req = runCatching { JSONObject(bodyStr) }.getOrNull()
        if (req == null) {
            writeJson(output, 400, JSONObject().put("error", "Invalid JSON"))
            return
        }
        val envB64 = req.optString("envelope_b64", "").trim()
        if (envB64.isEmpty()) {
            writeJson(output, 400, JSONObject().put("error", "Missing envelope_b64"))
            return
        }
        val envBytes = runCatching { Base64.getDecoder().decode(envB64) }.getOrNull()
        if (envBytes == null || envBytes.isEmpty()) {
            writeJson(output, 400, JSONObject().put("error", "Invalid Base64 in envelope_b64"))
            return
        }
        val innerJsonStr = try {
            cipher.decrypt(envBytes, PQC_LAN_DOMAIN).toString(Charsets.UTF_8)
        } catch (_: Throwable) {
            writeJson(output, 400, JSONObject().put("error", "Failed to decrypt or verify PQC envelope"))
            return
        }
        val innerReq = runCatching { JSONObject(innerJsonStr) }.getOrNull()
        if (innerReq == null) {
            writeJson(output, 400, JSONObject().put("error", "Malformed decrypted envelope JSON"))
            return
        }
        val replyPkB64 = innerReq.optString("reply_public_key_b64", "").trim()
        if (allowLanBind && requirePqcOnLan() && replyPkB64.isEmpty()) {
            writeJson(
                output,
                400,
                JSONObject().put("error", "LAN PQC mode requires reply_public_key_b64 for encrypted response"),
            )
            return
        }
        val replyPkBytes = if (replyPkB64.isNotEmpty()) {
            runCatching { Base64.getDecoder().decode(replyPkB64) }.getOrNull()?.takeIf { bytes ->
                bytes.size == 1184 && runCatching {
                    org.bouncycastle.crypto.params.MLKEMPublicKeyParameters(
                        org.bouncycastle.crypto.params.MLKEMParameters.ml_kem_768,
                        bytes,
                    )
                }.isSuccess
            } ?: run {
                writeJson(output, 400, JSONObject().put("error", "Invalid ML-KEM-768 reply_public_key_b64"))
                return
            }
        } else {
            null
        }

        val innerPath = innerReq.optString("path", "").trim()
        val innerBodyRaw = innerReq.opt("body")
        val innerBodyStr = when (innerBodyRaw) {
            is JSONObject -> innerBodyRaw.toString()
            is String -> innerBodyRaw
            else -> "{}"
        }
        val (statusCode, respJson) = when (innerPath) {
            "/v1/chat/completions" -> executeChatCompletion(innerBodyStr)
            "/mcp/call" -> executeMcpCall(innerBodyStr)
            else -> 404 to JSONObject().put("error", "Unsupported PQC inner path '$innerPath'")
        }

        if (replyPkBytes != null) {
            val plainResp = JSONObject()
                .put("status", statusCode)
                .put("body", respJson)
                .toString()
                .toByteArray(Charsets.UTF_8)
            val encResp = OryonPqcEnvelopeCipher.encryptToPublicKey(
                publicKeyBytes = replyPkBytes,
                plaintext = plainResp,
                domainAad = PQC_LAN_DOMAIN,
            )
            writeJson(
                output,
                200,
                JSONObject()
                    .put("suite", OryonPqcKeyManager.SUITE_NAME)
                    .put("envelope_b64", Base64.getEncoder().encodeToString(encResp)),
            )
            return
        }
        writeJson(output, statusCode, respJson)
    }

    private suspend fun executeChatCompletion(bodyStr: String): Pair<Int, JSONObject> {
        if (isThermalCritical()) {
            return 503 to JSONObject().put("error", "Thermal Guard active: generative inference temporarily paused")
        }
        val req = runCatching { JSONObject(bodyStr) }.getOrNull()
            ?: return 400 to JSONObject().put("error", "Invalid JSON")
        val messages = req.optJSONArray("messages")
        val prompt = buildString {
            if (messages != null) {
                for (i in 0 until messages.length()) {
                    val m = messages.optJSONObject(i) ?: continue
                    appendLine("${m.optString("role", "user")}: ${m.optString("content", "")}")
                }
            }
        }.trim()
        if (prompt.isEmpty()) {
            return 400 to JSONObject().put("error", "Empty messages")
        }
        val maxTokens = req.optInt("max_tokens", 512).coerceIn(16, 2048)
        val replyRes = runCatching {
            inferenceGate.withPermit { completeChat(prompt, maxTokens) }
        }
        val reply = replyRes.getOrElse { err ->
            if (err is CancellationException) throw err
            return 503 to JSONObject().put("error", err.message ?: "Edge inference unavailable")
        }
        val (modelId, _) = activeModelProvider()
        val resp = JSONObject()
            .put("id", "chatcmpl-oryon-${System.currentTimeMillis()}")
            .put("object", "chat.completion")
            .put("model", modelId)
            .put(
                "choices",
                JSONArray().put(
                    JSONObject()
                        .put("index", 0)
                        .put("finish_reason", "stop")
                        .put(
                            "message",
                            JSONObject()
                                .put("role", "assistant")
                                .put("content", reply),
                        ),
                ),
            )
        return 200 to resp
    }

    private suspend fun executeMcpCall(bodyStr: String): Pair<Int, JSONObject> {
        val req = runCatching { JSONObject(bodyStr) }.getOrNull()
            ?: return 400 to JSONObject().put("error", "Invalid JSON")
        val toolName = req.optString("name", "")
        if (toolName !in allowedReadOnlyMcpTools) {
            return 403 to JSONObject().put("error", "Tool '$toolName' is not allowed over network MCP")
        }
        val args = req.optJSONObject("arguments") ?: JSONObject()
        val resultText = when (toolName) {
            "get_device_status" -> readDeviceStatus()
            "second_brain_recall" -> recallSecondBrain(
                args.optString("query", ""),
                args.optInt("top_k", 5).coerceIn(1, 10),
            )
            else -> ""
        }
        return 200 to JSONObject().put("tool", toolName).put("result", resultText)
    }

    private fun readHeaders(input: BufferedInputStream): String? {
        val buf = ByteArrayOutputStream()
        var matched = 0
        while (buf.size() < MAX_HEADER_BYTES) {
            val b = input.read()
            if (b == -1) return null
            buf.write(b)
            matched = when {
                (matched == 0 || matched == 2) && b == '\r'.code -> matched + 1
                (matched == 1 || matched == 3) && b == '\n'.code -> matched + 1
                else -> 0
            }
            if (matched == 4) break
        }
        if (matched != 4) return null
        return buf.toString(Charsets.UTF_8.name()).trimEnd()
    }

    private fun readExact(input: BufferedInputStream, length: Int): ByteArray {
        val out = ByteArray(length)
        var offset = 0
        while (offset < length) {
            val read = input.read(out, offset, length - offset)
            if (read <= 0) break
            offset += read
        }
        return if (offset == length) out else out.copyOf(offset)
    }

    private fun writeJson(output: BufferedOutputStream, status: Int, body: JSONObject) {
        val bytes = body.toString().toByteArray(Charsets.UTF_8)
        val reason = when (status) {
            200 -> "OK"
            400 -> "Bad Request"
            401 -> "Unauthorized"
            403 -> "Forbidden"
            404 -> "Not Found"
            413 -> "Payload Too Large"
            426 -> "Upgrade Required"
            503 -> "Service Unavailable"
            else -> "Error"
        }
        val pqcHeader = if (pqcCipher != null) {
            "X-Oryon-PQC-Suite: ${OryonPqcKeyManager.SUITE_NAME}\r\n"
        } else {
            ""
        }
        val header = "HTTP/1.1 $status $reason\r\n" +
            "Content-Type: application/json; charset=utf-8\r\n" +
            "Content-Length: ${bytes.size}\r\n" +
            pqcHeader +
            "Connection: close\r\n\r\n"
        output.write(header.toByteArray(Charsets.UTF_8))
        output.write(bytes)
        output.flush()
    }
}
