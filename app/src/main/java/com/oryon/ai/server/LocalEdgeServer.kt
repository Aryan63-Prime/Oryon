package com.oryon.ai.server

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

/**
 * Authenticated local OpenAI-compatible (`/v1/models`, `/v1/chat/completions`) and strictly
 * read-only MCP (`/mcp/tools`, `/mcp/call`) HTTP/1.1 Edge Node bound to `127.0.0.1:11435`
 * by default (or optional `0.0.0.0:11435` over USB-C/LAN when explicitly toggled by user).
 */
class LocalEdgeServer(
    private val scope: CoroutineScope,
    private val activeModelProvider: () -> Pair<String, String>, // (modelId, backendName)
    private val completeChat: suspend (prompt: String, maxTokens: Int) -> String,
    private val readDeviceStatus: suspend () -> String,
    private val recallSecondBrain: suspend (query: String, topK: Int) -> String,
    private val isThermalCritical: () -> Boolean = { false },
) {
    companion object {
        const val DEFAULT_PORT = 11435
        const val MAX_BODY_BYTES = 64 * 1024
        val allowedReadOnlyMcpTools = setOf("get_device_status", "second_brain_recall")
    }

    // Semaphore(1) avoids ReentrantLock thread-ownership crashes across coroutines.
    private val inferenceGate = Semaphore(permits = 1)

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
                launch(Dispatchers.IO) {
                    try {
                        handleClient(client)
                    } catch (ce: CancellationException) {
                        throw ce
                    } catch (_: Throwable) {
                        // Drop malformed client connections without disrupting accept loop.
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

            val headerText = readHeaders(input) ?: return
            val lines = headerText.split("\r\n")
            val reqLine = lines.firstOrNull()?.split(" ") ?: return
            if (reqLine.size < 2) return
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

            when {
                method == "GET" && path == "/v1/models" -> {
                    val (modelId, backend) = activeModelProvider()
                    val data = JSONArray().put(
                        JSONObject()
                            .put("id", modelId)
                            .put("object", "model")
                            .put("owned_by", "oryon-ai")
                            .put("backend", backend)
                    )
                    writeJson(output, 200, JSONObject().put("object", "list").put("data", data))
                }
                method == "POST" && path == "/v1/chat/completions" -> {
                    if (isThermalCritical()) {
                        writeJson(
                            output,
                            503,
                            JSONObject().put("error", "Thermal Guard active: generative inference temporarily paused"),
                        )
                        return
                    }
                    val req = runCatching { JSONObject(bodyStr) }.getOrNull()
                    if (req == null) {
                        writeJson(output, 400, JSONObject().put("error", "Invalid JSON"))
                        return
                    }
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
                        writeJson(output, 400, JSONObject().put("error", "Empty messages"))
                        return
                    }
                    val maxTokens = req.optInt("max_tokens", 512).coerceIn(16, 2048)
                    val replyRes = runCatching {
                        inferenceGate.withPermit { completeChat(prompt, maxTokens) }
                    }
                    val reply = replyRes.getOrElse { err ->
                        if (err is CancellationException) throw err
                        writeJson(
                            output,
                            503,
                            JSONObject().put("error", err.message ?: "Edge inference unavailable"),
                        )
                        return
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
                                    )
                            ),
                        )
                    writeJson(output, 200, resp)
                }
                method == "GET" && path == "/mcp/tools" -> {
                    val tools = JSONArray()
                        .put(JSONObject().put("name", "get_device_status").put("readOnly", true))
                        .put(JSONObject().put("name", "second_brain_recall").put("readOnly", true))
                    writeJson(output, 200, JSONObject().put("tools", tools))
                }
                method == "POST" && path == "/mcp/call" -> {
                    val req = runCatching { JSONObject(bodyStr) }.getOrNull()
                    if (req == null) {
                        writeJson(output, 400, JSONObject().put("error", "Invalid JSON"))
                        return
                    }
                    val toolName = req.optString("name", "")
                    if (toolName !in allowedReadOnlyMcpTools) {
                        writeJson(
                            output,
                            403,
                            JSONObject().put("error", "Tool '$toolName' is not allowed over network MCP"),
                        )
                        return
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
                    writeJson(output, 200, JSONObject().put("tool", toolName).put("result", resultText))
                }
                else -> writeJson(output, 404, JSONObject().put("error", "Not found"))
            }
        }
    }

    private fun readHeaders(input: BufferedInputStream): String? {
        val buf = ByteArrayOutputStream()
        var matched = 0
        while (buf.size() < 16_384) {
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
            503 -> "Service Unavailable"
            else -> "Error"
        }
        val header = "HTTP/1.1 $status $reason\r\n" +
            "Content-Type: application/json; charset=utf-8\r\n" +
            "Content-Length: ${bytes.size}\r\n" +
            "Connection: close\r\n\r\n"
        output.write(header.toByteArray(Charsets.UTF_8))
        output.write(bytes)
        output.flush()
    }
}
