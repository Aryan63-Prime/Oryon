package com.oryon.ai.agent

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.AccessibilityServiceInfo
import android.accessibilityservice.GestureDescription
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.text.InputType
import android.view.Display
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityManager
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo
import androidx.annotation.RequiresApi
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

data class PinnedUiTarget(
    val index: Int,
    val packageName: String,
    val viewIdResourceName: String?,
    val bounds: Rect,
    val role: String = "View",
    val label: String = "",
    val editable: Boolean = false,
    val className: String = "",
)

data class IndexedScreenNode(
    val index: Int,
    val role: String,
    val label: String,
    val bounds: Rect,
    val clickable: Boolean,
    val scrollable: Boolean,
    val editable: Boolean,
    val packageName: String = "",
    val viewIdResourceName: String? = null,
)

data class ActiveScreenSnapshot(
    val enabled: Boolean,
    val packageName: String,
    val nodes: List<IndexedScreenNode>,
    val skippedPasswordCount: Int = 0,
    val sensitiveRects: List<Rect> = emptyList(),
    val protectedWindowNotice: String? = null,
) {
        fun toCompactPromptText(): String {
        if (!enabled) {
            return "Accessibility service is disabled."
        }
        if (!protectedWindowNotice.isNullOrBlank()) {
            return protectedWindowNotice
        }
        if (nodes.isEmpty()) {
            return "Package: $packageName\nVisible elements: (none readable)"
        }
        return buildString {
            append("Package: ").append(packageName.ifBlank { "unknown" }).append('\n')
            append("Elements (").append(nodes.size).append(" visible):\n")
            for (node in nodes) {
                append('[').append(node.index).append("] ").append(node.role)
                if (node.label.isNotEmpty()) {
                    append(" \"").append(node.label).append('"')
                }
                append('\n')
            }
            if (skippedPasswordCount > 0) {
                append("[Privacy: ").append(skippedPasswordCount).append(" secure/password field(s) omitted]")
            }
        }.trim()
    }
}

data class AnnotatedScreenCapture(
    val status: String,
    val imagePath: String? = null,
    val snapshot: ActiveScreenSnapshot,
    val message: String,
    val redactedSensitiveCount: Int = snapshot.skippedPasswordCount,
)

/**
 * Local accessibility bridge for on-device screen understanding and opt-in navigation.
 * Pins node identity across snapshots and fails closed without blind coordinate taps.
 */
class OryonAccessibilityService : AccessibilityService() {

    companion object {
        private const val MAX_VISIBLE_NODES = 40
        private const val MAX_TRAVERSAL_NODES = 600
        private const val MAX_LABEL_CHARS = 140
        private const val SHARED_MEDIA_DIR = "shared_media"
        private const val SOM_FILE_NAME = "som_latest.jpg"
        const val RECENT_SNAPSHOT_MAX_AGE_MS = 15_000L

        private val screenshotExecutor = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "oryon-som-capture").apply { isDaemon = true }
        }

        @Volatile
        var instance: OryonAccessibilityService? = null
            private set

        private val latestSnapshotTargets = AtomicReference<List<PinnedUiTarget>>(emptyList())
        private val latestPrunedTargets = AtomicReference<List<PinnedUiTarget>>(emptyList())
        private val recentNonOryonSnapshot = AtomicReference<Pair<Long, ActiveScreenSnapshot>?>(null)
        private val recentNonOryonCapture = AtomicReference<Pair<Long, AnnotatedScreenCapture>?>(null)

        fun isServiceEnabled(context: Context): Boolean {
            if (instance != null) return true
            val expected = ComponentName(context, OryonAccessibilityService::class.java)
            val expectedFlat = expected.flattenToString()
            val expectedShort = expected.flattenToShortString()

            val am = context.getSystemService(Context.ACCESSIBILITY_SERVICE) as? AccessibilityManager
            val enabledByAm = runCatching {
                am?.getEnabledAccessibilityServiceList(AccessibilityServiceInfo.FEEDBACK_ALL_MASK)
                    ?.any { svc ->
                        val id = svc.id
                        id.equals(expectedFlat, ignoreCase = true) ||
                            id.equals(expectedShort, ignoreCase = true)
                    } == true
            }.getOrDefault(false)
            if (enabledByAm) return true

            val rawSetting = runCatching {
                Settings.Secure.getString(
                    context.contentResolver,
                    Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES,
                )
            }.getOrNull().orEmpty()

            return rawSetting.split(':').any { entry ->
                entry.equals(expectedFlat, ignoreCase = true) ||
                    entry.equals(expectedShort, ignoreCase = true)
            }
        }

        fun openAccessibilitySettings(context: Context): Boolean = runCatching {
            val intent = Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(intent)
            true
        }.getOrDefault(false)

        fun currentFocusedPackageName(): String? =
            instance?.currentTargetPackageName()

        fun hasActiveNonSelfTargetWindow(): Boolean =
            instance?.selectTargetWindowRoot() != null

        fun getRecentNonOryonSnapshot(maxAgeMs: Long = RECENT_SNAPSHOT_MAX_AGE_MS): ActiveScreenSnapshot? {
            val cached = recentNonOryonSnapshot.get() ?: return null
            if (System.currentTimeMillis() - cached.first > maxAgeMs) return null
            return cached.second.takeIf { it.enabled && it.packageName.isNotBlank() && it.protectedWindowNotice == null }
        }

        fun getRecentNonOryonCapture(maxAgeMs: Long = RECENT_SNAPSHOT_MAX_AGE_MS): AnnotatedScreenCapture? {
            val cached = recentNonOryonCapture.get() ?: return null
            if (System.currentTimeMillis() - cached.first > maxAgeMs) return null
            val path = cached.second.imagePath ?: return null
            val f = File(path)
            if (!f.exists() || f.length() <= 0L) return null
            return cached.second
        }

        fun bringAppToFront(context: Context, activityClass: Class<*>): Boolean = runCatching {
            val intent = Intent(context.applicationContext, activityClass).apply {
                addFlags(
                    Intent.FLAG_ACTIVITY_NEW_TASK or
                        Intent.FLAG_ACTIVITY_REORDER_TO_FRONT or
                        Intent.FLAG_ACTIVITY_SINGLE_TOP,
                )
            }
            (instance ?: context.applicationContext).startActivity(intent)
            true
        }.getOrDefault(false)

        fun readActiveScreenSnapshot(context: Context): ActiveScreenSnapshot {
            val svc = instance
            if (svc == null || !isServiceEnabled(context)) {
                latestSnapshotTargets.set(emptyList())
                return ActiveScreenSnapshot(
                    enabled = false,
                    packageName = "",
                    nodes = emptyList(),
                )
            }
            return svc.readActiveScreenSnapshot(updatePinnedTargets = true)
        }

        fun peekActiveScreenSnapshot(context: Context): ActiveScreenSnapshot {
            val svc = instance
            if (svc == null || !isServiceEnabled(context)) {
                return ActiveScreenSnapshot(
                    enabled = false,
                    packageName = "",
                    nodes = emptyList(),
                )
            }
            return svc.readActiveScreenSnapshot(updatePinnedTargets = false)
        }

        fun verifyPinnedTarget(
            index: Int,
            requireEditable: Boolean = false,
        ): Pair<PinnedUiTarget?, String?> {
            val svc = instance
                ?: return null to "Accessibility service is unavailable."
            return svc.verifyPinnedTarget(index, requireEditable)
        }

        fun latestSnapshotTargets(): List<PinnedUiTarget> = latestSnapshotTargets.get()

        fun performClickByIndex(index: Int): Pair<Boolean, String> =
            instance?.performClickByIndex(index)
                ?: (false to "Accessibility service is unavailable.")

        fun performTypeTextByIndex(index: Int, text: String): Pair<Boolean, String> =
            instance?.performTypeTextByIndex(index, text)
                ?: (false to "Accessibility service is unavailable.")

        fun performScroll(direction: String): Pair<Boolean, String> =
            instance?.performScroll(direction)
                ?: (false to "Accessibility service is unavailable.")

        fun performGlobalBack(): Pair<Boolean, String> =
            instance?.performGlobalBack()
                ?: (false to "Accessibility service is unavailable.")

        fun performGlobalHome(): Pair<Boolean, String> =
            instance?.performGlobalHome()
                ?: (false to "Accessibility service is unavailable.")

        fun showAgentOverlay(statusText: String, onStop: () -> Unit) {
            instance?.overlayController?.show(statusText, onStop)
        }

        fun updateAgentOverlay(statusText: String, isHandoff: Boolean = false) {
            instance?.overlayController?.updateStatus(statusText, isHandoff)
        }

        suspend fun requestOverlayConfirmation(promptText: String): Boolean =
            instance?.overlayController?.requestInlineConfirmation(promptText) ?: false

        fun hideAgentOverlay() {
            instance?.overlayController?.hide()
        }

        fun capturePrunedUiSnapshot(): Pair<String, List<PrunedUiNode>>? =
            instance?.capturePrunedUiSnapshot()

        fun performClickOnPrunedNode(node: PrunedUiNode): Boolean =
            instance?.performClickOnPrunedNode(node) ?: false

        fun performTypeOnPrunedNode(node: PrunedUiNode, text: String): Boolean =
            instance?.performTypeOnPrunedNode(node, text) ?: false

        fun performAutonomousScroll(direction: String): Boolean =
            instance?.performScroll(direction)?.first ?: false

        fun performBack(): Boolean =
            instance?.performBack() ?: false

        fun captureAnnotatedScreen(context: Context): AnnotatedScreenCapture {
            val appCtx = context.applicationContext
            val sharedDir = File(appCtx.cacheDir, SHARED_MEDIA_DIR).apply { mkdirs() }
            val outFile = File(sharedDir, SOM_FILE_NAME)

            val svc = instance
            if (svc == null || !isServiceEnabled(appCtx)) {
                latestSnapshotTargets.set(emptyList())
                recentNonOryonCapture.set(null)
                runCatching { if (outFile.exists()) outFile.delete() }
                val emptySnap = ActiveScreenSnapshot(enabled = false, packageName = "", nodes = emptyList())
                return AnnotatedScreenCapture(
                    status = "accessibility_disabled",
                    snapshot = emptySnap,
                    message = "Oryon Screen Assistant accessibility service is disabled.",
                )
            }

            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
                val snap = svc.readActiveScreenSnapshot()
                return AnnotatedScreenCapture(
                    status = "unsupported_os",
                    snapshot = snap,
                    message = "Visual screen capture requires Android 11 (API 30) or higher.",
                )
            }

            val snapshot = svc.readActiveScreenSnapshot()
            if (!snapshot.protectedWindowNotice.isNullOrBlank()) {
                return AnnotatedScreenCapture(
                    status = "protected_window",
                    snapshot = snapshot,
                    message = snapshot.protectedWindowNotice,
                )
            }

            // Clear any stale screenshot only once we have a verified non-Oryon target window to capture.
            recentNonOryonCapture.set(null)
            runCatching { if (outFile.exists()) outFile.delete() }

            val (swBitmap, errorCode) = takeHardwareScreenshotBitmap(svc)
            if (swBitmap == null) {
                val isSecure = errorCode == ERROR_TAKE_SCREENSHOT_SECURE_WINDOW
                val msg = if (isSecure) {
                    "Screen capture blocked by FLAG_SECURE on the active protected window."
                } else {
                    "Unable to capture screen screenshot (error code $errorCode)."
                }
                return AnnotatedScreenCapture(
                    status = if (isSecure) "protected_window" else "capture_failed",
                    snapshot = snapshot,
                    message = msg,
                )
            }

            val annotated = try {
                SetOfMarkAnnotator.annotate(
                    source = swBitmap,
                    targets = latestSnapshotTargets.get(),
                    sensitiveRects = snapshot.sensitiveRects,
                )
            } finally {
                swBitmap.recycle()
            }

            val savedOk = try {
                FileOutputStream(outFile).use { fos ->
                    annotated.compress(Bitmap.CompressFormat.JPEG, 88, fos)
                }
            } catch (_: Throwable) {
                false
            } finally {
                annotated.recycle()
            }

            if (!savedOk || !outFile.exists() || outFile.length() <= 0L) {
                runCatching { outFile.delete() }
                return AnnotatedScreenCapture(
                    status = "capture_failed",
                    snapshot = snapshot,
                    message = "Failed to save annotated Set-of-Mark screenshot.",
                )
            }

            val pkg = snapshot.packageName.ifBlank { "active app" }
            val redacted = snapshot.sensitiveRects.size.coerceAtLeast(snapshot.skippedPasswordCount)
            val result = AnnotatedScreenCapture(
                status = "ok",
                imagePath = outFile.absolutePath,
                snapshot = snapshot,
                redactedSensitiveCount = redacted,
                message = "Captured Dual-Eyes SoM view of $pkg (${snapshot.nodes.size} UI badges, $redacted redacted).",
            )
            recentNonOryonCapture.set(System.currentTimeMillis() to result)
            return result
        }

        @RequiresApi(Build.VERSION_CODES.R)
        private fun takeHardwareScreenshotBitmap(svc: OryonAccessibilityService): Pair<Bitmap?, Int> {
            val latch = CountDownLatch(1)
            val resultBitmap = AtomicReference<Bitmap?>(null)
            var failureCode = -1

            val callback = object : TakeScreenshotCallback {
                override fun onSuccess(screenshot: ScreenshotResult) {
                    val hwBuffer = screenshot.hardwareBuffer
                    val hwBitmap = try {
                        Bitmap.wrapHardwareBuffer(hwBuffer, screenshot.colorSpace)
                    } catch (_: Throwable) {
                        null
                    } finally {
                        runCatching { hwBuffer.close() }
                    }
                    try {
                        val swCopy = hwBitmap?.copy(Bitmap.Config.ARGB_8888, false)
                        resultBitmap.set(swCopy)
                    } catch (_: Throwable) {
                        resultBitmap.set(null)
                    } finally {
                        hwBitmap?.recycle()
                        latch.countDown()
                    }
                }

                override fun onFailure(errorCode: Int) {
                    failureCode = errorCode
                    latch.countDown()
                }
            }

            return try {
                svc.takeScreenshot(Display.DEFAULT_DISPLAY, screenshotExecutor, callback)
                if (!latch.await(5L, TimeUnit.SECONDS)) {
                    null to -2
                } else {
                    resultBitmap.get() to failureCode
                }
            } catch (_: Throwable) {
                null to -3
            }
        }
    }

    private var overlayController: OryonAgentOverlayController? = null

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
        overlayController = OryonAgentOverlayController(this)
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Passive listener: snapshots are only harvested on-demand when the user prompts Oryon.
    }

    override fun onInterrupt() = Unit

    override fun onUnbind(intent: Intent?): Boolean {
        overlayController?.hide()
        overlayController = null
        if (instance === this) {
            instance = null
        }
        latestSnapshotTargets.set(emptyList())
        latestPrunedTargets.set(emptyList())
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        overlayController?.hide()
        overlayController = null
        if (instance === this) {
            instance = null
        }
        latestSnapshotTargets.set(emptyList())
        latestPrunedTargets.set(emptyList())
        super.onDestroy()
    }

    fun currentTargetPackageName(): String? =
        selectTargetWindowRoot()?.let { root ->
            safeNodeOp<String?>(null) { root.packageName?.toString()?.takeIf { it.isNotBlank() } }
        }

    fun readActiveScreenSnapshot(updatePinnedTargets: Boolean = true): ActiveScreenSnapshot {
        val root = selectTargetWindowRoot()
        if (root == null) {
            if (updatePinnedTargets) {
                latestSnapshotTargets.set(emptyList())
            }
            return ActiveScreenSnapshot(
                enabled = true,
                packageName = "",
                nodes = emptyList(),
                protectedWindowNotice = "No active focused target window available (switch to the target app and try again).",
            )
        }

        val pkg = safeNodeOp("") { root.packageName?.toString().orEmpty() }
        val collected = ArrayList<IndexedScreenNode>(MAX_VISIBLE_NODES)
        val pinnedTargets = ArrayList<PinnedUiTarget>(MAX_VISIBLE_NODES)
        val sensitiveRects = ArrayList<Rect>()
        var skippedPasswords = 0
        var visited = 0
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.addLast(root)

        while (queue.isNotEmpty() && visited < MAX_TRAVERSAL_NODES && collected.size < MAX_VISIBLE_NODES) {
            val node = queue.removeFirst()
            visited++

            if (isSensitivePasswordNode(node)) {
                skippedPasswords++
                val sensitiveRect = Rect()
                if (safeNodeOp(false) { node.getBoundsInScreen(sensitiveRect); !sensitiveRect.isEmpty }) {
                    sensitiveRects.add(Rect(sensitiveRect))
                }
                continue
            }

            if (safeNodeOp(false) { node.isVisibleToUser }) {
                val label = extractNodeLabel(node)
                val clickable = safeNodeOp(false) { node.isClickable }
                val scrollable = safeNodeOp(false) { node.isScrollable }
                val editable = safeNodeOp(false) { node.isEditable }
                val role = classifyNodeRole(node, clickable, editable, scrollable)
                val viewId = safeNodeOp<String?>(null) { node.viewIdResourceName?.takeIf { it.isNotBlank() } }

                val shouldInclude = when {
                    label.isNotEmpty() -> true
                    editable -> true
                    clickable && role != "View" -> true
                    else -> false
                }

                if (shouldInclude) {
                    val rect = Rect()
                    val boundsValid = safeNodeOp(false) {
                        node.getBoundsInScreen(rect)
                        !rect.isEmpty
                    }
                    if (boundsValid) {
                        val duplicateAdjacent = collected.lastOrNull()?.let { prev ->
                            prev.label == label &&
                                prev.bounds.contains(rect) &&
                                prev.clickable &&
                                !clickable
                        } == true
                        if (!duplicateAdjacent) {
                            val idx = collected.size
                            val nodePkg = safeNodeOp(pkg) {
                                node.packageName?.toString()?.takeIf { it.isNotBlank() } ?: pkg
                            }
                            collected.add(
                                IndexedScreenNode(
                                    index = idx,
                                    role = role,
                                    label = label,
                                    bounds = Rect(rect),
                                    clickable = clickable,
                                    scrollable = scrollable,
                                    editable = editable,
                                    packageName = nodePkg,
                                    viewIdResourceName = viewId,
                                )
                            )
                            val nodeClass = safeNodeOp("") { node.className?.toString().orEmpty() }
                            pinnedTargets.add(
                                PinnedUiTarget(
                                    index = idx,
                                    packageName = nodePkg,
                                    viewIdResourceName = viewId,
                                    bounds = Rect(rect),
                                    role = role,
                                    label = label,
                                    editable = editable,
                                    className = nodeClass,
                                )
                            )
                        }
                    }
                }
            }

            val childCount = safeNodeOp(0) { node.childCount }
            for (i in 0 until childCount) {
                val child = safeNodeOp<AccessibilityNodeInfo?>(null) { node.getChild(i) } ?: continue
                queue.addLast(child)
            }
        }

        if (updatePinnedTargets) {
            latestSnapshotTargets.set(pinnedTargets)
        }
        val snap = ActiveScreenSnapshot(
            enabled = true,
            packageName = pkg,
            nodes = collected,
            skippedPasswordCount = skippedPasswords,
            sensitiveRects = sensitiveRects,
        )
        if (updatePinnedTargets && pkg.isNotBlank()) {
            recentNonOryonSnapshot.set(System.currentTimeMillis() to snap)
        }
        return snap
    }

    fun verifyPinnedTarget(
        index: Int,
        requireEditable: Boolean = false,
    ): Pair<PinnedUiTarget?, String?> {
        val target = latestSnapshotTargets.get().getOrNull(index)
            ?: return null to "No UI element at index $index in current snapshot. Read active screen first."

        val root = selectTargetWindowRoot()
            ?: return null to "No active focused target window available."

        val activePkg = safeNodeOp("") { root.packageName?.toString().orEmpty() }
        if (activePkg != target.packageName) {
            return null to "Target app changed (TOCTOU blocked: expected ${target.packageName}, active ${activePkg.ifBlank { "unknown" }}). Re-read screen first."
        }

        val matched = findPinnedNode(root, target)
            ?: return null to "Element [$index] no longer matches pinned identity/bounds. Refusing blind coordinate tap."

        if (isSensitivePasswordNode(matched)) {
            return null to "Blocked: target element [$index] is a password or sensitive field."
        }

        if (requireEditable) {
            val editableNode = findEditableCandidate(matched)
            if (editableNode == null || isSensitivePasswordNode(editableNode)) {
                return null to "Blocked: element [$index] is not a non-sensitive editable field."
            }
        }
        return target to null
    }

    fun performClickByIndex(index: Int): Pair<Boolean, String> {
        val target = latestSnapshotTargets.get().getOrNull(index)
            ?: return false to "No UI element at index $index in current snapshot."

        val root = selectTargetWindowRoot()
            ?: return false to "No active focused target window available."

        val activePkg = safeNodeOp("") { root.packageName?.toString().orEmpty() }
        if (activePkg != target.packageName) {
            return false to "Target app changed (TOCTOU blocked). Re-read screen first."
        }

        val matched = findPinnedNode(root, target)
            ?: return false to "Element no longer matches pinned identity/bounds. Refusing blind coordinate tap."

        if (isSensitivePasswordNode(matched)) {
            return false to "Blocked: target element is a password or sensitive field."
        }

        val clicked = safeNodeOp(false) {
            refreshNodeIfSupported(matched) && performActionUpChain(matched, AccessibilityNodeInfo.ACTION_CLICK)
        }
        return if (clicked) {
            true to "Clicked verified node [$index] in ${target.packageName}."
        } else {
            false to "ACTION_CLICK rejected by target node [$index] (no coordinate fallback)."
        }
    }

    fun performTypeTextByIndex(index: Int, text: String): Pair<Boolean, String> {
        val target = latestSnapshotTargets.get().getOrNull(index)
            ?: return false to "No UI element at index $index in current snapshot."

        val root = selectTargetWindowRoot()
            ?: return false to "No active focused target window available."

        val activePkg = safeNodeOp("") { root.packageName?.toString().orEmpty() }
        if (activePkg != target.packageName) {
            return false to "Target app changed (TOCTOU blocked). Re-read screen first."
        }

        val matched = findPinnedNode(root, target)
            ?: return false to "Element no longer matches pinned identity/bounds. Refusing text input."

        if (isSensitivePasswordNode(matched)) {
            return false to "Blocked: target element is a password or sensitive field."
        }

        val editableNode = findEditableCandidate(matched)
            ?: return false to "Element [$index] is not editable."
        if (isSensitivePasswordNode(editableNode)) {
            return false to "Blocked: target input is a password or sensitive field."
        }
        if (!safeNodeOp(false) { refreshNodeIfSupported(editableNode) }) {
            return false to "Target input [$index] could not be refreshed."
        }

        val typed = safeNodeOp(false) {
            editableNode.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
            val args = Bundle().apply {
                putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
            }
            if (editableNode.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) {
                return@safeNodeOp true
            }
            performActionUpChain(matched, AccessibilityNodeInfo.ACTION_CLICK)
            editableNode.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
            editableNode.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
        }
        return if (typed) {
            true to "Typed verified text into [$index] in ${target.packageName}."
        } else {
            false to "ACTION_SET_TEXT rejected by element [$index]."
        }
    }

    private fun findEditableCandidate(node: AccessibilityNodeInfo): AccessibilityNodeInfo? {
        if (safeNodeOp(false) { !isSensitivePasswordNode(node) && node.isEditable }) return node
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.addLast(node)
        var checks = 0
        while (queue.isNotEmpty() && checks < 40) {
            val cur = queue.removeFirst()
            checks++
            if (isSensitivePasswordNode(cur)) continue
            if (safeNodeOp(false) { cur.isEditable }) return cur
            val count = safeNodeOp(0) { cur.childCount }
            for (i in 0 until count) {
                safeNodeOp<AccessibilityNodeInfo?>(null) { cur.getChild(i) }?.let { queue.addLast(it) }
            }
        }
        var p = safeNodeOp<AccessibilityNodeInfo?>(null) { node.parent }
        repeat(2) {
            val curParent = p ?: return null
            if (!isSensitivePasswordNode(curParent) && safeNodeOp(false) { curParent.isEditable }) {
                return curParent
            }
            p = safeNodeOp<AccessibilityNodeInfo?>(null) { curParent.parent }
        }
        return null
    }

    fun performScroll(direction: String): Pair<Boolean, String> {
        val dir = direction.trim().lowercase()
        val scrollAction = when (dir) {
            "up", "backward", "prev", "left" -> AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD
            else -> AccessibilityNodeInfo.ACTION_SCROLL_FORWARD
        }
        val root = selectTargetWindowRoot()
        if (root != null) {
            val scrollable = findFirstScrollableNode(root)
            if (scrollable != null && safeNodeOp(false) { scrollable.performAction(scrollAction) }) {
                return true to "Scrolled $dir via Accessibility node action."
            }
        } else {
            return false to "No active focused target window available to scroll."
        }
        val dm = resources.displayMetrics
        val w = dm.widthPixels.toFloat().coerceAtLeast(360f)
        val h = dm.heightPixels.toFloat().coerceAtLeast(640f)
        val cx = w * 0.5f
        val cy = h * 0.5f
        val (sx, sy, ex, ey) = when (dir) {
            "up", "backward" -> arrayOf(cx, h * 0.32f, cx, h * 0.72f)
            "left" -> arrayOf(w * 0.25f, cy, w * 0.80f, cy)
            "right" -> arrayOf(w * 0.80f, cy, w * 0.25f, cy)
            else -> arrayOf(cx, h * 0.72f, cx, h * 0.30f)
        }
        val path = Path().apply {
            moveTo(sx, sy)
            lineTo(ex, ey)
        }
        val stroke = GestureDescription.StrokeDescription(path, 0L, 260L)
        val ok = safeNodeOp(false) {
            dispatchGesture(GestureDescription.Builder().addStroke(stroke).build(), null, null)
        }
        return if (ok) {
            true to "Scrolled $dir on active screen."
        } else {
            false to "Screen could not scroll $dir."
        }
    }

    fun performGlobalBack(): Pair<Boolean, String> {
        val ok = safeNodeOp(false) { performGlobalAction(GLOBAL_ACTION_BACK) }
        return if (ok) true to "Pressed Android Back button." else false to "Global Back action failed."
    }

    fun performGlobalHome(): Pair<Boolean, String> {
        val ok = safeNodeOp(false) { performGlobalAction(GLOBAL_ACTION_HOME) }
        return if (ok) true to "Returned to Android Home screen." else false to "Global Home action failed."
    }

    fun capturePrunedUiSnapshot(): Pair<String, List<PrunedUiNode>>? {
        val root = selectTargetWindowRoot() ?: run {
            latestPrunedTargets.set(emptyList())
            return null
        }
        val pkg = safeNodeOp("") { root.packageName?.toString().orEmpty() }
        val rawNodes = ArrayList<PrunedUiNode>(64)
        val pinnedByKey = LinkedHashMap<Triple<String, String, String>, PinnedUiTarget>()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.addLast(root)
        var visited = 0

        while (queue.isNotEmpty() && visited < MAX_TRAVERSAL_NODES && rawNodes.size < 120) {
            val node = queue.removeFirst()
            visited++
            if (isSensitivePasswordNode(node)) continue

            if (safeNodeOp(false) { node.isVisibleToUser }) {
                val label = extractNodeLabel(node)
                val clickable = safeNodeOp(false) { node.isClickable }
                val scrollable = safeNodeOp(false) { node.isScrollable }
                val editable = safeNodeOp(false) { node.isEditable }
                val role = classifyNodeRole(node, clickable, editable, scrollable)
                val viewId = safeNodeOp<String?>(null) { node.viewIdResourceName?.takeIf { it.isNotBlank() } }
                val rect = Rect()
                val boundsValid = safeNodeOp(false) {
                    node.getBoundsInScreen(rect)
                    !rect.isEmpty
                }
                if (boundsValid && (clickable || editable || scrollable || label.isNotBlank())) {
                    val boundsStr = "[${rect.left},${rect.top},${rect.right},${rect.bottom}]"
                    val candidate = PrunedUiNode(
                        index = rawNodes.size + 1,
                        viewId = viewId,
                        label = label,
                        role = role,
                        clickable = clickable,
                        editable = editable,
                        scrollable = scrollable,
                        boundsSummary = boundsStr,
                    )
                    rawNodes.add(candidate)

                    val nodePkg = safeNodeOp(pkg) {
                        node.packageName?.toString()?.takeIf { it.isNotBlank() } ?: pkg
                    }
                    val nodeClass = safeNodeOp("") { node.className?.toString().orEmpty() }
                    val cleanLabel = UntrustedObservationSanitizer.sanitizeText(label, maxChars = 120)
                    val dedupKey = Triple(role, cleanLabel, boundsStr)
                    pinnedByKey.putIfAbsent(
                        dedupKey,
                        PinnedUiTarget(
                            index = rawNodes.size,
                            packageName = nodePkg,
                            viewIdResourceName = viewId,
                            bounds = Rect(rect),
                            role = role,
                            label = label,
                            editable = editable,
                            className = nodeClass,
                        ),
                    )
                }
            }

            val childCount = safeNodeOp(0) { node.childCount }
            for (i in 0 until childCount) {
                safeNodeOp<AccessibilityNodeInfo?>(null) { node.getChild(i) }?.let { queue.addLast(it) }
            }
        }

        val pruned = UiTreePruner.prune(rawNodes, maxNodes = MAX_VISIBLE_NODES)
        val alignedTargets = pruned.mapNotNull { prunedNode ->
            val key = Triple(prunedNode.role, prunedNode.label, prunedNode.boundsSummary)
            pinnedByKey[key]?.copy(index = prunedNode.index)
        }
        latestPrunedTargets.set(alignedTargets)
        return pkg to pruned
    }

    fun performClickOnPrunedNode(node: PrunedUiNode): Boolean {
        val target = resolvePrunedTarget(node) ?: return false
        val root = selectTargetWindowRoot() ?: return false
        val activePkg = safeNodeOp("") { root.packageName?.toString().orEmpty() }
        if (activePkg != target.packageName) return false

        val matched = findPinnedNode(root, target) ?: return false
        if (isSensitivePasswordNode(matched)) return false

        return safeNodeOp(false) {
            refreshNodeIfSupported(matched) && performActionUpChain(matched, AccessibilityNodeInfo.ACTION_CLICK)
        }
    }

    fun performTypeOnPrunedNode(node: PrunedUiNode, text: String): Boolean {
        val target = resolvePrunedTarget(node) ?: return false
        val root = selectTargetWindowRoot() ?: return false
        val activePkg = safeNodeOp("") { root.packageName?.toString().orEmpty() }
        if (activePkg != target.packageName) return false

        val matched = findPinnedNode(root, target) ?: return false
        if (isSensitivePasswordNode(matched)) return false

        val editableNode = findEditableCandidate(matched) ?: return false
        if (isSensitivePasswordNode(editableNode)) return false
        if (!safeNodeOp(false) { refreshNodeIfSupported(editableNode) }) return false

        return safeNodeOp(false) {
            editableNode.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
            val args = Bundle().apply {
                putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
            }
            if (editableNode.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) {
                return@safeNodeOp true
            }
            performActionUpChain(matched, AccessibilityNodeInfo.ACTION_CLICK)
            editableNode.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
            editableNode.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
        }
    }

    fun performBack(): Boolean = safeNodeOp(false) { performGlobalAction(GLOBAL_ACTION_BACK) }

    private fun resolvePrunedTarget(node: PrunedUiNode): PinnedUiTarget? {
        val stored = latestPrunedTargets.get().firstOrNull {
            it.index == node.index ||
                (it.role == node.role &&
                    it.label == node.label &&
                    "[${it.bounds.left},${it.bounds.top},${it.bounds.right},${it.bounds.bottom}]" == node.boundsSummary)
        }
        if (stored != null) return stored

        val parsedRect = parseBoundsRect(node.boundsSummary) ?: return null
        val pkg = currentTargetPackageName().orEmpty()
        if (pkg.isBlank()) return null
        return PinnedUiTarget(
            index = node.index,
            packageName = pkg,
            viewIdResourceName = node.viewId,
            bounds = parsedRect,
            role = node.role,
            label = node.label,
            editable = node.editable,
            className = "",
        )
    }

    private fun parseBoundsRect(boundsSummary: String): Rect? {
        val clean = boundsSummary.trim().removePrefix("[").removeSuffix("]")
        val parts = clean.split(',').mapNotNull { it.trim().toIntOrNull() }
        if (parts.size != 4) return null
        return Rect(parts[0], parts[1], parts[2], parts[3]).takeIf { !it.isEmpty }
    }

    private inline fun <T> safeNodeOp(fallback: T, block: () -> T): T =
        try {
            block()
        } catch (_: IllegalStateException) {
            fallback
        } catch (_: SecurityException) {
            fallback
        } catch (_: NullPointerException) {
            fallback
        } catch (_: RuntimeException) {
            fallback
        }

    private fun refreshNodeIfSupported(node: AccessibilityNodeInfo): Boolean =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            node.refresh()
        } else {
            true
        }

    fun selectTargetWindowRoot(): AccessibilityNodeInfo? {
        val winList = safeNodeOp<List<AccessibilityWindowInfo>>(emptyList()) { windows.orEmpty() }
        val activeWindow = winList.firstOrNull { win ->
            safeNodeOp(false) {
                win.type == AccessibilityWindowInfo.TYPE_APPLICATION &&
                    win.isActive &&
                    win.isFocused &&
                    win.root?.packageName?.toString()?.let { it != packageName } == true
            }
        }
        val activeRoot = safeNodeOp(null) { activeWindow?.root }
        if (activeRoot != null) return activeRoot

        return safeNodeOp(null) { rootInActiveWindow }?.takeIf { root ->
            safeNodeOp(false) { root.packageName?.toString() != packageName }
        }
    }

    private fun isSensitivePasswordNode(node: AccessibilityNodeInfo): Boolean = safeNodeOp(true) {
        if (node.isPassword) return@safeNodeOp true
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE && node.isAccessibilityDataSensitive) {
            return@safeNodeOp true
        }
        val inputType = node.inputType
        val cls = inputType and InputType.TYPE_MASK_CLASS
        val variation = inputType and InputType.TYPE_MASK_VARIATION
        if (cls == InputType.TYPE_CLASS_TEXT) {
            if (variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
                variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD ||
                variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
            ) {
                return@safeNodeOp true
            }
        } else if (cls == InputType.TYPE_CLASS_NUMBER &&
            variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD
        ) {
            return@safeNodeOp true
        }
        false
    }

    private fun extractNodeLabel(node: AccessibilityNodeInfo): String = safeNodeOp("") {
        val raw = sequenceOf(
            node.text?.toString(),
            node.contentDescription?.toString(),
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) node.hintText?.toString() else null,
        ).firstOrNull { !it.isNullOrBlank() }.orEmpty()
        raw
            .replace('\n', ' ')
            .replace(Regex("\\s+"), " ")
            .trim()
            .take(MAX_LABEL_CHARS)
    }

    private fun classifyNodeRole(
        node: AccessibilityNodeInfo,
        clickable: Boolean,
        editable: Boolean,
        scrollable: Boolean,
    ): String = safeNodeOp("View") {
        val simpleClass = node.className?.toString()?.substringAfterLast('.') ?: ""
        when {
            editable -> "Input"
            simpleClass.contains("Switch", ignoreCase = true) ||
                simpleClass.contains("CheckBox", ignoreCase = true) ||
                node.isCheckable -> "Toggle"
            simpleClass.contains("Button", ignoreCase = true) || clickable -> "Button"
            scrollable -> "List"
            simpleClass.contains("Text", ignoreCase = true) -> "Text"
            else -> "View"
        }
    }

    private fun findPinnedNode(
        root: AccessibilityNodeInfo,
        target: PinnedUiTarget,
    ): AccessibilityNodeInfo? {
        val outRect = Rect()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.addLast(root)
        var visited = 0
        while (queue.isNotEmpty() && visited < MAX_TRAVERSAL_NODES) {
            val node = queue.removeFirst()
            visited++
            if (isSensitivePasswordNode(node)) continue
            val matches = safeNodeOp(false) {
                if (!node.isVisibleToUser || !refreshNodeIfSupported(node)) {
                    return@safeNodeOp false
                }
                node.getBoundsInScreen(outRect)
                val nodePkg = node.packageName?.toString()?.takeIf { it.isNotBlank() }
                val pkgMatches = nodePkg == null || nodePkg == target.packageName
                val nodeId = node.viewIdResourceName?.takeIf { it.isNotBlank() }
                val idMatches = if (target.viewIdResourceName != null) {
                    nodeId == target.viewIdResourceName
                } else {
                    // Fail closed on Compose / Flutter elements with null resource IDs by verifying className + label.
                    val nodeClass = node.className?.toString().orEmpty()
                    val nodeLabel = extractNodeLabel(node)
                    val roleOk = target.className.isBlank() || nodeClass == target.className
                    val labelOk = target.label.isBlank() || nodeLabel.equals(target.label.trim(), ignoreCase = true)
                    roleOk && labelOk
                }
                pkgMatches && idMatches && outRect == target.bounds
            }
            if (matches) return node
            val count = safeNodeOp(0) { node.childCount }
            for (i in 0 until count) {
                safeNodeOp<AccessibilityNodeInfo?>(null) { node.getChild(i) }?.let { queue.addLast(it) }
            }
        }
        return null
    }

    private fun findFirstScrollableNode(root: AccessibilityNodeInfo): AccessibilityNodeInfo? {
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.addLast(root)
        var visited = 0
        while (queue.isNotEmpty() && visited < MAX_TRAVERSAL_NODES) {
            val cur = queue.removeFirst()
            visited++
            if (safeNodeOp(false) { cur.isVisibleToUser && cur.isScrollable && refreshNodeIfSupported(cur) }) {
                return cur
            }
            val count = safeNodeOp(0) { cur.childCount }
            for (i in 0 until count) {
                safeNodeOp<AccessibilityNodeInfo?>(null) { cur.getChild(i) }?.let { queue.addLast(it) }
            }
        }
        return null
    }

    private fun performActionUpChain(start: AccessibilityNodeInfo, action: Int): Boolean {
        var cur: AccessibilityNodeInfo? = start
        repeat(4) {
            val node = cur ?: return false
            if (isSensitivePasswordNode(node)) return false
            val acted = safeNodeOp(false) {
                refreshNodeIfSupported(node) && node.isClickable && node.performAction(action)
            }
            if (acted) return true
            cur = safeNodeOp<AccessibilityNodeInfo?>(null) { node.parent }
        }
        return false
    }
}
