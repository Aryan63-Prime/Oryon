package com.oryon.ai.agent

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.AccessibilityServiceInfo
import android.accessibilityservice.GestureDescription
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.text.InputType
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityManager
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo
import java.util.concurrent.atomic.AtomicReference

data class IndexedScreenNode(
    val index: Int,
    val role: String,
    val label: String,
    val bounds: Rect,
    val clickable: Boolean,
    val scrollable: Boolean,
    val editable: Boolean,
)

data class ActiveScreenSnapshot(
    val enabled: Boolean,
    val packageName: String,
    val nodes: List<IndexedScreenNode>,
    val skippedPasswordCount: Int = 0,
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

/**
 * Local accessibility bridge for on-device screen understanding and opt-in navigation.
 * Skips password/protected inputs cleanly and holds no raw node references across calls.
 */
class OryonAccessibilityService : AccessibilityService() {

    companion object {
        private const val MAX_VISIBLE_NODES = 40
        private const val MAX_TRAVERSAL_NODES = 600
        private const val MAX_LABEL_CHARS = 140

        @Volatile
        var instance: OryonAccessibilityService? = null
            private set

        private val latestSnapshot = AtomicReference<List<IndexedScreenNode>>(emptyList())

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

        fun readActiveScreenSnapshot(context: Context): ActiveScreenSnapshot {
            val svc = instance
            if (svc == null || !isServiceEnabled(context)) {
                latestSnapshot.set(emptyList())
                return ActiveScreenSnapshot(
                    enabled = false,
                    packageName = "",
                    nodes = emptyList(),
                )
            }
            return svc.readActiveScreenSnapshot()
        }

        fun performClickByIndex(index: Int): Boolean =
            instance?.performClickByIndex(index) ?: false

        fun performTypeTextByIndex(index: Int, text: String): Boolean =
            instance?.performTypeTextByIndex(index, text) ?: false

        fun performScroll(direction: String): Boolean =
            instance?.performScroll(direction) ?: false

        fun performGlobalBack(): Boolean =
            instance?.performGlobalBack() ?: false

        fun performGlobalHome(): Boolean =
            instance?.performGlobalHome() ?: false
    }

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Passive listener: snapshots are only harvested on-demand when the user prompts Oryon.
    }

    override fun onInterrupt() = Unit

    override fun onUnbind(intent: Intent?): Boolean {
        if (instance === this) {
            instance = null
        }
        latestSnapshot.set(emptyList())
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        if (instance === this) {
            instance = null
        }
        latestSnapshot.set(emptyList())
        super.onDestroy()
    }

    fun readActiveScreenSnapshot(): ActiveScreenSnapshot {
        val root = selectTargetWindowRoot()
        if (root == null) {
            latestSnapshot.set(emptyList())
            return ActiveScreenSnapshot(
                enabled = true,
                packageName = "",
                nodes = emptyList(),
                protectedWindowNotice = "Active window unavailable or protected by Android FLAG_SECURE.",
            )
        }

        val pkg = safeNodeOp("") { root.packageName?.toString().orEmpty() }
        val collected = ArrayList<IndexedScreenNode>(MAX_VISIBLE_NODES)
        var skippedPasswords = 0
        var visited = 0
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.addLast(root)

        while (queue.isNotEmpty() && visited < MAX_TRAVERSAL_NODES && collected.size < MAX_VISIBLE_NODES) {
            val node = queue.removeFirst()
            visited++

            if (isSensitivePasswordNode(node)) {
                skippedPasswords++
                continue
            }

            if (safeNodeOp(false) { node.isVisibleToUser }) {
                val label = extractNodeLabel(node)
                val clickable = safeNodeOp(false) { node.isClickable }
                val scrollable = safeNodeOp(false) { node.isScrollable }
                val editable = safeNodeOp(false) { node.isEditable }
                val role = classifyNodeRole(node, clickable, editable, scrollable)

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
                            collected.add(
                                IndexedScreenNode(
                                    index = collected.size,
                                    role = role,
                                    label = label,
                                    bounds = rect,
                                    clickable = clickable,
                                    scrollable = scrollable,
                                    editable = editable,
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

        latestSnapshot.set(collected)
        return ActiveScreenSnapshot(
            enabled = true,
            packageName = pkg,
            nodes = collected,
            skippedPasswordCount = skippedPasswords,
        )
    }

    fun performClickByIndex(index: Int): Boolean {
        val target = latestSnapshot.get().getOrNull(index) ?: return false
        val root = selectTargetWindowRoot()
        if (root != null) {
            val matched = findNodeMatchingBounds(root, target.bounds)
            if (matched != null &&
                !isSensitivePasswordNode(matched) &&
                safeNodeOp(false) { refreshNodeIfSupported(matched) } &&
                performActionUpChain(matched, AccessibilityNodeInfo.ACTION_CLICK)
            ) {
                return true
            }
        }
        return safeNodeOp(false) {
            dispatchTapGesture(target.bounds.centerX().toFloat(), target.bounds.centerY().toFloat())
        }
    }

    fun performTypeTextByIndex(index: Int, text: String): Boolean {
        val target = latestSnapshot.get().getOrNull(index) ?: return false
        val root = selectTargetWindowRoot() ?: return false
        val matched = findNodeMatchingBounds(root, target.bounds) ?: return false
        if (isSensitivePasswordNode(matched)) return false

        val editableNode = findEditableCandidate(matched) ?: matched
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

    fun performScroll(direction: String): Boolean {
        val dir = direction.trim().lowercase()
        val scrollAction = when (dir) {
            "up", "backward", "prev", "left" -> AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD
            else -> AccessibilityNodeInfo.ACTION_SCROLL_FORWARD
        }
        val root = selectTargetWindowRoot()
        if (root != null) {
            val scrollable = findFirstScrollableNode(root)
            if (scrollable != null && safeNodeOp(false) { scrollable.performAction(scrollAction) }) {
                return true
            }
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
        return safeNodeOp(false) {
            dispatchGesture(GestureDescription.Builder().addStroke(stroke).build(), null, null)
        }
    }

    fun performGlobalBack(): Boolean = safeNodeOp(false) { performGlobalAction(GLOBAL_ACTION_BACK) }

    fun performGlobalHome(): Boolean = safeNodeOp(false) { performGlobalAction(GLOBAL_ACTION_HOME) }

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

    private fun selectTargetWindowRoot(): AccessibilityNodeInfo? {
        val winList = safeNodeOp<List<AccessibilityWindowInfo>>(emptyList()) { windows.orEmpty() }
        val otherVisibleAppWin = winList.firstOrNull { w ->
            safeNodeOp(false) {
                w.type == AccessibilityWindowInfo.TYPE_APPLICATION &&
                    w.root?.packageName?.toString()?.let { it != packageName } == true
            }
        }
        if (otherVisibleAppWin != null) {
            return safeNodeOp(null) { otherVisibleAppWin.root }
        }
        val activeAppWin = winList.firstOrNull { w ->
            safeNodeOp(false) { w.type == AccessibilityWindowInfo.TYPE_APPLICATION && w.isActive }
        } ?: winList.firstOrNull { w ->
            safeNodeOp(false) { w.type == AccessibilityWindowInfo.TYPE_APPLICATION }
        }
        return safeNodeOp(null) { activeAppWin?.root } ?: safeNodeOp(null) { rootInActiveWindow }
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

    private fun findNodeMatchingBounds(
        root: AccessibilityNodeInfo,
        targetBounds: Rect,
    ): AccessibilityNodeInfo? {
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.addLast(root)
        var visited = 0
        val temp = Rect()
        while (queue.isNotEmpty() && visited < MAX_TRAVERSAL_NODES) {
            val cur = queue.removeFirst()
            visited++
            val matches = safeNodeOp(false) {
                cur.getBoundsInScreen(temp)
                temp == targetBounds && cur.isVisibleToUser && refreshNodeIfSupported(cur)
            }
            if (matches) return cur
            val count = safeNodeOp(0) { cur.childCount }
            for (i in 0 until count) {
                safeNodeOp<AccessibilityNodeInfo?>(null) { cur.getChild(i) }?.let { queue.addLast(it) }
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

    private fun dispatchTapGesture(x: Float, y: Float): Boolean {
        val path = Path().apply { moveTo(x, y) }
        val stroke = GestureDescription.StrokeDescription(path, 0L, 50L)
        return dispatchGesture(GestureDescription.Builder().addStroke(stroke).build(), null, null)
    }
}
