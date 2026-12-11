package com.oryon.ai.agent

import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.Looper
import android.text.TextUtils
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import kotlinx.coroutines.CompletableDeferred

/**
 * Floating dark-glass control pill attached directly to [OryonAccessibilityService] via
 * [WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY] with `FLAG_NOT_FOCUSABLE`.
 * Zero extra permissions (`SYSTEM_ALERT_WINDOW`) required and never steals focus from target apps.
 */
class OryonAgentOverlayController(
    private val serviceContext: Context,
) {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val windowManager: WindowManager? =
        serviceContext.getSystemService(Context.WINDOW_SERVICE) as? WindowManager

    private var rootContainer: LinearLayout? = null
    private var statusDotView: View? = null
    private var statusTextView: TextView? = null
    private var confirmRowView: LinearLayout? = null
    private var confirmPromptView: TextView? = null
    private var stopCallback: (() -> Unit)? = null

    @Volatile
    private var pendingConfirmDeferred: CompletableDeferred<Boolean>? = null

    private var pillBackground: GradientDrawable? = null

    fun show(statusText: String, onStop: () -> Unit) {
        runOnMain {
            stopCallback = onStop
            val container = ensureOverlayAttached() ?: return@runOnMain
            applyStyle(isHandoff = false)
            statusTextView?.text = statusText
            confirmRowView?.visibility = View.GONE
            container.visibility = View.VISIBLE
        }
    }

    fun updateStatus(statusText: String, isHandoff: Boolean = false) {
        runOnMain {
            if (rootContainer == null) {
                ensureOverlayAttached() ?: return@runOnMain
            }
            applyStyle(isHandoff = isHandoff)
            statusTextView?.text = statusText
        }
    }

    suspend fun requestInlineConfirmation(promptText: String): Boolean {
        val deferred = CompletableDeferred<Boolean>()
        runOnMain {
            pendingConfirmDeferred?.complete(false)
            pendingConfirmDeferred = deferred
            if (rootContainer == null) {
                ensureOverlayAttached()
            }
            if (rootContainer == null) {
                pendingConfirmDeferred = null
                deferred.complete(false)
                return@runOnMain
            }
            applyStyle(isHandoff = true)
            confirmPromptView?.text = promptText
            confirmRowView?.visibility = View.VISIBLE
        }
        return try {
            deferred.await()
        } finally {
            runOnMain {
                if (pendingConfirmDeferred === deferred) {
                    pendingConfirmDeferred = null
                    confirmRowView?.visibility = View.GONE
                    applyStyle(isHandoff = false)
                }
            }
        }
    }

    fun hide() {
        val toComplete = pendingConfirmDeferred
        pendingConfirmDeferred = null
        toComplete?.complete(false)

        runOnMain {
            stopCallback = null
            confirmRowView?.visibility = View.GONE
            rootContainer?.let { view ->
                runCatching { windowManager?.removeViewImmediate(view) }
            }
            rootContainer = null
            statusDotView = null
            statusTextView = null
            confirmRowView = null
            confirmPromptView = null
            pillBackground = null
        }
    }

    private fun ensureOverlayAttached(): LinearLayout? {
        rootContainer?.let { return it }
        val wm = windowManager ?: return null

        val density = serviceContext.resources.displayMetrics.density
        fun dp(value: Int): Int = (value * density).toInt()

        val bgDrawable = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(20).toFloat()
            setColor(Color.parseColor("#EB12151C"))
            setStroke(dp(1), Color.parseColor("#38FFFFFF"))
        }
        pillBackground = bgDrawable

        val root = LinearLayout(serviceContext).apply {
            orientation = LinearLayout.VERTICAL
            background = bgDrawable
            setPadding(dp(14), dp(10), dp(12), dp(10))
            elevation = dp(10).toFloat()
        }

        val topRow = LinearLayout(serviceContext).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val dotDrawable = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(Color.parseColor("#4FFFA8"))
        }
        val dot = View(serviceContext).apply {
            background = dotDrawable
            layoutParams = LinearLayout.LayoutParams(dp(8), dp(8)).apply {
                marginEnd = dp(9)
            }
        }

        val statusTv = TextView(serviceContext).apply {
            setTextColor(Color.parseColor("#F4F6FA"))
            textSize = 12.5f
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            maxLines = 2
            ellipsize = TextUtils.TruncateAt.END
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(10)
            }
        }

        val stopBtn = TextView(serviceContext).apply {
            text = "Stop"
            setTextColor(Color.parseColor("#FFFF8080"))
            textSize = 12f
            typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
            setPadding(dp(12), dp(6), dp(12), dp(6))
            background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(12).toFloat()
                setColor(Color.parseColor("#33FF4D4D"))
                setStroke(dp(1), Color.parseColor("#55FF6B6B"))
            }
            setOnClickListener {
                pendingConfirmDeferred?.complete(false)
                val cb = stopCallback
                hide()
                cb?.invoke()
            }
        }

        topRow.addView(dot)
        topRow.addView(statusTv)
        topRow.addView(stopBtn)
        root.addView(topRow)

        val confirmBox = LinearLayout(serviceContext).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply {
                topMargin = dp(8)
            }
        }

        val promptTv = TextView(serviceContext).apply {
            setTextColor(Color.parseColor("#DCE2EC"))
            textSize = 12f
            maxLines = 3
            ellipsize = TextUtils.TruncateAt.END
        }

        val actionsRow = LinearLayout(serviceContext).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.END
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply {
                topMargin = dp(6)
            }
        }

        val cancelBtn = TextView(serviceContext).apply {
            text = "Cancel"
            setTextColor(Color.parseColor("#C2CAD6"))
            textSize = 12f
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            setPadding(dp(12), dp(6), dp(12), dp(6))
            background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(12).toFloat()
                setColor(Color.parseColor("#24FFFFFF"))
            }
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply {
                marginEnd = dp(8)
            }
            setOnClickListener {
                pendingConfirmDeferred?.complete(false)
                confirmBox.visibility = View.GONE
            }
        }

        val approveBtn = TextView(serviceContext).apply {
            text = "Approve"
            setTextColor(Color.parseColor("#4FFFA8"))
            textSize = 12f
            typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
            setPadding(dp(12), dp(6), dp(12), dp(6))
            background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(12).toFloat()
                setColor(Color.parseColor("#2A4FFFA8"))
                setStroke(dp(1), Color.parseColor("#554FFFA8"))
            }
            setOnClickListener {
                pendingConfirmDeferred?.complete(true)
                confirmBox.visibility = View.GONE
            }
        }

        actionsRow.addView(cancelBtn)
        actionsRow.addView(approveBtn)
        confirmBox.addView(promptTv)
        confirmBox.addView(actionsRow)
        root.addView(confirmBox)

        val maxPillWidth = minOf(
            (serviceContext.resources.displayMetrics.widthPixels * 0.92f).toInt(),
            dp(420),
        )
        val params = WindowManager.LayoutParams(
            maxPillWidth,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
            y = dp(44)
        }

        val attached = runCatching { wm.addView(root, params) }.isSuccess
        if (!attached) return null

        rootContainer = root
        statusDotView = dot
        statusTextView = statusTv
        confirmRowView = confirmBox
        confirmPromptView = promptTv
        return root
    }

    private fun applyStyle(isHandoff: Boolean) {
        val density = serviceContext.resources.displayMetrics.density
        val strokePx = density.toInt().coerceAtLeast(1)
        val strokeColor = if (isHandoff) Color.parseColor("#99FFAA33") else Color.parseColor("#38FFFFFF")
        val dotColor = if (isHandoff) Color.parseColor("#FFAA33") else Color.parseColor("#4FFFA8")
        pillBackground?.setStroke(strokePx, strokeColor)
        (statusDotView?.background as? GradientDrawable)?.setColor(dotColor)
    }

    private fun runOnMain(block: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            block()
        } else {
            mainHandler.post(block)
        }
    }
}
