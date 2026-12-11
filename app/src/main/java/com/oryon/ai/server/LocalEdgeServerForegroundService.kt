package com.oryon.ai.server

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.oryon.ai.MainActivity

/**
 * Lightweight foreground keep-alive service preventing Android background process throttling
 * while Oryon's Local Edge Server is explicitly enabled by the user.
 */
class LocalEdgeServerForegroundService : Service() {

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            onStopRequestedCallback?.invoke()
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }

        val host = intent?.getStringExtra(EXTRA_HOST) ?: "127.0.0.1"
        val port = intent?.getIntExtra(EXTRA_PORT, LocalEdgeServer.DEFAULT_PORT) ?: LocalEdgeServer.DEFAULT_PORT
        val pqcEnforced = intent?.getBooleanExtra(EXTRA_PQC_ENFORCED, false) ?: false

        ensureChannel()
        val notification = buildNotification(host, port, pqcEnforced)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
        return START_NOT_STICKY
    }

    private fun ensureChannel() {
        val nm = getSystemService(NotificationManager::class.java) ?: return
        if (nm.getNotificationChannel(CHANNEL_ID) != null) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Oryon Local Edge Node",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Keeps Oryon's local OpenAI/MCP Edge Server active while enabled."
            setShowBadge(false)
        }
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(host: String, port: Int, pqcEnforced: Boolean): Notification {
        val openIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_REORDER_TO_FRONT
        }
        val openPending = PendingIntent.getActivity(
            this,
            101,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val stopIntent = Intent(this, LocalEdgeServerForegroundService::class.java).apply {
            action = ACTION_STOP
        }
        val stopPending = PendingIntent.getService(
            this,
            102,
            stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val subtitle = buildString {
            append("$host:$port")
            if (pqcEnforced) append(" · ML-KEM-768 enforced")
        }
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.stat_sys_data_bluetooth)
            .setContentTitle("Oryon Edge Node active")
            .setContentText(subtitle)
            .setOngoing(true)
            .setSilent(true)
            .setContentIntent(openPending)
            .addAction(0, "Stop", stopPending)
            .build()
    }

    companion object {
        private const val CHANNEL_ID = "oryon_edge_server_channel"
        private const val NOTIFICATION_ID = 41135
        const val ACTION_START = "com.oryon.ai.server.ACTION_START_EDGE"
        const val ACTION_STOP = "com.oryon.ai.server.ACTION_STOP_EDGE"
        const val EXTRA_HOST = "extra_host"
        const val EXTRA_PORT = "extra_port"
        const val EXTRA_PQC_ENFORCED = "extra_pqc_enforced"

        @Volatile
        var onStopRequestedCallback: (() -> Unit)? = null

        fun start(context: Context, host: String, port: Int, pqcEnforced: Boolean) {
            val intent = Intent(context.applicationContext, LocalEdgeServerForegroundService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_HOST, host)
                putExtra(EXTRA_PORT, port)
                putExtra(EXTRA_PQC_ENFORCED, pqcEnforced)
            }
            runCatching { ContextCompat.startForegroundService(context.applicationContext, intent) }
        }

        fun stop(context: Context) {
            val intent = Intent(context.applicationContext, LocalEdgeServerForegroundService::class.java)
            runCatching { context.applicationContext.stopService(intent) }
        }
    }
}
