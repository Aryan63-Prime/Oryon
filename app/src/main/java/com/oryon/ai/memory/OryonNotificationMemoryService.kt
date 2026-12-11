package com.oryon.ai.memory

import android.app.Notification
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.provider.Settings
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import com.oryon.ai.agent.OryonDecisionEngine
import com.oryon.ai.crypto.OryonPqcVault
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/**
 * Shared process-wide holder so [MainActivity] and [OryonNotificationMemoryService]
 * operate on one Mutex-synchronized [SecondBrainRepository] instance and user opt-in state.
 */
object SecondBrainRuntime {
    private const val PREFS_NAME = "oryon_second_brain_prefs"
    private const val KEY_NOTIF_INDEXING_ENABLED = "second_brain_notif_enabled"
    private const val KEY_RAG_RECALL_ENABLED = "second_brain_rag_enabled"
    private const val KEY_EMBEDDER_PATH = "second_brain_embedder_path"
    private const val KEY_EMBEDDER_NAME = "second_brain_embedder_name"
    private const val KEY_EMBEDDER_BACKEND = "second_brain_embedder_backend"

    @Volatile
    private var embedderInstance: SwappableEmbeddingProvider? = null

    @Volatile
    private var instance: SecondBrainRepository? = null

    @Volatile
    private var restoreAttempted = false

    fun getEmbedder(context: Context): SwappableEmbeddingProvider {
        embedderInstance?.let { return it }
        return synchronized(this) {
            embedderInstance ?: SwappableEmbeddingProvider().also { embedderInstance = it }
        }
    }

    fun getRepository(context: Context): SecondBrainRepository {
        instance?.let { return it }
        val appCtx = context.applicationContext
        return synchronized(this) {
            instance ?: SecondBrainRepository(
                store = EncryptedMemoryStore.forContext(appCtx, OryonPqcVault.getCipher(appCtx)),
                embedder = getEmbedder(appCtx),
            ).also { instance = it }
        }
    }

    fun getSavedExternalEmbedderConfig(context: Context): ExternalEmbedderConfig? {
        val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val path = prefs.getString(KEY_EMBEDDER_PATH, null)?.trim().orEmpty()
        if (path.isEmpty()) return null
        val name = prefs.getString(KEY_EMBEDDER_NAME, null)?.trim().orEmpty()
            .ifEmpty { java.io.File(path).nameWithoutExtension.ifBlank { "EmbeddingGemma" } }
        val backend = prefs.getString(KEY_EMBEDDER_BACKEND, ExternalEmbedderConfig.BACKEND_CPU)
            ?.trim()
            ?.uppercase()
            ?.takeIf { it.isNotEmpty() }
            ?: ExternalEmbedderConfig.BACKEND_CPU
        return ExternalEmbedderConfig(
            modelPath = path,
            displayName = name,
            backendPreference = backend,
        )
    }

    fun saveExternalEmbedderConfig(context: Context, config: ExternalEmbedderConfig?) {
        val editor = context.applicationContext
            .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
        if (config == null) {
            editor.remove(KEY_EMBEDDER_PATH)
                .remove(KEY_EMBEDDER_NAME)
                .remove(KEY_EMBEDDER_BACKEND)
        } else {
            editor.putString(KEY_EMBEDDER_PATH, config.modelPath)
                .putString(KEY_EMBEDDER_NAME, config.displayName)
                .putString(KEY_EMBEDDER_BACKEND, config.backendPreference)
        }
        editor.apply()
    }

    /**
     * Loads and activates an optional external LiteRT-LM embedding model (must run off the main thread).
     * Keeps the active provider untouched and clears invalid saved prefs if [persistOnSuccess] is false.
     */
    fun activateExternalEmbedder(
        context: Context,
        config: ExternalEmbedderConfig,
        persistOnSuccess: Boolean = true,
    ): Result<String> {
        val appCtx = context.applicationContext
        val embedder = getEmbedder(appCtx)
        val cacheDir = java.io.File(appCtx.cacheDir, "litert_npu_cache").apply { mkdirs() }.absolutePath
        val result = embedder.loadExternalLiteRt(
            config = config,
            nativeLibDir = appCtx.applicationInfo.nativeLibraryDir,
            cacheDir = cacheDir,
        )
        if (result.isSuccess && persistOnSuccess) {
            saveExternalEmbedderConfig(appCtx, embedder.activeConfig ?: config)
        }
        return result
    }

    fun resetEmbedderToDefault(context: Context) {
        val appCtx = context.applicationContext
        getEmbedder(appCtx).resetToDefault()
        saveExternalEmbedderConfig(appCtx, null)
    }

    fun restoreSavedEmbedderIfNeeded(context: Context): Result<String>? {
        val appCtx = context.applicationContext
        if (restoreAttempted) return null
        synchronized(this) {
            if (restoreAttempted) return null
            restoreAttempted = true
        }
        val saved = getSavedExternalEmbedderConfig(appCtx) ?: return null
        val res = activateExternalEmbedder(appCtx, saved, persistOnSuccess = true)
        if (res.isFailure) {
            // Do not keep crashing or retrying a deleted/corrupt external embedder path.
            saveExternalEmbedderConfig(appCtx, null)
        }
        return res
    }

    fun isNotificationIndexingEnabled(context: Context): Boolean =
        context.applicationContext
            .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .getBoolean(KEY_NOTIF_INDEXING_ENABLED, false)

    fun setNotificationIndexingEnabled(context: Context, enabled: Boolean) {
        context.applicationContext
            .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putBoolean(KEY_NOTIF_INDEXING_ENABLED, enabled)
            .apply()
    }

    fun isRagRecallEnabled(context: Context): Boolean =
        context.applicationContext
            .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .getBoolean(KEY_RAG_RECALL_ENABLED, true)

    fun setRagRecallEnabled(context: Context, enabled: Boolean) {
        context.applicationContext
            .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putBoolean(KEY_RAG_RECALL_ENABLED, enabled)
            .apply()
    }

    fun isNotificationListenerGranted(context: Context): Boolean {
        val flat = ComponentName(
            context.applicationContext,
            OryonNotificationMemoryService::class.java,
        ).flattenToString()
        val enabled = runCatching {
            Settings.Secure.getString(
                context.applicationContext.contentResolver,
                "enabled_notification_listeners",
            )
        }.getOrNull().orEmpty()
        return enabled.split(':').any { it.equals(flat, ignoreCase = true) }
    }

    fun openNotificationListenerSettings(context: Context): Boolean = runCatching {
        val intent = Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
        true
    }.getOrDefault(false)
}

/**
 * Opt-in offline NotificationListenerService for Oryon's encrypted Second Brain.
 * Disabled by default via [SecondBrainRuntime.isNotificationIndexingEnabled], enforces
 * [MemoryPrivacyFilter.isPackageBlocked] before reading notification extras, and drops any
 * OTP/PIN/CVV/password content before hitting encrypted disk storage.
 */
class OryonNotificationMemoryService : NotificationListenerService() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val notificationClassifier: SmartNotificationClassifier by lazy {
        SmartNotificationClassifier(
            OryonDecisionEngine(SecondBrainRuntime.getEmbedder(applicationContext)),
        )
    }

    override fun onNotificationPosted(sbn: StatusBarNotification?) {
        if (sbn == null) return
        val appCtx = applicationContext
        if (!SecondBrainRuntime.isNotificationIndexingEnabled(appCtx)) return

        val pkg = sbn.packageName ?: return
        if (pkg == packageName) return
        if (sbn.isOngoing) return
        if (MemoryPrivacyFilter.isPackageBlocked(pkg)) return

        val notif = sbn.notification ?: return
        val flags = notif.flags
        if ((flags and Notification.FLAG_FOREGROUND_SERVICE) != 0) return
        if ((flags and Notification.FLAG_ONGOING_EVENT) != 0) return
        if ((flags and Notification.FLAG_GROUP_SUMMARY) != 0) return
        if (notif.visibility == Notification.VISIBILITY_SECRET) return

        val extras = notif.extras ?: return
        val title = extras.getCharSequence(Notification.EXTRA_TITLE)?.toString()?.trim().orEmpty()
        val bigText = extras.getCharSequence(Notification.EXTRA_BIG_TEXT)?.toString()?.trim().orEmpty()
        val body = bigText.ifEmpty {
            extras.getCharSequence(Notification.EXTRA_TEXT)?.toString()?.trim().orEmpty()
        }
        val combined = when {
            title.isNotEmpty() && body.isNotEmpty() -> "$title: $body"
            body.isNotEmpty() -> body
            else -> title
        }.trim()

        if (!MemoryPrivacyFilter.shouldAllowIndexing(combined, pkg)) return

        val sourceLabel = resolveAppLabel(appCtx, pkg)
        val repo = SecondBrainRuntime.getRepository(appCtx)
        val postedAt = sbn.postTime.takeIf { it > 0L } ?: System.currentTimeMillis()
        serviceScope.launch {
            val classification = notificationClassifier.classify(combined, pkg)
            if (!classification.shouldIndex) return@launch
            repo.remember(
                text = combined,
                source = MemorySource.NOTIFICATION,
                sourceLabel = sourceLabel,
                sourcePackage = pkg,
                nowMs = postedAt,
                tags = listOf("notification", "cat:${classification.category.name.lowercase()}"),
            )
        }
    }

    override fun onDestroy() {
        serviceScope.cancel()
        super.onDestroy()
    }

    private fun resolveAppLabel(context: Context, packageName: String): String =
        runCatching {
            val pm = context.packageManager
            val appInfo = pm.getApplicationInfo(packageName, 0)
            pm.getApplicationLabel(appInfo).toString().trim()
        }.getOrDefault(packageName).ifBlank { packageName }
}
