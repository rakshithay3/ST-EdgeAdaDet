// Layer3Manager.kt — ST-EdgeAdaDet Layer 3 (user feedback)
// Place in: app/src/main/java/com/yourapp/detection/Layer3Manager.kt

package com.yourapp.detection

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.net.Uri
import android.util.Log
import androidx.core.content.FileProvider
import androidx.work.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream

class Layer3Manager(private val context: Context) {

    companion object {
        const val MIN_EXAMPLES_FOR_UPDATE = 15
        private const val TAG = "Layer3"
        private const val PREFS_NAME = "layer3_prefs"
    }

    private val feedbackDir = File(context.filesDir, "feedback").also { it.mkdirs() }
    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    // ── Save a labeled example ────────────────────────────────────────────────
    suspend fun saveLabeledExample(
        croppedBitmap: Bitmap,
        userLabel: String,
    ): Boolean = withContext(Dispatchers.IO) {
        try {
            val classDir = File(feedbackDir, userLabel).also { it.mkdirs() }
            val idx      = classDir.listFiles()?.size ?: 0
            val imgFile  = File(classDir, "example_${idx:04d}.jpg".format(idx))

            FileOutputStream(imgFile).use { out ->
                croppedBitmap.compress(Bitmap.CompressFormat.JPEG, 90, out)
            }

            // Write metadata
            val metaFile = File(classDir, "example_${idx:04d}.json".format(idx))
            metaFile.writeText(JSONObject().apply {
                put("label",     userLabel)
                put("timestamp", System.currentTimeMillis())
                put("verified",  false)
            }.toString())

            val count = classDir.listFiles { f -> f.name.endsWith(".jpg") }?.size ?: 0
            Log.d(TAG, "Saved '$userLabel' — $count examples total")

            // Check if we have enough to trigger incremental update
            if (count >= MIN_EXAMPLES_FOR_UPDATE) {
                scheduleIncrementalUpdate(userLabel)
            }

            true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to save example: ${e.message}")
            false
        }
    }

    // ── Count examples per class ──────────────────────────────────────────────
    fun countExamples(label: String): Int {
        val dir = File(feedbackDir, label)
        return dir.listFiles { f -> f.name.endsWith(".jpg") }?.size ?: 0
    }

    fun allClassCounts(): Map<String, Int> {
        return feedbackDir.listFiles()
            ?.filter { it.isDirectory }
            ?.associate { it.name to (it.listFiles { f -> f.name.endsWith(".jpg") }?.size ?: 0) }
            ?: emptyMap()
    }

    // ── Schedule background fine-tuning via WorkManager ──────────────────────
    private fun scheduleIncrementalUpdate(newClass: String) {
        Log.d(TAG, "Scheduling incremental update for class: $newClass")

        val request = OneTimeWorkRequestBuilder<AdapterUpdateWorker>()
            .setInputData(workDataOf(
                AdapterUpdateWorker.KEY_NEW_CLASS to newClass,
                AdapterUpdateWorker.KEY_FEEDBACK_DIR to feedbackDir.absolutePath
            ))
            .setConstraints(
                Constraints.Builder()
                    .setRequiresCharging(true)        // only when plugged in
                    .setRequiresDeviceIdle(true)      // only when idle
                    .setRequiredNetworkType(NetworkType.CONNECTED)
                    .build()
            )
            .addTag("adapter_update_$newClass")
            .build()

        WorkManager.getInstance(context)
            .enqueueUniqueWork(
                "adapter_update_$newClass",
                ExistingWorkPolicy.KEEP,   // don't re-queue if already pending
                request
            )
    }
}


// ── Background worker for adapter fine-tuning ─────────────────────────────────
// Note: actual fine-tuning logic runs on server in production.
// This worker uploads examples and polls for a new model.
class AdapterUpdateWorker(context: Context, params: WorkerParameters)
    : CoroutineWorker(context, params) {

    companion object {
        const val KEY_NEW_CLASS    = "new_class"
        const val KEY_FEEDBACK_DIR = "feedback_dir"
    }

    override suspend fun doWork(): Result {
        val newClass    = inputData.getString(KEY_NEW_CLASS)    ?: return Result.failure()
        val feedbackDir = inputData.getString(KEY_FEEDBACK_DIR) ?: return Result.failure()

        return try {
            // 1. Upload labeled examples to server
            uploadExamplesToServer(newClass, feedbackDir)

            // 2. Poll server for updated model (server runs incremental_update.py)
            val modelUpdateManager = ModelUpdateManager(applicationContext)
            val updated = modelUpdateManager.checkAndUpdate()

            if (updated) {
                Log.d("AdapterWorker", "Model updated with new class: $newClass")
                Result.success()
            } else {
                // Server not ready yet — retry in 30 min
                Result.retry()
            }
        } catch (e: Exception) {
            Log.e("AdapterWorker", "Update failed: ${e.message}")
            Result.retry()
        }
    }

    private suspend fun uploadExamplesToServer(newClass: String, feedbackDir: String) {
        // In production: POST images to your server endpoint
        // The server runs incremental_update.py and publishes via Firebase Remote Config
        // Placeholder — implement with your networking library (Retrofit, OkHttp, etc.)
        Log.d("AdapterWorker", "Uploading examples for '$newClass' to server...")
    }
}
