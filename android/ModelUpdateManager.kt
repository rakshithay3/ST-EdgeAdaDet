// ModelUpdateManager.kt — ST-EdgeAdaDet OTA model updates
// Place in: app/src/main/java/com/yourapp/detection/ModelUpdateManager.kt
//
// build.gradle dependencies:
//   implementation platform('com.google.firebase:firebase-bom:32.7.0')
//   implementation 'com.google.firebase:firebase-config-ktx'

package com.yourapp.detection

import android.content.Context
import android.util.Log
import com.google.firebase.ktx.Firebase
import com.google.firebase.remoteconfig.ktx.remoteConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import java.io.File
import java.net.URL
import java.security.MessageDigest

class ModelUpdateManager(private val context: Context) {

    companion object {
        private const val TAG              = "ModelUpdate"
        private const val MODEL_FILENAME   = "appliance_detector_int8.tflite"
        private const val PREFS_NAME       = "model_update_prefs"
        private const val KEY_MODEL_VERSION = "local_model_version"

        // Firebase Remote Config keys (set these in Firebase console)
        private const val RC_MODEL_URL     = "model_download_url"
        private const val RC_MODEL_VERSION = "model_version"
        private const val RC_MODEL_SHA256  = "model_sha256"
        private const val RC_TAU_HIGH      = "tau_high"          // optional
    }

    private val prefs    = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val modelFile = File(context.filesDir, MODEL_FILENAME)

    // ── Check Firebase Remote Config and download if newer ──────────────────
    suspend fun checkAndUpdate(): Boolean = withContext(Dispatchers.IO) {
        try {
            val remoteConfig = Firebase.remoteConfig
            remoteConfig.fetchAndActivate().await()

            val remoteUrl     = remoteConfig.getString(RC_MODEL_URL)
            val remoteVersion = remoteConfig.getLong(RC_MODEL_VERSION)
            val remoteSha256  = remoteConfig.getString(RC_MODEL_SHA256)

            val localVersion  = getLocalModelVersion()

            if (remoteVersion <= localVersion) {
                Log.d(TAG, "Already up to date (v$localVersion)")
                return@withContext false
            }

            if (remoteUrl.isBlank()) {
                Log.w(TAG, "No model URL in Remote Config")
                return@withContext false
            }

            Log.d(TAG, "Downloading model v$remoteVersion from $remoteUrl")
            val modelBytes = downloadBytes(remoteUrl)

            // Verify SHA256 integrity
            if (remoteSha256.isNotBlank() && !verifyHash(modelBytes, remoteSha256)) {
                Log.e(TAG, "SHA256 mismatch — aborting update")
                return@withContext false
            }

            // Atomic write: write to temp file then rename
            val tmpFile = File(context.filesDir, "$MODEL_FILENAME.tmp")
            tmpFile.writeBytes(modelBytes)
            tmpFile.renameTo(modelFile)

            setLocalModelVersion(remoteVersion)
            Log.d(TAG, "Model updated to v$remoteVersion (${modelBytes.size / 1e6:.1f} MB)")
            true

        } catch (e: Exception) {
            Log.e(TAG, "Update check failed: ${e.message}")
            false
        }
    }

    // ── Get the model file to use (OTA or bundled) ──────────────────────────
    fun getActiveModelFile(): File? =
        if (modelFile.exists()) modelFile else null   // null → use bundled asset

    // ── Get latest tau_high from Remote Config (optional) ───────────────────
    suspend fun getRemoteTauHigh(default: Float = 0.68f): Float =
        withContext(Dispatchers.IO) {
            try {
                val rc = Firebase.remoteConfig
                rc.fetchAndActivate().await()
                val v = rc.getDouble(RC_TAU_HIGH).toFloat()
                if (v > 0f) v else default
            } catch (e: Exception) {
                default
            }
        }

    // ── Helpers ──────────────────────────────────────────────────────────────
    private fun downloadBytes(url: String): ByteArray =
        URL(url).openStream().use { it.readBytes() }

    private fun verifyHash(bytes: ByteArray, expectedSha256: String): Boolean {
        val digest = MessageDigest.getInstance("SHA-256")
        val actual = digest.digest(bytes).joinToString("") { "%02x".format(it) }
        return actual.equals(expectedSha256, ignoreCase = true)
    }

    private fun getLocalModelVersion(): Long =
        prefs.getLong(KEY_MODEL_VERSION, 0L)

    private fun setLocalModelVersion(version: Long) =
        prefs.edit().putLong(KEY_MODEL_VERSION, version).apply()
}
