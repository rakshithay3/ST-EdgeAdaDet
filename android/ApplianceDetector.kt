// ApplianceDetector.kt — ST-EdgeAdaDet Layer 1
// Place in: app/src/main/java/com/yourapp/detection/ApplianceDetector.kt
//
// build.gradle dependencies:
//   implementation 'org.tensorflow:tensorflow-lite:2.15.0'
//   implementation 'org.tensorflow:tensorflow-lite-task-vision:0.4.4'
//   implementation 'org.tensorflow:tensorflow-lite-support:0.4.4'

package com.yourapp.detection

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.task.vision.detector.ObjectDetector
import org.tensorflow.lite.task.vision.detector.ObjectDetector.ObjectDetectorOptions
import java.io.File

class ApplianceDetector(context: Context, modelFile: File? = null) {

    // ── Set this from calibrate.py output (threshold_config.json) ──────────
    private val TAU_HIGH = 0.68f

    private val detector: ObjectDetector

    init {
        val options = ObjectDetectorOptions.builder()
            .setMaxResults(5)
            .setScoreThreshold(0.01f)   // low — we apply TAU_HIGH ourselves
            .build()

        detector = if (modelFile != null && modelFile.exists()) {
            // Use OTA-updated model from internal storage
            ObjectDetector.createFromFileAndOptions(modelFile, options)
        } else {
            // Fallback to bundled model in assets
            ObjectDetector.createFromFileAndOptions(context, "appliance_detector_int8.tflite", options)
        }
    }

    // ── Result types ─────────────────────────────────────────────────────────
    sealed class DetectionResult {
        data class Accepted(
            val label: String,
            val score: Float,
            val box: RectF
        ) : DetectionResult()

        data class Escalate(
            val croppedImage: Bitmap,
            val boundingBox: RectF?,
            val topScore: Float     // for logging/analytics
        ) : DetectionResult()
    }

    // ── Main detection call ──────────────────────────────────────────────────
    suspend fun detect(bitmap: Bitmap): DetectionResult = withContext(Dispatchers.Default) {
        val tensorImage = TensorImage.fromBitmap(bitmap)
        val results = detector.detect(tensorImage)

        // Pick highest-confidence detection
        val top = results.maxByOrNull { it.categories.firstOrNull()?.score ?: 0f }
        val topScore = top?.categories?.firstOrNull()?.score ?: 0f

        if (top != null && topScore >= TAU_HIGH) {
            val cat = top.categories.first()
            DetectionResult.Accepted(
                label = cat.label,
                score = cat.score,
                box   = top.boundingBox
            )
        } else {
            // Escalate to Layer 3
            val box  = top?.boundingBox
            val crop = if (box != null) cropBitmap(bitmap, box) else bitmap
            DetectionResult.Escalate(
                croppedImage = crop,
                boundingBox  = box,
                topScore     = topScore
            )
        }
    }

    // ── Helpers ──────────────────────────────────────────────────────────────
    private fun cropBitmap(src: Bitmap, box: RectF): Bitmap {
        val l = box.left.coerceAtLeast(0f).toInt()
        val t = box.top.coerceAtLeast(0f).toInt()
        val w = box.width().toInt().coerceAtMost(src.width - l).coerceAtLeast(1)
        val h = box.height().toInt().coerceAtMost(src.height - t).coerceAtLeast(1)
        return Bitmap.createBitmap(src, l, t, w, h)
    }

    fun close() {
        detector.close()
    }
}
