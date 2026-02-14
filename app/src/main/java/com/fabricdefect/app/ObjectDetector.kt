package com.fabricdefect.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.nio.FloatBuffer
import java.util.Collections

data class Detection(
    val boundingBox: RectF,
    val confidence: Float,
    val classId: Int
)

class ObjectDetector(context: Context) {
    private val ortEnvironment: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val ortSessions: List<Pair<String, OrtSession>>

    @Volatile
    private var lastRunSummary: String = ""
    
    private val inputSize = 640
    // Match web defaults more closely; also helps older models contribute.
    private val confThreshold = 0.10f
    private val iouThreshold = 0.45f

    private data class Letterbox(
        val scale: Float,
        val padX: Float,
        val padY: Float,
    )
    
    init {
        // Load models from assets with proper error handling.
        // Requirement: always use all 3 models by default.
        // On Android we use ONNX Runtime, so these must be provided as ONNX assets.
        try {
            val requiredAssets = listOf(
                "best.onnx" to "best",
                "best_old.onnx" to "best_old",
                "yolo11n.onnx" to "yolo11n",
            )

            val sessionOptions = OrtSession.SessionOptions()
            val sessions = mutableListOf<Pair<String, OrtSession>>()

            val missing = mutableListOf<String>()
            for ((assetName, label) in requiredAssets) {
                try {
                    Log.i(TAG, "Loading ONNX model asset: $assetName")
                    val modelBytes = context.assets.open(assetName).readBytes()
                    Log.i(TAG, "$assetName bytes read: ${modelBytes.size}")
                    val session = ortEnvironment.createSession(modelBytes, sessionOptions)
                    Log.i(TAG, "$assetName loaded. Input names: ${session.inputNames}")
                    Log.i(TAG, "$assetName loaded. Output names: ${session.outputNames}")
                    sessions.add(label to session)
                } catch (e: Exception) {
                    Log.e(TAG, "Missing/failed to load required asset: $assetName", e)
                    missing.add(assetName)
                }
            }

            if (missing.isNotEmpty()) {
                // Requirement says all 3 must be used; fail fast if any is missing.
                throw RuntimeException("Missing required model assets: ${missing.joinToString(", ")}")
            }

            ortSessions = sessions.toList()
            Log.i(TAG, "Loaded ${ortSessions.size} model session(s): ${ortSessions.map { it.first }}")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load model(s): ${e.message}", e)
            throw RuntimeException("Failed to load ONNX model(s): ${e.message}", e)
        }
    }

    fun loadedModelNames(): List<String> = ortSessions.map { it.first }
    
    fun detect(bitmap: Bitmap): List<Detection> {
        // Preprocess: YOLO-style letterbox (preserve aspect ratio + padding)
        val (letterboxed, lb) = letterbox(bitmap)
        val inputData = preprocessToFloatArray(letterboxed)

        // Run inference across all loaded sessions and union results.
        val allDetections = mutableListOf<Detection>()
        val perModelCounts = LinkedHashMap<String, Int>()
        val perModelMax = LinkedHashMap<String, Float>()
        val perModelCandidateMax = LinkedHashMap<String, Float>()

        for ((label, session) in ortSessions) {
            val inputName = session.inputNames.iterator().next()
            val inputTensor = OnnxTensor.createTensor(
                ortEnvironment,
                FloatBuffer.wrap(inputData),
                longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
            )
            val inputs = Collections.singletonMap(inputName, inputTensor)

            val outputs = session.run(inputs)
            try {
                val value = outputs[0].value
                val tensorInfo = outputs[0].info as TensorInfo
                val shape = tensorInfo.shape

                val (detections, candMax) = postprocessAny(value, shape, bitmap.width, bitmap.height, lb)
                allDetections.addAll(detections)

                perModelCounts[label] = detections.size
                var localMax = 0f
                for (d in detections) localMax = maxOf(localMax, d.confidence)
                perModelMax[label] = localMax
                perModelCandidateMax[label] = candMax

                Log.d(TAG, "Model $label produced ${detections.size} detection(s)")
            } finally {
                try {
                    inputTensor.close()
                } catch (_: Exception) {
                    // ignore
                }
                outputs.close()
            }
        }

        lastRunSummary = ortSessions.joinToString("  ") { (label, _) ->
            val c = perModelCounts[label] ?: 0
            val m = perModelMax[label] ?: 0f
            val cm = perModelCandidateMax[label] ?: 0f
            if (c == 0 && cm > 0f) {
                "$label=0 (max ${(cm * 100).toInt()}%)"
            } else {
                "$label=$c@${(m * 100).toInt()}%"
            }
        }

        // Final NMS across all models
        return nms(allDetections)
    }

    fun lastRunSummary(): String = lastRunSummary

    private fun postprocessAny(
        value: Any?,
        shape: LongArray,
        origWidth: Int,
        origHeight: Int,
        lb: Letterbox,
    ): Pair<List<Detection>, Float> {
        if (value == null) return emptyList<Detection>() to 0f

        // Two common formats we support:
        // - YOLOv5 ONNX: [1, N, 5+nc] (xywh + obj + classes...)
        // - Ultralytics YOLO11 ONNX: [1, 84, 8400] (xywh + classes..., no explicit obj)
        // We flatten and index based on shape.

        val s = shape.filter { it > 0 }.toLongArray()
        if (s.isEmpty()) return emptyList<Detection>() to 0f

        // Convert to a simple 3D view when possible.
        val dims = when (s.size) {
            1 -> longArrayOf(1, 1, s[0])
            2 -> longArrayOf(1, s[0], s[1])
            else -> longArrayOf(s[0], s[1], s[2])
        }

        val flat = flattenToFloatArray(value)
        if (flat.isEmpty()) return emptyList<Detection>() to 0f

        val d0 = dims[0].toInt().coerceAtLeast(1)
        val d1 = dims[1].toInt().coerceAtLeast(1)
        val d2 = dims[2].toInt().coerceAtLeast(1)

        // We only support batch=1 at runtime.
        val batch = if (d0 == 1) 1 else d0
        if (batch != 1) {
            Log.w(TAG, "Unexpected batch dimension: $batch")
        }

        val detections = mutableListOf<Detection>()

        // Heuristic: if middle dim is small (<= 256) and last dim is large, treat as [1, features, anchors]
        // (Ultralytics YOLOv8/11). Otherwise treat as [1, anchors, features] (YOLOv5 export).
        val featuresFirst = d1 in 5..256 && d2 > d1

        fun getFeat(anchorIndex: Int, featIndex: Int): Float {
            // dims assumed [1, d1, d2] row-major
            // index = ((0 * d1 + i) * d2 + j)
            return if (featuresFirst) {
                flat[featIndex * d2 + anchorIndex]
            } else {
                flat[anchorIndex * d2 + featIndex]
            }
        }

        val anchorCount = if (featuresFirst) d2 else d1
        val featCount = if (featuresFirst) d1 else d2

        if (featCount < 5) return emptyList<Detection>() to 0f

        // Determine if we have explicit objectness.
        // - YOLOv5 ONNX: anchors-first [1, N, 5+nc] → featuresFirst=false, has objectness at idx 4
        // - YOLOv8/11 ONNX: features-first [1, 4+nc, N] → featuresFirst=true, NO objectness
        // When featuresFirst is true, it's always a YOLOv8/11-style output (no obj).
        // When featuresFirst is false, it's YOLOv5-style (has obj at index 4).
        val hasObj = !featuresFirst

        // Determine if coordinates are normalized (0..1) or already in pixels.
        // Sample a few anchors and check magnitude.
        var coordMax = 0f
        val sampleN = minOf(anchorCount, 32)
        for (i in 0 until sampleN) {
            coordMax = maxOf(coordMax, getFeat(i, 0), getFeat(i, 1), getFeat(i, 2), getFeat(i, 3))
        }
        val coordsNormalized = coordMax in 0f..1.5f

        // For YOLO11 exports, class scores are sometimes logits (not probabilities).
        // If they look like logits, apply sigmoid.
        val classStart = if (hasObj) 5 else 4
        val classCount = featCount - classStart
        if (classCount <= 0) return emptyList<Detection>() to 0f

        var clsMin = Float.POSITIVE_INFINITY
        var clsMax = Float.NEGATIVE_INFINITY
        val clsSampleAnchors = minOf(anchorCount, 32)
        val clsSampleClasses = minOf(classCount, 8)
        for (i in 0 until clsSampleAnchors) {
            for (c in 0 until clsSampleClasses) {
                val v = getFeat(i, classStart + c)
                clsMin = minOf(clsMin, v)
                clsMax = maxOf(clsMax, v)
            }
        }
        val clsLooksLikeLogits = (clsMax > 1.5f || clsMin < -0.5f)

        var objLooksLikeLogits = false
        if (hasObj) {
            var objMin = Float.POSITIVE_INFINITY
            var objMax = Float.NEGATIVE_INFINITY
            for (i in 0 until minOf(anchorCount, 32)) {
                val v = getFeat(i, 4)
                objMin = minOf(objMin, v)
                objMax = maxOf(objMax, v)
            }
            objLooksLikeLogits = (objMax > 1.5f || objMin < -0.5f)
        }

        fun sigmoid(x: Float): Float {
            return if (x >= 0f) {
                val z = kotlin.math.exp(-x)
                1f / (1f + z)
            } else {
                val z = kotlin.math.exp(x)
                z / (1f + z)
            }
        }

        fun clsProb(x: Float): Float = if (clsLooksLikeLogits) sigmoid(x) else x
        fun objProb(x: Float): Float = if (objLooksLikeLogits) sigmoid(x) else x

        var candidateMax = 0f
        for (i in 0 until anchorCount) {
            val cx0 = getFeat(i, 0)
            val cy0 = getFeat(i, 1)
            val w0 = getFeat(i, 2)
            val h0 = getFeat(i, 3)

            val cx = if (coordsNormalized) cx0 * inputSize else cx0
            val cy = if (coordsNormalized) cy0 * inputSize else cy0
            val w = if (coordsNormalized) w0 * inputSize else w0
            val h = if (coordsNormalized) h0 * inputSize else h0

            var bestClassConf = 0f
            var bestClassId = 0

            for (c in 0 until classCount) {
                val classConf = clsProb(getFeat(i, classStart + c))
                if (classConf > bestClassConf) {
                    bestClassConf = classConf
                    bestClassId = c
                }
            }

            // If obj is missing (YOLO11), treat obj as 1.0.
            val objConf = if (hasObj) objProb(getFeat(i, 4)) else 1.0f
            val conf = objConf * bestClassConf
            candidateMax = maxOf(candidateMax, conf)
            if (conf < confThreshold) continue

            // Map from letterboxed input coordinates back to original bitmap coordinates.
            val x1 = (cx - w / 2f) - lb.padX
            val y1 = (cy - h / 2f) - lb.padY
            val x2 = (cx + w / 2f) - lb.padX
            val y2 = (cy + h / 2f) - lb.padY

            val left = (x1 / lb.scale).coerceIn(0f, origWidth.toFloat())
            val top = (y1 / lb.scale).coerceIn(0f, origHeight.toFloat())
            val right = (x2 / lb.scale).coerceIn(0f, origWidth.toFloat())
            val bottom = (y2 / lb.scale).coerceIn(0f, origHeight.toFloat())
            val box = RectF(left, top, right, bottom)

            detections.add(Detection(box, conf, bestClassId))
        }

        return nms(detections) to candidateMax
    }

    private fun letterbox(src: Bitmap): Pair<Bitmap, Letterbox> {
        val w = src.width
        val h = src.height
        if (w <= 0 || h <= 0) {
            val blank = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
            blank.eraseColor(Color.rgb(114, 114, 114))
            return blank to Letterbox(scale = 1f, padX = 0f, padY = 0f)
        }

        val scale = minOf(inputSize.toFloat() / w.toFloat(), inputSize.toFloat() / h.toFloat())
        val newW = (w * scale).toInt().coerceAtLeast(1)
        val newH = (h * scale).toInt().coerceAtLeast(1)
        val resized = Bitmap.createScaledBitmap(src, newW, newH, true)

        val out = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        out.eraseColor(Color.rgb(114, 114, 114))
        val canvas = Canvas(out)
        val padX = (inputSize - newW) / 2f
        val padY = (inputSize - newH) / 2f
        canvas.drawBitmap(resized, padX, padY, null)

        return out to Letterbox(scale = scale, padX = padX, padY = padY)
    }

    private fun flattenToFloatArray(value: Any): FloatArray {
        return when (value) {
            is FloatArray -> value
            is Array<*> -> {
                val out = ArrayList<Float>(1024)
                fun walk(v: Any?) {
                    when (v) {
                        null -> Unit
                        is FloatArray -> for (f in v) out.add(f)
                        is Array<*> -> for (e in v) walk(e)
                        else -> Unit
                    }
                }
                walk(value)
                out.toFloatArray()
            }
            else -> FloatArray(0)
        }
    }
    
    private fun preprocessToFloatArray(bitmap: Bitmap): FloatArray {
        val pixels = IntArray(inputSize * inputSize)
        bitmap.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

        // YOLO expects NCHW format, normalized to [0, 1]
        val out = FloatArray(1 * 3 * inputSize * inputSize)
        var idx = 0
        for (c in 0 until 3) {
            for (y in 0 until inputSize) {
                for (x in 0 until inputSize) {
                    val pixel = pixels[y * inputSize + x]
                    val value = when (c) {
                        0 -> ((pixel shr 16) and 0xFF) / 255f  // R
                        1 -> ((pixel shr 8) and 0xFF) / 255f   // G
                        else -> (pixel and 0xFF) / 255f         // B
                    }
                    out[idx++] = value
                }
            }
        }
        return out
    }
    
    private fun postprocess(output: Array<Array<FloatArray>>, origWidth: Int, origHeight: Int): List<Detection> {
        // YOLOv5 output: [1, num_detections, num_classes + 5]
        // Each detection: [x_center, y_center, width, height, obj_conf, class1_conf, class2_conf, ...]
        
        val detections = mutableListOf<Detection>()
        val numDetections = output[0].size
        val numClasses = output[0][0].size - 5
        
        val scaleX = origWidth.toFloat() / inputSize
        val scaleY = origHeight.toFloat() / inputSize
        
        for (i in 0 until numDetections) {
            val det = output[0][i]
            val objConf = det[4]
            
            if (objConf < confThreshold) continue
            
            // Find best class
            var maxClassConf = 0f
            var maxClassId = 0
            for (c in 0 until numClasses) {
                val classConf = det[5 + c]
                if (classConf > maxClassConf) {
                    maxClassConf = classConf
                    maxClassId = c
                }
            }
            
            val confidence = objConf * maxClassConf
            if (confidence < confThreshold) continue
            
            // Convert to corner coordinates
            val cx = det[0]
            val cy = det[1]
            val w = det[2]
            val h = det[3]
            
            val left = (cx - w / 2) * scaleX
            val top = (cy - h / 2) * scaleY
            val right = (cx + w / 2) * scaleX
            val bottom = (cy + h / 2) * scaleY
            
            detections.add(
                Detection(
                    boundingBox = RectF(left, top, right, bottom),
                    confidence = confidence,
                    classId = maxClassId
                )
            )
        }
        
        // Apply NMS
        return nms(detections)
    }
    
    private fun nms(detections: List<Detection>): List<Detection> {
        if (detections.isEmpty()) return emptyList()
        
        val sorted = detections.sortedByDescending { it.confidence }.toMutableList()
        val result = mutableListOf<Detection>()
        
        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            result.add(best)
            
            sorted.removeAll { detection ->
                iou(best.boundingBox, detection.boundingBox) > iouThreshold
            }
        }
        
        return result
    }
    
    private fun iou(a: RectF, b: RectF): Float {
        val intersectLeft = maxOf(a.left, b.left)
        val intersectTop = maxOf(a.top, b.top)
        val intersectRight = minOf(a.right, b.right)
        val intersectBottom = minOf(a.bottom, b.bottom)
        
        val intersectArea = maxOf(0f, intersectRight - intersectLeft) * 
                            maxOf(0f, intersectBottom - intersectTop)
        
        val aArea = (a.right - a.left) * (a.bottom - a.top)
        val bArea = (b.right - b.left) * (b.bottom - b.top)
        
        return intersectArea / (aArea + bArea - intersectArea)
    }
    
    fun close() {
        for ((_, session) in ortSessions) {
            try {
                session.close()
            } catch (_: Exception) {
                // ignore
            }
        }
        ortEnvironment.close()
    }
    
    companion object {
        private const val TAG = "ObjectDetector"
    }
}
