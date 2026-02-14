package com.fabricdefect.app

import android.Manifest
import android.content.ContentResolver
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.media.MediaMetadataRetriever
import android.os.Bundle
import android.util.Log
import android.view.View
import android.view.animation.AccelerateDecelerateInterpolator
import android.widget.Toast
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.widget.ImageView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.fabricdefect.app.databinding.ActivityMainBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.IOException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private var objectDetector: ObjectDetector? = null
    private var isProcessing = false

    private var cameraProvider: ProcessCameraProvider? = null
    private var boundCamera: Camera? = null
    private var torchSupported: Boolean = false
    private var torchEnabled: Boolean = false

    private enum class Mode { LIVE, IMAGE, VIDEO }
    private var currentMode: Mode = Mode.LIVE

    private val uiInterpolator = AccelerateDecelerateInterpolator()
    private val uiAnimDuration = 220L

    // Zoom (Image/Video modes only)
    private var zoomEnabled = false
    private val zoomMatrix = Matrix()
    private var scaleDetector: ScaleGestureDetector? = null
    private var isDragging = false
    private var lastTouchX = 0f
    private var lastTouchY = 0f
    // Base (fit-to-screen) scale for the current displayed bitmap.
    private var baseZoomScale = 1.0f
    private val maxZoomMultiplier = 5.0f
    
    private val paint = Paint().apply {
        color = Color.RED
        style = Paint.Style.STROKE
        strokeWidth = 8f
    }
    
    private val textPaint = Paint().apply {
        color = Color.RED
        textSize = 48f
        style = Paint.Style.FILL
    }
    
    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            startCamera()
        } else {
            Toast.makeText(this, "Camera permission required", Toast.LENGTH_LONG).show()
            // Don't close the app; user can still use image/video modes.
            binding.statusText.text = "Camera permission denied"
        }
    }

    private val pickImageLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) {
            switchToMode(Mode.IMAGE)
            runImageDetection(uri)
        }
    }

    private val pickVideoLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) {
            switchToMode(Mode.VIDEO)
            runVideoDetection(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        
        // Global exception handler to prevent silent crashes
        Thread.setDefaultUncaughtExceptionHandler { _, throwable ->
            Log.e(TAG, "Uncaught exception", throwable)
        }
        
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        
        cameraExecutor = Executors.newSingleThreadExecutor()
        
        // Initialize detector
        lifecycleScope.launch {
            try {
                binding.statusText.text = "Loading model..."
                objectDetector = withContext(Dispatchers.IO) {
                    ObjectDetector(this@MainActivity)
                }
                bindUi()
                val names = objectDetector?.loadedModelNames()?.joinToString(", ") ?: ""
                binding.statusText.text = if (names.isNotBlank()) {
                    "Models loaded: $names"
                } else {
                    "Models loaded"
                }
                // Default to Live
                switchToMode(Mode.LIVE)
                checkCameraPermission()
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load model", e)
                binding.statusText.text = "Error: ${e.message}"
                Toast.makeText(this@MainActivity, "Model load failed: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun bindUi() {
        binding.btnLive.setOnClickListener {
            switchToMode(Mode.LIVE)
            checkCameraPermission()
        }
        binding.btnImage.setOnClickListener {
            // No permission needed; system picker handles it
            pickImageLauncher.launch("image/*")
        }
        binding.btnVideo.setOnClickListener {
            pickVideoLauncher.launch("video/*")
        }

        binding.btnTorch.setOnClickListener {
            toggleTorch()
        }

        // One place to handle zoom gestures.
        scaleDetector = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                if (!zoomEnabled) return false
                val current = currentZoom()
                val minZoom = baseZoomScale
                val maxZoom = baseZoomScale * maxZoomMultiplier
                val desired = (current * detector.scaleFactor).coerceIn(minZoom, maxZoom)
                val factor = desired / current
                zoomMatrix.postScale(factor, factor, detector.focusX, detector.focusY)
                binding.overlayImage.imageMatrix = zoomMatrix
                return true
            }
        })

        binding.overlayImage.setOnTouchListener { _, event ->
            if (!zoomEnabled) return@setOnTouchListener false

            scaleDetector?.onTouchEvent(event)

            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    isDragging = true
                    lastTouchX = event.x
                    lastTouchY = event.y
                }
                MotionEvent.ACTION_MOVE -> {
                    if (!scaleDetector!!.isInProgress && isDragging && currentZoom() > (baseZoomScale + 1e-3f)) {
                        val dx = event.x - lastTouchX
                        val dy = event.y - lastTouchY
                        zoomMatrix.postTranslate(dx, dy)
                        binding.overlayImage.imageMatrix = zoomMatrix
                        lastTouchX = event.x
                        lastTouchY = event.y
                    }
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    isDragging = false
                }
            }
            true
        }
    }

    private fun switchToMode(mode: Mode) {
        currentMode = mode

        // Keep toggle selection in sync (UI only).
        when (mode) {
            Mode.LIVE -> binding.btnLive.isChecked = true
            Mode.IMAGE -> binding.btnImage.isChecked = true
            Mode.VIDEO -> binding.btnVideo.isChecked = true
        }

        when (mode) {
            Mode.LIVE -> {
                // Keep camera running, but hide the raw preview so user sees only the annotated defect view.
                // PreviewView must remain attached for CameraX; INVISIBLE avoids showing it.
                binding.previewView.visibility = View.INVISIBLE
                binding.previewView.alpha = 0f
                animateVisibility(binding.overlayImage, true, slide = false)
                animateAlert(false)
                setZoomEnabled(false)
                updateTorchUi()
            }
            Mode.IMAGE, Mode.VIDEO -> {
                // Torch should never remain on outside Live.
                setTorchEnabled(false)
                stopCamera()
                // We'll show results on overlayImage
                animateVisibility(binding.previewView, false, slide = false)
                animateVisibility(binding.overlayImage, true, slide = false)
                animateAlert(false)
                setZoomEnabled(true)
                updateTorchUi()
            }
        }
    }

    private fun updateTorchUi() {
        val visible = (currentMode == Mode.LIVE) && torchSupported
        binding.btnTorch.visibility = if (visible) View.VISIBLE else View.GONE
        if (visible) {
            binding.btnTorch.text = if (torchEnabled) "Flash: On" else "Flash: Off"
            binding.btnTorch.isEnabled = boundCamera != null
            binding.btnTorch.alpha = if (binding.btnTorch.isEnabled) 1f else 0.6f
        }
    }

    private fun toggleTorch() {
        if (currentMode != Mode.LIVE) return
        if (!torchSupported) return
        setTorchEnabled(!torchEnabled)
    }

    private fun setTorchEnabled(enabled: Boolean) {
        val camera = boundCamera
        if (!torchSupported || camera == null) {
            torchEnabled = false
            updateTorchUi()
            return
        }

        try {
            torchEnabled = enabled
            camera.cameraControl.enableTorch(torchEnabled)
        } catch (e: Exception) {
            Log.w(TAG, "Torch toggle failed", e)
            torchEnabled = false
        } finally {
            updateTorchUi()
        }
    }

    private fun setZoomEnabled(enabled: Boolean) {
        zoomEnabled = enabled
        if (enabled) {
            binding.overlayImage.scaleType = ImageView.ScaleType.MATRIX
            // Matrix will be reset when a new image is set.
        } else {
            binding.overlayImage.scaleType = ImageView.ScaleType.FIT_CENTER
            zoomMatrix.reset()
            baseZoomScale = 1.0f
            binding.overlayImage.imageMatrix = zoomMatrix
        }
    }

    private fun currentZoom(): Float {
        val values = FloatArray(9)
        zoomMatrix.getValues(values)
        // MSCALE_X represents the current scale factor.
        return values[Matrix.MSCALE_X]
    }

    private fun resetZoomToFit() {
        if (!zoomEnabled) return
        val drawable = binding.overlayImage.drawable ?: return
        val viewW = binding.overlayImage.width.toFloat()
        val viewH = binding.overlayImage.height.toFloat()
        if (viewW <= 0f || viewH <= 0f) return

        val imgW = drawable.intrinsicWidth.toFloat()
        val imgH = drawable.intrinsicHeight.toFloat()
        if (imgW <= 0f || imgH <= 0f) return

        val scale = minOf(viewW / imgW, viewH / imgH)
        val dx = (viewW - imgW * scale) / 2f
        val dy = (viewH - imgH * scale) / 2f

        zoomMatrix.reset()
        baseZoomScale = scale
        zoomMatrix.postScale(scale, scale)
        zoomMatrix.postTranslate(dx, dy)
        binding.overlayImage.imageMatrix = zoomMatrix
    }

    private fun animateVisibility(view: View, visible: Boolean, slide: Boolean) {
        if (visible && view.visibility == View.VISIBLE) return
        if (!visible && view.visibility != View.VISIBLE) return

        val distance = if (slide) 18f * resources.displayMetrics.density else 0f
        view.animate().cancel()

        if (visible) {
            view.alpha = 0f
            view.translationY = distance
            view.visibility = View.VISIBLE
            view.animate()
                .alpha(1f)
                .translationY(0f)
                .setDuration(uiAnimDuration)
                .setInterpolator(uiInterpolator)
                .start()
        } else {
            view.animate()
                .alpha(0f)
                .translationY(distance)
                .setDuration(uiAnimDuration)
                .setInterpolator(uiInterpolator)
                .withEndAction {
                    view.visibility = View.GONE
                    view.alpha = 1f
                    view.translationY = 0f
                }
                .start()
        }
    }

    private fun animateAlert(show: Boolean) {
        val v = binding.alertCard
        v.animate().cancel()
        if (show) {
            if (v.visibility != View.VISIBLE) {
                v.visibility = View.VISIBLE
                v.alpha = 0f
                v.scaleX = 0.92f
                v.scaleY = 0.92f
                v.translationY = -10f * resources.displayMetrics.density
            }
            v.animate()
                .alpha(1f)
                .scaleX(1f)
                .scaleY(1f)
                .translationY(0f)
                .setDuration(uiAnimDuration)
                .setInterpolator(uiInterpolator)
                .start()
        } else {
            if (v.visibility != View.VISIBLE) return
            v.animate()
                .alpha(0f)
                .scaleX(0.96f)
                .scaleY(0.96f)
                .setDuration(uiAnimDuration)
                .setInterpolator(uiInterpolator)
                .withEndAction {
                    v.visibility = View.GONE
                    v.alpha = 1f
                    v.scaleX = 1f
                    v.scaleY = 1f
                    v.translationY = 0f
                }
                .start()
        }
    }
    
    private fun checkCameraPermission() {
        when {
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) 
                == PackageManager.PERMISSION_GRANTED -> startCamera()
            else -> requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }
    
    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            this.cameraProvider = cameraProvider
            
            val preview = Preview.Builder()
                .build()
                .also {
                    it.setSurfaceProvider(binding.previewView.surfaceProvider)
                }
            
            val imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor) { image ->
                        processImage(image)
                    }
                }
            
            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
            
            try {
                cameraProvider.unbindAll()
                val camera = cameraProvider.bindToLifecycle(
                    this, cameraSelector, preview, imageAnalyzer
                )
                boundCamera = camera
                torchSupported = camera.cameraInfo.hasFlashUnit()
                if (!torchSupported) {
                    torchEnabled = false
                }
                runOnUiThread {
                    binding.statusText.text = "Ready - Point camera at fabric"
                    updateTorchUi()
                }
            } catch (e: Exception) {
                Log.e(TAG, "Camera binding failed", e)
                boundCamera = null
                torchSupported = false
                torchEnabled = false
                runOnUiThread { updateTorchUi() }
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun stopCamera() {
        try {
            // Best-effort: ensure torch is off when stopping camera.
            try {
                boundCamera?.cameraControl?.enableTorch(false)
            } catch (_: Exception) {
                // ignore
            }
            torchEnabled = false
            boundCamera = null
            torchSupported = false
            cameraProvider?.unbindAll()
            runOnUiThread { updateTorchUi() }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to stop camera", e)
        }
    }
    
    private fun processImage(imageProxy: ImageProxy) {
        if (currentMode != Mode.LIVE || isProcessing || objectDetector == null) {
            imageProxy.close()
            return
        }
        
        isProcessing = true
        
        lifecycleScope.launch(Dispatchers.Default) {
            try {
                val bitmap = imageProxy.toBitmap()
                val upright = rotateBitmapIfNeeded(bitmap, imageProxy.imageInfo.rotationDegrees)
                val detections = objectDetector?.detect(upright) ?: emptyList()

                val rendered = renderDetections(upright, detections)
                withContext(Dispatchers.Main) {
                    // Live: avoid per-frame fade animations (causes visible blinking).
                    binding.overlayImage.setImageBitmap(rendered.bitmap)
                    updateStatus(rendered.hasDefect, rendered.maxConfidence)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Detection failed", e)
            } finally {
                imageProxy.close()
                isProcessing = false
            }
        }
    }

    private fun rotateBitmapIfNeeded(source: Bitmap, rotationDegrees: Int): Bitmap {
        val degrees = ((rotationDegrees % 360) + 360) % 360
        if (degrees == 0) return source
        val m = Matrix()
        m.postRotate(degrees.toFloat())
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, m, true)
    }

    private data class RenderResult(val bitmap: Bitmap, val hasDefect: Boolean, val maxConfidence: Float)

    private fun renderDetections(source: Bitmap, detections: List<Detection>): RenderResult {
        val resultBitmap = source.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(resultBitmap)
        var hasDefect = false
        var maxConfidence = 0f
        for (detection in detections) {
            hasDefect = true
            maxConfidence = maxOf(maxConfidence, detection.confidence)
            canvas.drawRect(detection.boundingBox, paint)
            canvas.drawText(
                "Defect ${(detection.confidence * 100).toInt()}%",
                detection.boundingBox.left,
                detection.boundingBox.top - 10,
                textPaint
            )
        }
        return RenderResult(resultBitmap, hasDefect, maxConfidence)
    }

    private fun updateStatus(hasDefect: Boolean, maxConfidence: Float) {
        val statusView = binding.statusText
        statusView.animate().cancel()

        val runSummary = objectDetector?.lastRunSummary().orEmpty().trim()
        fun withSummary(base: String): String {
            return if (runSummary.isNotBlank()) "$base\n$runSummary" else base
        }

        statusView.animate()
            .alpha(0.0f)
            .scaleX(0.98f)
            .scaleY(0.98f)
            .setDuration(120L)
            .setInterpolator(uiInterpolator)
            .withEndAction {
                if (hasDefect) {
                    statusView.text = withSummary("⚠️ DEFECT DETECTED (${(maxConfidence * 100).toInt()}%)")
                    statusView.setTextColor(Color.RED)
                    animateAlert(true)
                } else {
                    statusView.text = withSummary("✓ No defects detected")
                    // Slightly nicer green than the default.
                    statusView.setTextColor(Color.rgb(46, 204, 113))
                    animateAlert(false)
                }
                statusView.animate()
                    .alpha(1.0f)
                    .scaleX(1.0f)
                    .scaleY(1.0f)
                    .setDuration(uiAnimDuration)
                    .setInterpolator(uiInterpolator)
                    .start()
            }
            .start()
    }

    private fun runImageDetection(uri: android.net.Uri) {
        if (objectDetector == null) return
        lifecycleScope.launch(Dispatchers.Default) {
            try {
                withContext(Dispatchers.Main) {
                    binding.statusText.text = "Processing image..."
                    binding.statusText.setTextColor(Color.WHITE)
                }
                val bitmap = loadBitmapFromUri(contentResolver, uri)
                val detections = objectDetector?.detect(bitmap) ?: emptyList()
                val rendered = renderDetections(bitmap, detections)
                withContext(Dispatchers.Main) {
                    binding.overlayImage.animate().cancel()
                    binding.overlayImage.animate()
                        .alpha(0f)
                        .setDuration(90L)
                        .withEndAction {
                            binding.overlayImage.setImageBitmap(rendered.bitmap)
                            binding.overlayImage.animate()
                                .alpha(1f)
                                .setDuration(uiAnimDuration)
                                .setInterpolator(uiInterpolator)
                                .start()

                            // Enable pinch-to-zoom after displaying the image.
                            binding.overlayImage.post { resetZoomToFit() }
                        }
                        .start()
                    updateStatus(rendered.hasDefect, rendered.maxConfidence)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Image detection failed", e)
                withContext(Dispatchers.Main) {
                    binding.statusText.text = "Error: ${e.message}"
                    binding.statusText.setTextColor(Color.RED)
                }
            }
        }
    }

    private fun runVideoDetection(uri: android.net.Uri) {
        if (objectDetector == null) return
        lifecycleScope.launch(Dispatchers.Default) {
            val retriever = MediaMetadataRetriever()
            try {
                withContext(Dispatchers.Main) {
                    binding.statusText.text = "Processing video..."
                    binding.statusText.setTextColor(Color.WHITE)
                }

                retriever.setDataSource(this@MainActivity, uri)
                val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull() ?: 0L

                // Sample up to 10 frames across the video to keep it fast.
                val samples = when {
                    durationMs <= 0L -> 5
                    else -> minOf(10, maxOf(5, (durationMs / 1000L).toInt()))
                }

                var bestRendered: RenderResult? = null
                var bestConfidence = 0f
                var anyDefect = false

                for (i in 0 until samples) {
                    val posMs = if (durationMs > 0L) (i.toLong() * durationMs) / samples else (i * 500L)
                    val frame = retriever.getFrameAtTime(posMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                        ?: continue

                    val detections = objectDetector?.detect(frame) ?: emptyList()
                    val rendered = renderDetections(frame, detections)

                    anyDefect = anyDefect || rendered.hasDefect
                    if (rendered.maxConfidence >= bestConfidence) {
                        bestConfidence = rendered.maxConfidence
                        bestRendered = rendered
                    }
                }

                withContext(Dispatchers.Main) {
                    if (bestRendered != null) {
                        binding.overlayImage.animate().cancel()
                        binding.overlayImage.animate()
                            .alpha(0f)
                            .setDuration(90L)
                            .withEndAction {
                                binding.overlayImage.setImageBitmap(bestRendered!!.bitmap)
                                binding.overlayImage.animate()
                                    .alpha(1f)
                                    .setDuration(uiAnimDuration)
                                    .setInterpolator(uiInterpolator)
                                    .start()
                            }
                            .start()

                        // Allow zooming the selected best frame.
                        binding.overlayImage.post { resetZoomToFit() }
                        updateStatus(anyDefect, bestConfidence)
                    } else {
                        binding.statusText.text = "Could not read video frames"
                        binding.statusText.setTextColor(Color.RED)
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Video detection failed", e)
                withContext(Dispatchers.Main) {
                    binding.statusText.text = "Error: ${e.message}"
                    binding.statusText.setTextColor(Color.RED)
                }
            } finally {
                try {
                    retriever.release()
                } catch (_: Exception) {
                }
            }
        }
    }

    private fun loadBitmapFromUri(resolver: ContentResolver, uri: android.net.Uri): Bitmap {
        // Use ImageDecoder on API 28+, otherwise fall back.
        return if (android.os.Build.VERSION.SDK_INT >= 28) {
            val src = android.graphics.ImageDecoder.createSource(resolver, uri)
            android.graphics.ImageDecoder.decodeBitmap(src) { decoder, _, _ ->
                decoder.isMutableRequired = true
            }
        } else {
            @Suppress("DEPRECATION")
            val stream = resolver.openInputStream(uri) ?: throw IOException("Unable to open image")
            stream.use {
                android.graphics.BitmapFactory.decodeStream(it)
                    ?: throw IOException("Unable to decode image")
            }
        }
    }
    
    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        objectDetector?.close()
    }
    
    companion object {
        private const val TAG = "FabricDefectApp"
    }
}

// Extension function to convert ImageProxy to Bitmap
fun ImageProxy.toBitmap(): Bitmap {
    val planeProxy = planes[0]
    val buffer = planeProxy.buffer
    buffer.rewind()
    val bytes = ByteArray(buffer.remaining())
    buffer.get(bytes)
    
    val yuvImage = android.graphics.YuvImage(
        bytes,
        android.graphics.ImageFormat.NV21,
        width,
        height,
        null
    )
    
    val out = java.io.ByteArrayOutputStream()
    yuvImage.compressToJpeg(android.graphics.Rect(0, 0, width, height), 100, out)
    val imageBytes = out.toByteArray()
    return android.graphics.BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
        ?: Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
}
