package com.surendramaran.yolov8tflite

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.util.Log
import android.view.View
import android.net.Uri
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.AspectRatio
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.surendramaran.yolov8tflite.Constants.LABELS_PATH
import com.surendramaran.yolov8tflite.Constants.MODEL_PATH
import com.surendramaran.yolov8tflite.databinding.ActivityMainBinding
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity(), Detector.DetectorListener {
    private lateinit var binding: ActivityMainBinding
    private val isFrontCamera = false

    private var preview: Preview? = null
    private var imageAnalyzer: ImageAnalysis? = null
    private var camera: Camera? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private lateinit var detector: Detector

    private var detectorRunning = false

    private lateinit var cameraExecutor: ExecutorService

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            cameraProvider  = cameraProviderFuture.get()
            bindCameraUseCases()
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindCameraUseCases() {
        val cameraProvider = cameraProvider ?: throw IllegalStateException("Camera initialization failed.")

        val rotation = binding.viewFinder.display.rotation

        val cameraSelector = CameraSelector
            .Builder()
            .requireLensFacing(CameraSelector.LENS_FACING_BACK)
            .build()

        preview =  Preview.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setTargetRotation(rotation)
            .build()

        imageAnalyzer = ImageAnalysis.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setTargetRotation(binding.viewFinder.display.rotation)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        imageAnalyzer?.setAnalyzer(cameraExecutor) { imageProxy ->
            val bitmapBuffer =
                Bitmap.createBitmap(
                    imageProxy.width,
                    imageProxy.height,
                    Bitmap.Config.ARGB_8888
                )
            imageProxy.use { bitmapBuffer.copyPixelsFromBuffer(imageProxy.planes[0].buffer) }
            imageProxy.close()

            val matrix = Matrix().apply {
                postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())

                if (isFrontCamera) {
                    postScale(
                        -1f,
                        1f,
                        imageProxy.width.toFloat(),
                        imageProxy.height.toFloat()
                    )
                }
            }

            val rotatedBitmap = Bitmap.createBitmap(
                bitmapBuffer, 0, 0, bitmapBuffer.width, bitmapBuffer.height,
                matrix, true
            )

            detector.detect(rotatedBitmap)
        }

        cameraProvider.unbindAll()

        try {
            camera = cameraProvider.bindToLifecycle(
                this,
                cameraSelector,
                preview,
                imageAnalyzer
            )

            preview?.setSurfaceProvider(binding.viewFinder.surfaceProvider)
        } catch(exc: Exception) {
            Log.e(TAG, "Use case binding failed", exc)
        }
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }
    private fun stopCamera() {
    try {
        cameraProvider?.unbindAll()
        Log.d(TAG, "Camera stopped successfully.")
    } catch (e: Exception) {
        Log.e(TAG, "Error stopping camera", e)
    }
}

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()) {
        if (it[Manifest.permission.CAMERA] == true) { startCamera() }
    }

    private val pickVideoLauncher = registerForActivityResult(
    ActivityResultContracts.GetContent()
) { uri ->
    uri?.let {
        startVideoInference(uri)
        binding.btnStopVideo.visibility = View.VISIBLE
        binding.btnSelectVideo.visibility = View.GONE
    }
}

private var videoDecoderExecutor: ExecutorService? = null
private var stopVideoFlag = false

private fun startVideoInference(videoUri: Uri) {
    binding.viewFinder.visibility = View.GONE
    binding.videoPreview.visibility = View.VISIBLE
    binding.videoPreview.setImageBitmap(null)
    stopVideoFlag = false
// ... inside startVideoInference function
    binding.videoPreview.post {
        val overlayWidth = binding.videoPreview.width.takeIf { it > 0 } ?: 1
        val overlayHeight = binding.videoPreview.height.takeIf { it > 0 } ?: 1

        // The OverlayView will get the necessary dimensions when setResults is called.
        // We just need to set the layout params to match the video preview.
        binding.overlay.layoutParams.width = overlayWidth
        binding.overlay.layoutParams.height = overlayHeight
        binding.overlay.requestLayout()

        binding.overlay.setOverlaySize(overlayWidth, overlayHeight)
        binding.overlay.clear()

        videoDecoderExecutor = Executors.newSingleThreadExecutor()
        videoDecoderExecutor?.execute {
            decodeVideoFramesFast(videoUri)
        }
    }
//...


}

    private fun decodeVideoFramesFast(videoUri: Uri, frameSkip: Int = 1) {
        val retriever = android.media.MediaMetadataRetriever()
        try {
            retriever.setDataSource(this, videoUri)
            val durationMs = retriever.extractMetadata(
                android.media.MediaMetadataRetriever.METADATA_KEY_DURATION
            )?.toLong() ?: 0L

            var timeUs = 0L
            val frameIntervalUs = 33_000L // ~30fps
            var frameCount = 0

            while (timeUs < durationMs * 1000 && !stopVideoFlag) {
                // Skip frames if frameSkip > 0
                if (frameSkip > 0 && frameCount % (frameSkip + 1) != 0) {
                    timeUs += frameIntervalUs
                    frameCount++
                    continue
                }

                val frameBitmap = try {
                    retriever.getFrameAtTime(timeUs, android.media.MediaMetadataRetriever.OPTION_CLOSEST)
                } catch (e: Exception) {
                    null
                }

                frameBitmap?.let { bitmap ->
                    // Convert to ARGB_8888 once
                    val argbBitmap = bitmap.copy(Bitmap.Config.ARGB_8888, true)

                    // Resize to detector input
                    val targetWidth = detector.getInputWidth().takeIf { it > 0 } ?: 256
                    val targetHeight = detector.getInputHeight().takeIf { it > 0 } ?: 256
                    val scaledBitmap = Bitmap.createScaledBitmap(argbBitmap, targetWidth, targetHeight, false)

                    // Run detector
                    detector.detect(scaledBitmap)

                    // Update UI preview
                    runOnUiThread {
                        binding.videoPreview.setImageBitmap(bitmap)
                    }
                }

                // Next frame timestamp
                timeUs += frameIntervalUs
                frameCount++
            }
        } catch (e: Exception) {
            Log.e(TAG, "Video inference error", e)
        } finally {
            retriever.release()
        }
    }


        override fun onDestroy() {
        super.onDestroy()
        detector.clear()
        cameraExecutor.shutdown()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    binding = ActivityMainBinding.inflate(layoutInflater)
    setContentView(binding.root)

    detector = Detector(baseContext, MODEL_PATH, LABELS_PATH, this)
    detector.setup()

    cameraExecutor = Executors.newSingleThreadExecutor()

    // Request permissions first
    if (!allPermissionsGranted()) {
        ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)
    }

    // Start camera only when button clicked

    binding.btnStart.setOnClickListener {
    if (allPermissionsGranted()) {
        detectorRunning = true
        startCamera()
        binding.btnStart.visibility = View.GONE
        binding.btnStop.visibility = View.VISIBLE
    } else {
        ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)
    }
}

    binding.btnSelectVideo.setOnClickListener {
    pickVideoLauncher.launch("video/*")
        detectorRunning = true
    binding.startSelectContainer.visibility = View.GONE
    binding.btnStopVideo.visibility = View.VISIBLE
}

binding.btnStop.setOnClickListener {
    detectorRunning = false
    stopCamera()

    // Clear overlay completely
    binding.overlay.apply {
        clear()
        setResults(emptyList())
        invalidate()
    }

    // Reset buttons
    binding.btnStart.visibility = View.VISIBLE
    binding.btnStop.visibility = View.GONE
}

binding.btnStopVideo.setOnClickListener {
    detectorRunning = false
    stopVideoFlag = true
    videoDecoderExecutor?.shutdownNow()
    videoDecoderExecutor = null

    // Hide video, show camera
    binding.videoPreview.visibility = View.GONE
    binding.viewFinder.visibility = View.VISIBLE

        // Clear last frame and bounding boxes
    binding.videoPreview.setImageBitmap(null)
    binding.overlay.apply {
        clear()           // clear any stored results
        setResults(emptyList())  // ensure no boxes remain
        invalidate()      // redraw
    }
    binding.overlay.clear()
    binding.overlay.setOverlaySize(0, 0)
    // Reset buttons
    binding.btnSelectVideo.visibility = View.VISIBLE
    binding.btnStopVideo.visibility = View.GONE
    binding.startSelectContainer.visibility = View.VISIBLE
}


}

    companion object {
        private const val TAG = "Camera"
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = mutableListOf (
            Manifest.permission.CAMERA
        ).toTypedArray()
    }

    override fun onEmptyDetect() {
        binding.overlay.invalidate()
    }

    override fun onDetect(boundingBoxes: List<BoundingBox>, inferenceTime: Long) {
        if (!detectorRunning) return

        runOnUiThread {
            binding.inferenceTime.text = "${inferenceTime}ms"
            binding.overlay.apply {
                setResults(boundingBoxes)
                invalidate()
            }
        }
    }






}
