package com.makers.yolov8tflite

import android.Manifest
import android.content.ContentValues
import android.content.Context
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas as ACanvas
import android.graphics.Matrix
import android.graphics.Paint as APaint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import android.hardware.camera2.CameraCharacteristics
import android.media.Image as MImage
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import androidx.compose.ui.draw.alpha
import android.view.TextureView
import android.view.Surface as VSurface
import android.media.MediaPlayer
import android.graphics.SurfaceTexture
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AddPhotoAlternate
import androidx.compose.material.icons.rounded.Cameraswitch
import androidx.compose.material.icons.rounded.DeleteSweep
import androidx.compose.material.icons.rounded.Image as ImageIcon
import androidx.compose.material.icons.rounded.Movie
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PhotoCamera
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Save
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material.icons.rounded.VideoLibrary
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min

// ═══════════════════════════════════════════════════════════════════════════
//  📟 Makers - YOLO Detection TFLite
//  Single-file app: model engine + controller logic + Jetpack Compose UI
// ═══════════════════════════════════════════════════════════════════════════

private const val TAG = "MakersYOLO"
private const val MODEL_PATH = "model.tflite"
private const val LABELS_PATH = "labels.txt"
private const val DROP_LATE_MS = 60L          // frame later than this behind the video clock → skipped
private const val VIDEO_MAX_DIM = 720         // decoded frames are subsampled to this (model input is smaller anyway)
private const val APP_TITLE = "📟 Makers - YOLO Detection TFLite"

// ───────────────────────────── Data types ──────────────────────────────────

/** Detection in normalized (0..1) image coordinates. */
data class Det(
    val x1: Float, val y1: Float, val x2: Float, val y2: Float,
    val conf: Float, val cls: Int, val label: String
)

class DetResult(val dets: List<Det>, val ms: Long)
class LoadResult(val ok: Boolean, val backend: String, val note: String)
data class CamInfo(val id: String, val name: String, val front: Boolean)
enum class Kind { OK, BUSY, WARN, ERROR }

/** Distinct, stable color per class. */
private fun classColor(i: Int): Int =
    android.graphics.Color.HSVToColor(floatArrayOf((i * 137.508f) % 360f, 0.78f, 0.82f))

// ───────────────────────────── TFLite engine ───────────────────────────────

/**
 * All interpreter work happens on ONE dedicated thread (required by GPU delegate),
 * callers just block on the result.
 */
class Engine(private val ctx: Context) {
    private val exec = Executors.newSingleThreadExecutor()
    private var interp: Interpreter? = null
    private var gpu: GpuDelegate? = null
    private var nnapi: NnApiDelegate? = null
    private var inBuf: ByteBuffer? = null
    private var outBuf: ByteBuffer? = null
    private var outArr = FloatArray(0)
    private var pix = IntArray(0)
    private var scratch: Bitmap? = null
    private var scratchCanvas: ACanvas? = null
    private val scalePaint = APaint(APaint.FILTER_BITMAP_FLAG)
    private val dstRect = RectF()
    private var inArr = FloatArray(0)
    private var nc = 0
    private var n = 0
    private var transposed = false

    @Volatile var inW = 0
    @Volatile var inH = 0
    @Volatile var labels: List<String> = emptyList()

    fun load(requested: String): LoadResult =
        exec.submit(Callable { loadInternal(requested) }).get()

    fun detect(frame: Bitmap, conf: Float, iouT: Float): DetResult? = try {
        exec.submit(Callable { detectInternal(frame, conf, iouT) }).get()
    } catch (t: Throwable) {
        Log.e(TAG, "detect failed", t); null
    }

    fun close() {
        try { exec.submit { closeInternal() }.get() } catch (_: Throwable) {}
        exec.shutdown()
    }

    private fun mapModel(): ByteBuffer = try {
        ctx.assets.openFd(MODEL_PATH).use { fd ->
            FileInputStream(fd.fileDescriptor).channel.use { ch ->
                ch.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        }
    } catch (e: IOException) {
        val bytes = ctx.assets.open(MODEL_PATH).use { it.readBytes() }
        ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes)
            .also { it.rewind() }
    }

    private fun closeInternal() {
        try { interp?.close() } catch (_: Throwable) {}
        try { gpu?.close() } catch (_: Throwable) {}
        try { nnapi?.close() } catch (_: Throwable) {}
        interp = null; gpu = null; nnapi = null
    }

    private fun loadInternal(requested: String): LoadResult {
        closeInternal()
        val model = try { mapModel() } catch (t: Throwable) {
            return LoadResult(false, "—", "Model '$MODEL_PATH' not found in assets")
        }
        var used = "CPU"
        var note = ""
        var ip: Interpreter? = null

        if (requested != "CPU") {
            try {
                val opts = Interpreter.Options()
                if (requested == "GPU") {
                    val d = GpuDelegate(); gpu = d; opts.addDelegate(d)
                } else {
                    val d = NnApiDelegate(); nnapi = d; opts.addDelegate(d)
                }
                ip = Interpreter(model, opts)
                used = requested
            } catch (t: Throwable) {
                Log.w(TAG, "$requested failed, falling back to CPU", t)
                try { ip?.close() } catch (_: Throwable) {}
                try { gpu?.close() } catch (_: Throwable) {}
                try { nnapi?.close() } catch (_: Throwable) {}
                gpu = null; nnapi = null; ip = null
                note = "$requested unavailable → using CPU"
            }
        }
        if (ip == null) {
            try {
                ip = Interpreter(model, Interpreter.Options().setNumThreads(4))
            } catch (t: Throwable) {
                return LoadResult(false, "—", "Interpreter error: ${t.message}")
            }
        }
        interp = ip

        val ish = ip.getInputTensor(0).shape()          // [1, H, W, 3]
        inH = ish[1]; inW = ish[2]
        val osh = ip.getOutputTensor(0).shape()         // [1, 4+nc, N]  or  [1, N, 4+nc]
        transposed = osh[1] > osh[2]
        nc = if (transposed) osh[2] else osh[1]
        n = if (transposed) osh[1] else osh[2]
        inBuf = ByteBuffer.allocateDirect(4 * inW * inH * 3).order(ByteOrder.nativeOrder())
        outBuf = ByteBuffer.allocateDirect(4 * nc * n).order(ByteOrder.nativeOrder())
        outArr = FloatArray(nc * n)
        pix = IntArray(inW * inH)
        inArr = FloatArray(3 * inW * inH)
        scratch = Bitmap.createBitmap(inW, inH, Bitmap.Config.ARGB_8888).also { scratchCanvas = ACanvas(it) }
        dstRect.set(0f, 0f, inW.toFloat(), inH.toFloat())

        labels = try {
            ctx.assets.open(LABELS_PATH).bufferedReader().readLines()
                .map { it.trim() }.filter { it.isNotEmpty() }
        } catch (e: IOException) { emptyList() }

        return LoadResult(true, used, note)
    }

    private fun at(ch: Int, i: Int) = if (transposed) outArr[i * nc + ch] else outArr[ch * n + i]

    private fun detectInternal(frame: Bitmap, conf: Float, iouT: Float): DetResult? {
        val ip = interp ?: return null
        val ib = inBuf ?: return null
        val ob = outBuf ?: return null
        val t0 = SystemClock.elapsedRealtime()

        // Preprocess: resize + RGB/255 into float buffer
        if (frame.width == inW && frame.height == inH) frame.getPixels(pix, 0, inW, 0, 0, inW, inH)
        else {
            val sc = scratchCanvas ?: return null
            sc.drawBitmap(frame, null, dstRect, scalePaint)          // reusable buffer: no per-frame allocation
            scratch?.getPixels(pix, 0, inW, 0, 0, inW, inH)
        }
        var q = 0
        for (p in pix) {
            inArr[q++] = ((p shr 16) and 0xFF) / 255f
            inArr[q++] = ((p shr 8) and 0xFF) / 255f
            inArr[q++] = (p and 0xFF) / 255f
        }
        ib.rewind()
        ib.asFloatBuffer().put(inArr)
        ib.rewind(); ob.rewind()
        ip.run(ib, ob)
        ob.rewind(); ob.asFloatBuffer().get(outArr)

        // Decode candidates
        val numCls = nc - 4
        val cand = ArrayList<FloatArray>()
        for (i in 0 until n) {
            var best = -1f; var bi = -1
            for (c in 0 until numCls) {
                val s = at(4 + c, i)
                if (s > best) { best = s; bi = c }
            }
            if (best >= conf) cand.add(floatArrayOf(at(0, i), at(1, i), at(2, i), at(3, i), best, bi.toFloat()))
        }
        val top = if (cand.size > 300) cand.sortedByDescending { it[4] }.take(300) else cand
        // Some exports give pixel coordinates instead of 0..1
        val pixelCoords = top.any { it[0] > 2f || it[1] > 2f || it[2] > 2f || it[3] > 2f }
        val sx = if (pixelCoords) 1f / inW else 1f
        val sy = if (pixelCoords) 1f / inH else 1f

        val dets = ArrayList<Det>()
        for (c in top) {
            val cx = c[0] * sx; val cy = c[1] * sy; val w = c[2] * sx; val h = c[3] * sy
            val x1 = (cx - w / 2).coerceIn(0f, 1f); val y1 = (cy - h / 2).coerceIn(0f, 1f)
            val x2 = (cx + w / 2).coerceIn(0f, 1f); val y2 = (cy + h / 2).coerceIn(0f, 1f)
            if (x2 - x1 <= 0.002f || y2 - y1 <= 0.002f) continue
            val cls = c[5].toInt()
            dets.add(Det(x1, y1, x2, y2, c[4], cls, labels.getOrNull(cls) ?: "cls$cls"))
        }

        // Class-aware NMS
        val keep = ArrayList<Det>()
        for (d in dets.sortedByDescending { it.conf }) {
            var ok = true
            for (k in keep) if (k.cls == d.cls && iou(k, d) > iouT) { ok = false; break }
            if (ok) keep.add(d)
        }
        return DetResult(keep, SystemClock.elapsedRealtime() - t0)
    }

    private fun iou(a: Det, b: Det): Float {
        val w = max(0f, min(a.x2, b.x2) - max(a.x1, b.x1))
        val h = max(0f, min(a.y2, b.y2) - max(a.y1, b.y1))
        val inter = w * h
        val u = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
        return if (u <= 0f) 0f else inter / u
    }
}

// ───────────────────────── Box painter (UI + saved images) ─────────────────

class DetPainter {
    private val box = APaint(APaint.ANTI_ALIAS_FLAG).apply { style = APaint.Style.STROKE }
    private val fill = APaint(APaint.ANTI_ALIAS_FLAG).apply { style = APaint.Style.FILL }
    private val text = APaint(APaint.ANTI_ALIAS_FLAG).apply {
        color = android.graphics.Color.WHITE; typeface = Typeface.DEFAULT_BOLD
    }

    /** Draws detections into [r] (the exact rectangle the image occupies on the canvas). */
    fun draw(c: ACanvas, dets: List<Det>, r: RectF) {
        val short = min(r.width(), r.height())
        val stroke = max(2f, short / 200f)
        val ts = max(14f, short / 32f)
        val pad = ts * 0.3f
        box.strokeWidth = stroke; text.textSize = ts
        val lh = pad * 2 + (text.descent() - text.ascent())
        for (d in dets) {
            val col = classColor(d.cls)
            box.color = col; fill.color = col
            val l = r.left + d.x1 * r.width(); val t = r.top + d.y1 * r.height()
            val rr = r.left + d.x2 * r.width(); val b = r.top + d.y2 * r.height()
            c.drawRect(l, t, rr, b, box)
            val label = "${d.label} ${(d.conf * 100).toInt()}%"
            val lw = text.measureText(label) + pad * 2
            val lx = min(l, r.right - lw).coerceAtLeast(r.left)
            var ly = t - lh
            if (ly < r.top) ly = t
            c.drawRect(lx, ly, lx + lw, ly + lh, fill)
            c.drawText(label, lx + pad, ly + pad - text.ascent(), text)
        }
    }
}

// ───────────────────────────── Controller ──────────────────────────────────

class Controller(private val act: ComponentActivity) {
    private val ctx: Context = act.applicationContext
    private val main = Handler(Looper.getMainLooper())
    private val camExec = Executors.newSingleThreadExecutor()
    private val ioExec = Executors.newSingleThreadExecutor()
    val engine = Engine(ctx)

    // Hooks set by the Activity (launchers)
    var pickImage: () -> Unit = {}
    var pickVideo: () -> Unit = {}
    var requestCamera: () -> Unit = {}

    // ── General UI state
    var mode by mutableIntStateOf(0)                 // 0 image, 1 video, 2 live
    var conf by mutableFloatStateOf(0.35f)
    var iou by mutableFloatStateOf(0.5f)
    var backend by mutableStateOf("GPU")
    var backendUsed by mutableStateOf("—")
    var inputSize by mutableStateOf("—")
    var classCount by mutableIntStateOf(0)
    var status by mutableStateOf("Starting…")
    var statusKind by mutableStateOf(Kind.BUSY)
    var inferMs by mutableLongStateOf(0L)
    var fps by mutableFloatStateOf(0f)

    // ── Image state
    var imgBmp by mutableStateOf<Bitmap?>(null)
    var imgDets by mutableStateOf<List<Det>>(emptyList())
    var imgName by mutableStateOf("")

    // ── Video state
    var vidBmp by mutableStateOf<Bitmap?>(null)
    var vidDets by mutableStateOf<List<Det>>(emptyList())
    var vidName by mutableStateOf("")
    var vidLoaded by mutableStateOf(false)
    var vidPlaying by mutableStateOf(false)
    var vidAlive by mutableStateOf(false)
    var vidProgress by mutableFloatStateOf(0f)
    var vidTime by mutableStateOf("0:00 / 0:00")
    private var vidUri: Uri? = null
    @Volatile private var vidGen = 0
    @Volatile private var vidPaused = false

    // ── Live state
    var camInfos by mutableStateOf<List<CamInfo>>(emptyList())
    var camIndex by mutableIntStateOf(0)
    var liveRunning by mutableStateOf(false)
    var liveDets by mutableStateOf<List<Det>>(emptyList())
    var liveW by mutableIntStateOf(0)
    var liveH by mutableIntStateOf(0)
    var frozenBmp by mutableStateOf<Bitmap?>(null)
    var frozenDets by mutableStateOf<List<Det>>(emptyList())
    @Volatile private var lastFrame: Bitmap? = null
    @Volatile private var liveRaw: List<Det> = emptyList()
    private var provider: ProcessCameraProvider? = null
    private var preview: Preview? = null
    private var analysis: ImageAnalysis? = null
    private var previewView: PreviewView? = null
    private var liveLast = 0L
    private var liveFps = 0f

    fun setStatus(msg: String, kind: Kind = Kind.OK) { status = msg; statusKind = kind }

    fun currentDets(): List<Det> = when (mode) {
        0 -> imgDets
        1 -> vidDets
        else -> if (liveRunning) liveDets else frozenDets
    }

    // ───────── lifecycle
    fun start() {
        setStatus("Loading model…", Kind.BUSY)
        ioExec.execute { loadModel() }
        main.post { rescanCameras(silent = true) }
    }

    private fun loadModel() {
        val r = engine.load(backend)
        backendUsed = r.backend
        if (!r.ok) { setStatus(r.note, Kind.ERROR); return }
        inputSize = "${engine.inW}×${engine.inH}"
        classCount = engine.labels.size
        if (r.note.isNotEmpty()) setStatus(r.note, Kind.WARN)
        else setStatus("Model ready • ${r.backend} • $inputSize • $classCount classes", Kind.OK)
    }

    fun selectBackend(b: String) {
        if (b == backend) return
        backend = b
        setStatus("Switching to $b…", Kind.BUSY)
        ioExec.execute { loadModel(); if (imgBmp != null && mode == 0) runImage() }
    }

    fun onBackground() { if (mode == 1) suspendVideo() }
    fun onConfigChanged() {
        val r = rotation()
        preview?.targetRotation = r
        analysis?.targetRotation = r
    }

    fun release() {
        vidGen++
        stopLive()
        camExec.shutdown()
        ioExec.execute { engine.close() }
        ioExec.shutdown()
    }

    fun switchMode(m: Int) {
        if (m == mode) return
        if (mode == 2) stopLive()
        if (mode == 1) suspendVideo()
        mode = m; fps = 0f; inferMs = 0L
        setStatus(
            when (m) {
                0 -> "Image mode • select an image to detect"
                1 -> "Video mode • select a video to analyze"
                else -> "Live mode • start a camera"
            }
        )
    }

    /** Called when a slider is released. */
    fun onThresholdChanged() {
        when {
            mode == 0 && imgBmp != null -> ioExec.execute { runImage() }
            mode == 1 && vidBmp != null && (!vidPlaying) -> {
                val b = vidBmp ?: return
                ioExec.execute {
                    engine.detect(b, conf, iou)?.let { vidDets = it.dets; inferMs = it.ms }
                }
            }
        }
    }

    // ───────── IMAGE
    fun onImagePicked(uri: Uri?) {
        uri ?: return
        setStatus("Loading image…", Kind.BUSY)
        ioExec.execute {
            val bmp = decodeImage(uri)
            if (bmp == null) { setStatus("Could not open image", Kind.ERROR); return@execute }
            imgBmp = bmp; imgDets = emptyList()
            imgName = "${uri.lastPathSegment ?: "image"}  •  ${bmp.width}×${bmp.height}"
            runImage()
        }
    }

    private fun runImage() {
        val b = imgBmp ?: return
        val r = engine.detect(b, conf, iou)
        if (r == null) { setStatus("Model not ready", Kind.WARN); return }
        imgDets = r.dets; inferMs = r.ms
        setStatus("Image • ${r.dets.size} object(s) • ${r.ms} ms", Kind.OK)
    }

    fun clearImage() {
        imgBmp = null; imgDets = emptyList(); imgName = ""; inferMs = 0L
        setStatus("Image cleared")
    }

    fun saveImage() {
        val b = imgBmp ?: return
        saveWithBoxes(b, imgDets, "image")
    }

    private fun decodeImage(uri: Uri): Bitmap? {
        return try {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            ctx.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
            var s = 1
            while (max(bounds.outWidth, bounds.outHeight) / s > 2048) s *= 2
            val bmp = ctx.contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = s })
            }
            val orient = ctx.contentResolver.openInputStream(uri)?.use {
                ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
            } ?: ExifInterface.ORIENTATION_NORMAL
            val m = Matrix()
            when (orient) {
                ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
                ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
                ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
                ExifInterface.ORIENTATION_TRANSPOSE -> { m.postRotate(90f); m.postScale(-1f, 1f) }
                ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
                ExifInterface.ORIENTATION_TRANSVERSE -> { m.postRotate(-90f); m.postScale(-1f, 1f) }
                ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(-90f)
                else -> return bmp
            }
            if (bmp == null) null else Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
        } catch (e: Exception) { Log.e(TAG, "decodeImage", e); null }
    }

    // ───────── SAVE (image result / live capture)
    private fun saveWithBoxes(src: Bitmap, dets: List<Det>, prefix: String) {
        setStatus("Saving…", Kind.BUSY)
        ioExec.execute {
            try {
                val out = src.copy(Bitmap.Config.ARGB_8888, true)
                DetPainter().draw(ACanvas(out), dets, RectF(0f, 0f, out.width.toFloat(), out.height.toFloat()))
                val name = "${prefix}_${SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())}.jpg"
                val where = saveToGallery(out, name)
                setStatus("Saved → $where", Kind.OK)
            } catch (e: Exception) {
                Log.e(TAG, "save", e); setStatus("Save failed: ${e.message}", Kind.ERROR)
            }
        }
    }

    private fun saveToGallery(bmp: Bitmap, name: String): String {
        if (Build.VERSION.SDK_INT >= 29) {
            val cv = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, name)
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/MakersYOLO")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = ctx.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv)
                ?: throw IOException("MediaStore insert failed")
            ctx.contentResolver.openOutputStream(uri)?.use { bmp.compress(Bitmap.CompressFormat.JPEG, 95, it) }
            cv.clear(); cv.put(MediaStore.Images.Media.IS_PENDING, 0)
            ctx.contentResolver.update(uri, cv, null, null)
            return "Pictures/MakersYOLO/$name"
        }
        val dir = ctx.getExternalFilesDir(Environment.DIRECTORY_PICTURES) ?: ctx.filesDir
        val f = File(dir, name)
        f.outputStream().use { bmp.compress(Bitmap.CompressFormat.JPEG, 95, it) }
        return f.absolutePath
    }

    // ───────── VIDEO  (sequential MediaCodec decode · real-time clock · late frames dropped early)
    // The video clock runs by itself. If inference is slower than the video, frames that are already
    // late are skipped BEFORE the expensive steps (YUV→RGB, resize, model), so playback keeps its
    // real speed and always shows the freshest frame the device can handle.
    @Volatile private var vidPosMs = 0L
    private var vidDurMs = 0L
    var vidSkipped by mutableIntStateOf(0)
    var vidFrameSkip by mutableStateOf(false)        // false = "Original Speed", true = "Frame skip"
    var vidSkipN by mutableIntStateOf(2)             // analyse every N-th frame when frame skip is on

    fun setVideoFrameSkip(on: Boolean) {
        vidFrameSkip = on
        setStatus(if (on) "Frame skip ${vidSkipN}x • every ${vidSkipN}th frame is analysed (slower than real time)"
        else "Original Speed • real-time playback, late frames dropped")
    }

    fun setVideoSkipN(n: Int) {
        vidSkipN = n
        if (vidFrameSkip) setStatus("Frame skip ${n}x • every ${n}th frame is analysed (slower than real time)")
    }

    fun onVideoPicked(uri: Uri?) {
        uri ?: return
        stopVideo(silent = true)
        vidUri = uri; vidLoaded = true
        vidName = uri.lastPathSegment ?: "video"
        vidBmp = null; vidDets = emptyList(); vidDurMs = 0L; vidTime = "0:00 / --:--"
        startVideo(0L)
    }

    fun toggleVideo() {
        if (!vidLoaded) return
        if (vidAlive) {
            vidPaused = !vidPaused
            vidPlaying = !vidPaused
            if (vidPaused) { fps = 0f; setStatus("Video paused at ${fmt(vidPosMs)}") }
            else setStatus("Video playing", Kind.OK)
        } else startVideo(0L)                       // stopped / ended / failed → from the start
    }

    /** Leaving the Video tab or the app: just pause (no surface is needed anymore). */
    fun suspendVideo() {
        if (vidAlive && !vidPaused) {
            vidPaused = true; vidPlaying = false; fps = 0f
            setStatus("Video paused at ${fmt(vidPosMs)}")
        }
    }

    private fun startVideo(startMs: Long) {
        val uri = vidUri ?: return
        val gen = vidGen + 1
        vidGen = gen
        vidPaused = false; vidPlaying = true; vidAlive = true
        vidSkipped = 0; fps = 0f
        setStatus("Video playing", Kind.OK)
        Thread({ videoLoop(uri, gen, startMs) }, "video-decoder").start()
    }

    fun stopVideo(silent: Boolean = false) {
        vidGen++
        vidPaused = false; vidPlaying = false; vidAlive = false
        vidProgress = 0f; vidDets = emptyList(); fps = 0f; vidPosMs = 0L; vidSkipped = 0
        vidTime = "0:00 / ${if (vidDurMs > 0) fmt(vidDurMs) else "--:--"}"
        if (!silent) setStatus("Video stopped")
    }

    fun clearVideo() {
        stopVideo(silent = true)
        vidUri = null; vidLoaded = false; vidBmp = null; vidName = ""; inferMs = 0L; vidDurMs = 0L
        vidTime = "0:00 / 0:00"
        setStatus("Video cleared")
    }

    private fun fmt(ms: Long): String { val s = (ms / 1000).coerceAtLeast(0); return "%d:%02d".format(s / 60, s % 60) }

    private fun videoLoop(uri: Uri, gen: Int, startMs: Long) {
        val ex = MediaExtractor()
        var codec: MediaCodec? = null
        var ended = false
        try {
            try { ex.setDataSource(ctx, uri, null) } catch (e: Exception) {
                ctx.contentResolver.openFileDescriptor(uri, "r")?.use { ex.setDataSource(it.fileDescriptor) } ?: throw e
            }
            var track = -1
            var found: MediaFormat? = null
            for (i in 0 until ex.trackCount) {
                val tf = ex.getTrackFormat(i)
                if ((tf.getString(MediaFormat.KEY_MIME) ?: "").startsWith("video/")) { track = i; found = tf; break }
            }
            val format = found ?: throw IllegalStateException("no video track found")
            ex.selectTrack(track)
            val mime = format.getString(MediaFormat.KEY_MIME) ?: throw IllegalStateException("bad video format")
            val rotation = if (format.containsKey("rotation-degrees")) format.getInteger("rotation-degrees") else 0
            vidDurMs = if (format.containsKey(MediaFormat.KEY_DURATION)) format.getLong(MediaFormat.KEY_DURATION) / 1000 else 0L
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)

            val dec = MediaCodec.createDecoderByType(mime)
            codec = dec
            dec.configure(format, null, null, 0)
            dec.start()
            if (startMs > 0) ex.seekTo(startMs * 1000, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)

            val info = MediaCodec.BufferInfo()
            var clockStart = 0L            // wall-clock instant at which media time 0 "would have" played
            var clockSet = false
            var pausedAt = 0L
            var lastTick = SystemClock.elapsedRealtime()
            var f = 0f
            var skipped = 0
            var inputDone = false
            var idle = 0
            var decoded = 0L
            var usedSkip = false

            while (gen == vidGen && !ended) {
                if (vidPaused) {
                    if (pausedAt == 0L) pausedAt = SystemClock.elapsedRealtime()
                    Thread.sleep(30); continue
                }
                if (pausedAt != 0L) {
                    val t = SystemClock.elapsedRealtime()
                    clockStart += t - pausedAt; pausedAt = 0L; lastTick = t
                }

                if (!inputDone) {
                    val ii = dec.dequeueInputBuffer(5000)
                    if (ii >= 0) {
                        val buf = dec.getInputBuffer(ii)
                        val n = if (buf != null) ex.readSampleData(buf, 0) else -1
                        if (n < 0) {
                            dec.queueInputBuffer(ii, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            dec.queueInputBuffer(ii, 0, n, ex.sampleTime, 0)
                            ex.advance()
                        }
                    }
                }

                val oi = dec.dequeueOutputBuffer(info, 5000)
                if (oi < 0) { if (inputDone && ++idle > 200) ended = true; continue }
                idle = 0
                val eos = (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                val ptsMs = info.presentationTimeUs / 1000

                var frame: Bitmap? = null
                if (info.size > 0 && ptsMs >= startMs) {
                    decoded++
                    val n = if (vidFrameSkip) vidSkipN else 1
                    if (n > 1) {
                        // FRAME SKIP: no real-time clock. Analyse every n-th decoded frame, as slowly as the
                        // model needs, until the stream ends (needs no duration, only the decoded order).
                        usedSkip = true
                        if ((decoded - 1) % n != 0L) {
                            skipped++                                      // skipped by design (not even converted)
                        } else {
                            val img = dec.getOutputImage(oi)
                            if (img != null) {
                                try { frame = rotateBmp(yuvToBitmap(img, VIDEO_MAX_DIM), rotation) } finally { img.close() }
                            }
                        }
                    } else {
                        // ORIGINAL SPEED: real-time clock, late frames dropped before any heavy work
                        if (usedSkip) { clockSet = false; usedSkip = false }   // re-anchor clock after frame-skip mode
                        val nowMs = SystemClock.elapsedRealtime()
                        if (!clockSet) { clockStart = nowMs - ptsMs; clockSet = true }
                        var wall = nowMs - clockStart
                        if (wall - ptsMs > DROP_LATE_MS) {
                            skipped++                                      // too late → skip (almost free)
                        } else {
                            while (ptsMs > wall && gen == vidGen && !vidPaused) {   // early → wait for its time
                                Thread.sleep(min(ptsMs - wall, 20L))
                                wall = SystemClock.elapsedRealtime() - clockStart
                            }
                            val img = dec.getOutputImage(oi)
                            if (img != null) {
                                try { frame = rotateBmp(yuvToBitmap(img, VIDEO_MAX_DIM), rotation) } finally { img.close() }
                            }
                        }
                    }
                }
                dec.releaseOutputBuffer(oi, false)

                val fr = frame
                if (fr != null && gen == vidGen) {
                    val res = engine.detect(fr, conf, iou)
                    if (gen != vidGen) break
                    val now = SystemClock.elapsedRealtime()
                    val inst = 1000f / (now - lastTick).coerceAtLeast(1)
                    lastTick = now
                    f = if (f == 0f) inst else 0.85f * f + 0.15f * inst
                    vidPosMs = ptsMs
                    vidBmp = fr
                    vidDets = res?.dets ?: emptyList()
                    if (res != null) inferMs = res.ms
                    fps = f
                    vidSkipped = skipped
                    vidProgress = if (vidDurMs > 0) (ptsMs.toFloat() / vidDurMs).coerceIn(0f, 1f) else 0f
                    vidTime = "${fmt(ptsMs)} / ${if (vidDurMs > 0) fmt(vidDurMs) else "--:--"}"
                }
                if (eos) ended = true
            }
            if (ended && gen == vidGen) {
                vidProgress = 1f; vidPosMs = 0L; fps = 0f
                setStatus("Video finished • press Play to replay", Kind.OK)
            }
        } catch (e: InterruptedException) {
        } catch (e: Throwable) {
            Log.e(TAG, "video loop", e)
            if (gen == vidGen) { fps = 0f; setStatus("Video error: ${e.message ?: e.javaClass.simpleName}", Kind.ERROR) }
        } finally {
            try { codec?.stop() } catch (_: Throwable) {}
            try { codec?.release() } catch (_: Throwable) {}
            try { ex.release() } catch (_: Throwable) {}
            if (gen == vidGen) { vidAlive = false; vidPlaying = false; vidPaused = false }
        }
    }

    private fun rotateBmp(src: Bitmap, deg: Int): Bitmap {
        if (deg % 360 == 0) return src
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, Matrix().apply { postRotate(deg.toFloat()) }, true)
    }

    private fun planeBytes(b: ByteBuffer): ByteArray {
        val a = ByteArray(b.remaining()); b.duplicate().get(a); return a
    }

    /** YUV_420_888 → ARGB, subsampled so the longest side is ≤ maxDim (plane data copied once → fast). */
    private fun yuvToBitmap(img: MImage, maxDim: Int): Bitmap {
        val crop = img.cropRect
        val w = crop.width(); val h = crop.height()
        val step = max(1, (max(w, h) + maxDim - 1) / maxDim)
        val ow = w / step; val oh = h / step
        val yP = img.planes[0]; val uP = img.planes[1]; val vP = img.planes[2]
        val yA = planeBytes(yP.buffer); val uA = planeBytes(uP.buffer); val vA = planeBytes(vP.buffer)
        val yRow = yP.rowStride; val yPix = yP.pixelStride
        val uvRow = uP.rowStride; val uvPix = uP.pixelStride
        val out = IntArray(ow * oh)
        var o = 0
        for (j in 0 until oh) {
            val sy = crop.top + j * step
            val yBase = sy * yRow
            val cBase = (sy shr 1) * uvRow
            for (i in 0 until ow) {
                val sx = crop.left + i * step
                val y = (yA[yBase + sx * yPix].toInt() and 0xFF) - 16
                val ci = cBase + (sx shr 1) * uvPix
                val u = (uA[ci].toInt() and 0xFF) - 128
                val v = (vA[ci].toInt() and 0xFF) - 128
                val yy = 298 * (if (y < 0) 0 else y)
                var r = (yy + 409 * v + 128) shr 8
                var g = (yy - 100 * u - 208 * v + 128) shr 8
                var b = (yy + 516 * u + 128) shr 8
                if (r < 0) r = 0 else if (r > 255) r = 255
                if (g < 0) g = 0 else if (g > 255) g = 255
                if (b < 0) b = 0 else if (b > 255) b = 255
                out[o++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        return Bitmap.createBitmap(out, ow, oh, Bitmap.Config.ARGB_8888)
    }

    // ───────── LIVE
    private fun hasCamPerm() =
        ContextCompat.checkSelfPermission(ctx, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    @Suppress("DEPRECATION")
    private fun rotation() = act.windowManager.defaultDisplay.rotation

    private fun withProvider(block: (ProcessCameraProvider) -> Unit) {
        provider?.let { block(it); return }
        val fut = ProcessCameraProvider.getInstance(ctx)
        fut.addListener({
            try { val p = fut.get(); provider = p; block(p) }
            catch (e: Exception) { setStatus("Camera init failed: ${e.message}", Kind.ERROR) }
        }, ContextCompat.getMainExecutor(ctx))
    }

    private fun refreshCams(p: ProcessCameraProvider) {
        val counters = HashMap<String, Int>()
        val list = p.availableCameraInfos.map { ci ->
            val c2 = Camera2CameraInfo.from(ci)
            val facing = c2.getCameraCharacteristic(CameraCharacteristics.LENS_FACING)
            val type = when (facing) {
                CameraCharacteristics.LENS_FACING_BACK -> "Back"
                CameraCharacteristics.LENS_FACING_FRONT -> "Front"
                else -> "USB/Ext"
            }
            val idx = (counters[type] ?: 0) + 1
            counters[type] = idx
            CamInfo(c2.cameraId, "$type $idx", facing == CameraCharacteristics.LENS_FACING_FRONT)
        }
        camInfos = list
        if (camIndex >= list.size) camIndex = 0
    }

    fun rescanCameras(silent: Boolean = false) {
        withProvider { p ->
            refreshCams(p)
            if (!silent) {
                if (camInfos.isEmpty()) setStatus("No cameras found", Kind.WARN)
                else setStatus("Found ${camInfos.size} camera(s): ${camInfos.joinToString { it.name }}", Kind.OK)
            }
            if (liveRunning) bind()
        }
    }

    fun startLive() {
        if (!hasCamPerm()) { requestCamera(); return }
        withProvider { p ->
            if (camInfos.isEmpty()) refreshCams(p)
            if (camInfos.isEmpty()) { setStatus("No camera available", Kind.WARN); return@withProvider }
            frozenBmp = null; frozenDets = emptyList()
            bind()
        }
    }

    fun selectCamera(i: Int) {
        if (i !in camInfos.indices) return
        camIndex = i
        if (liveRunning) bind() else setStatus("Camera selected: ${camInfos[i].name}")
    }

    fun swapCamera() {
        if (camInfos.size < 2) { setStatus("Only one camera detected • try Rescan", Kind.WARN); return }
        selectCamera((camIndex + 1) % camInfos.size)
    }

    private fun bind() {
        val p = provider ?: return
        val cam = camInfos.getOrNull(camIndex) ?: return
        val selector = CameraSelector.Builder()
            .addCameraFilter { list -> list.filter { Camera2CameraInfo.from(it).cameraId == cam.id } }
            .build()
        val rot = rotation()
        val pv = Preview.Builder().setTargetAspectRatio(AspectRatio.RATIO_4_3).setTargetRotation(rot).build()
        val an = ImageAnalysis.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setTargetRotation(rot)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()
        liveLast = 0L; liveFps = 0f
        an.setAnalyzer(camExec) { analyze(it, cam.front) }
        try {
            p.unbindAll()
            p.bindToLifecycle(act, selector, pv, an)
            previewView?.let { pv.setSurfaceProvider(it.surfaceProvider) }
            preview = pv; analysis = an
            liveRunning = true
            setStatus("Live • ${cam.name}", Kind.OK)
        } catch (e: Exception) {
            Log.e(TAG, "bind", e)
            liveRunning = false
            setStatus("Camera failed: ${e.message}", Kind.ERROR)
        }
    }

    fun attachPreview(pv: PreviewView) {
        if (previewView === pv) return
        previewView = pv
        preview?.setSurfaceProvider(pv.surfaceProvider)
    }
    fun detachPreview(pv: PreviewView) { if (previewView === pv) previewView = null }

    private fun analyze(px: ImageProxy, front: Boolean) {
        try {
            if (!liveRunning) return
            val w = px.width; val h = px.height
            val plane = px.planes[0]
            val buf = plane.buffer
            val raw = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            if (plane.rowStride == w * 4) {
                buf.rewind(); raw.copyPixelsFromBuffer(buf)
            } else { // strip row padding
                val packed = ByteBuffer.allocateDirect(w * 4 * h)
                val src = buf.duplicate()
                for (row in 0 until h) {
                    src.limit(row * plane.rowStride + w * 4)
                    src.position(row * plane.rowStride)
                    packed.put(src)
                }
                packed.rewind(); raw.copyPixelsFromBuffer(packed)
            }
            val m = Matrix().apply { postRotate(px.imageInfo.rotationDegrees.toFloat()) }
            val frame = Bitmap.createBitmap(raw, 0, 0, w, h, m, true)
            val res = engine.detect(frame, conf, iou) ?: return
            if (!liveRunning) return

            val now = SystemClock.elapsedRealtime()
            if (liveLast != 0L && now > liveLast) {
                val inst = 1000f / (now - liveLast)
                liveFps = if (liveFps == 0f) inst else liveFps * 0.8f + inst * 0.2f
                fps = liveFps
            }
            liveLast = now
            lastFrame = frame; liveRaw = res.dets
            liveW = frame.width; liveH = frame.height
            // Front preview is mirrored → mirror boxes for display only
            liveDets = if (front) res.dets.map { it.copy(x1 = 1f - it.x2, x2 = 1f - it.x1) } else res.dets
            inferMs = res.ms
        } catch (e: Exception) {
            Log.e(TAG, "analyze", e)
        } finally {
            px.close()
        }
    }

    fun stopLive() {
        if (liveRunning) {
            frozenBmp = lastFrame; frozenDets = liveRaw
        }
        liveRunning = false
        try { analysis?.clearAnalyzer() } catch (_: Exception) {}
        try { provider?.unbindAll() } catch (_: Exception) {}
        preview = null; analysis = null
        liveDets = emptyList(); fps = 0f
        if (mode == 2) setStatus("Camera stopped")
    }

    fun clearLive() {
        liveDets = emptyList(); liveRaw = emptyList(); lastFrame = null
        frozenBmp = null; frozenDets = emptyList(); fps = 0f; inferMs = 0L
        setStatus("Live results cleared")
    }

    fun capture() {
        val f = if (liveRunning) lastFrame else frozenBmp
        val d = if (liveRunning) liveRaw else frozenDets
        if (f == null) { setStatus("No frame to capture yet", Kind.WARN); return }
        saveWithBoxes(f, d, "capture")
    }
}

// ───────────────────────────── Activity ────────────────────────────────────

class MainActivity : ComponentActivity() {
    private lateinit var vm: Controller

    private val pickImage = registerForActivityResult(ActivityResultContracts.GetContent()) { vm.onImagePicked(it) }
    private val pickVideo = registerForActivityResult(ActivityResultContracts.GetContent()) { vm.onVideoPicked(it) }
    private val camPerm = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) vm.startLive() else vm.setStatus("Camera permission denied", Kind.ERROR)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val clear = android.graphics.Color.TRANSPARENT
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.light(clear, clear),
            navigationBarStyle = SystemBarStyle.light(clear, clear)
        )
        vm = Controller(this)
        vm.pickImage = { pickImage.launch("image/*") }
        vm.pickVideo = { pickVideo.launch("video/*") }
        vm.requestCamera = { camPerm.launch(Manifest.permission.CAMERA) }
        setContent { MakersTheme { App(vm) } }
        vm.start()
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        vm.onConfigChanged()
    }

    override fun onStop() { super.onStop(); vm.onBackground() }
    override fun onDestroy() { super.onDestroy(); vm.release() }
}

// ───────────────────────────── Design system ───────────────────────────────

private val Ink = Color(0xFF0F172A)
private val Muted = Color(0xFF64748B)
private val Violet = Color(0xFF7C3AED)
private val Orange = Color(0xFFF97316)
private val Emerald = Color(0xFF10B981)
private val Blue = Color(0xFF2563EB)
private val Red = Color(0xFFEF4444)
private val Slate = Color(0xFF64748B)
private val Pink = Color(0xFFDB2777)
private val Teal = Color(0xFF0D9488)
private val StageBg = Color(0xFF0B1020)
private val ModeAccent = listOf(Violet, Orange, Emerald)

@Composable
fun MakersTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = lightColorScheme(
            primary = Color(0xFF4F46E5), secondary = Teal,
            background = Color(0xFFF4F6FB), surface = Color.White, onSurface = Ink
        ),
        content = content
    )
}

// ───────────────────────────── Screens ─────────────────────────────────────

@Composable
fun App(vm: Controller) {
    val landscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE
    Box(
        Modifier.fillMaxSize()
            .background(Brush.verticalGradient(listOf(Color(0xFFEEF2FF), Color(0xFFF8FAFC), Color(0xFFFDF2F8))))
            .systemBarsPadding()
    ) {
        if (landscape) LandscapeLayout(vm) else PortraitLayout(vm)
    }
}

@Composable
fun PortraitLayout(vm: Controller) {
    Column(Modifier.fillMaxSize().padding(horizontal = 12.dp, vertical = 6.dp)) {
        Header(Modifier.fillMaxWidth())
        Spacer(Modifier.height(8.dp))
        ModeTabs(vm, Modifier.fillMaxWidth())
        Spacer(Modifier.height(8.dp))
        Column(
            Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Stage(vm, Modifier.fillMaxWidth().aspectRatio(4f / 3f))
            InfoPanel(vm)
            DetectionsPanel(vm)
            SettingsPanel(vm)
        }
        Spacer(Modifier.height(8.dp))
        ActionDock(vm)
        Spacer(Modifier.height(6.dp))
        StatusBar(vm)
    }
}

@Composable
fun LandscapeLayout(vm: Controller) {
    Column(Modifier.fillMaxSize().padding(horizontal = 12.dp, vertical = 4.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Header(Modifier.weight(1f))
            ModeTabs(vm, Modifier.weight(1f))
        }
        Row(
            Modifier.weight(1f).fillMaxWidth().padding(vertical = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Stage(vm, Modifier.weight(1.15f).fillMaxHeight())
            Column(Modifier.weight(1f).fillMaxHeight()) {
                Column(
                    Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    InfoPanel(vm); DetectionsPanel(vm); SettingsPanel(vm)
                }
                Spacer(Modifier.height(8.dp))
                ActionDock(vm)
            }
        }
        StatusBar(vm)
    }
}

@Composable
fun Header(modifier: Modifier) {
    Box(
        modifier.shadow(4.dp, RoundedCornerShape(18.dp)).clip(RoundedCornerShape(18.dp))
            .background(Brush.horizontalGradient(listOf(Color(0xFF4F46E5), Color(0xFF7C3AED), Color(0xFFDB2777))))
            .padding(horizontal = 14.dp, vertical = 10.dp)
    ) {
        Column {
            Text(APP_TITLE, color = Color.White, fontSize = 16.sp, fontWeight = FontWeight.Bold,
                maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text("Image  •  Video  •  Live   |   YOLOv8 / v11", color = Color.White.copy(alpha = 0.85f), fontSize = 11.sp)
        }
    }
}

@Composable
fun ModeTabs(vm: Controller, modifier: Modifier) {
    val items = listOf("Image" to Icons.Rounded.ImageIcon, "Video" to Icons.Rounded.Movie, "Live" to Icons.Rounded.Videocam)
    Row(
        modifier.shadow(2.dp, RoundedCornerShape(50)).clip(RoundedCornerShape(50)).background(Color.White).padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        items.forEachIndexed { i, (label, icon) ->
            val sel = vm.mode == i
            Row(
                Modifier.weight(1f).clip(RoundedCornerShape(50))
                    .background(if (sel) ModeAccent[i] else Color.Transparent)
                    .clickable { vm.switchMode(i) }
                    .padding(vertical = 9.dp),
                horizontalArrangement = Arrangement.Center, verticalAlignment = Alignment.CenterVertically
            ) {
                Icon(icon, null, tint = if (sel) Color.White else Muted, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text(label, color = if (sel) Color.White else Muted, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
            }
        }
    }
}

// ───────────────────────────── Stage (preview) ─────────────────────────────

@Composable
fun Stage(vm: Controller, modifier: Modifier) {
    val accent = ModeAccent[vm.mode]
    val shape = RoundedCornerShape(20.dp)
    Box(modifier.shadow(4.dp, shape).clip(shape).background(StageBg).border(2.dp, accent.copy(alpha = 0.45f), shape)) {
        when (vm.mode) {
            0 -> MediaWithBoxes(vm.imgBmp, vm.imgDets, Icons.Rounded.ImageIcon, "Select an image to detect objects", accent)
            1 -> MediaWithBoxes(vm.vidBmp, vm.vidDets, Icons.Rounded.VideoLibrary,
                if (vm.vidLoaded) "Decoding first frame…" else "Select a video to analyze", accent)
            else -> LiveStage(vm, accent)
        }
        // Badges: FPS (video/live) + inference time
        val showStats = when (vm.mode) { 0 -> vm.imgBmp != null; 1 -> vm.vidBmp != null; else -> vm.liveRunning }
        if (showStats) {
            Row(Modifier.align(Alignment.TopStart).padding(10.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                if (vm.mode != 0) Badge("⚡ ${"%.1f".format(Locale.US, vm.fps)} FPS", Color(0xFF16A34A))
                Badge("⏱ ${vm.inferMs} ms", Color(0xFF2563EB))
                if (vm.mode == 1 && vm.vidSkipped > 0) Badge("⏭ ${vm.vidSkipped}", Color(0xFF7C3AED))
            }
        }
        if (vm.mode == 2 && vm.liveRunning) {
            Box(Modifier.align(Alignment.TopEnd).padding(10.dp)) { Badge("● LIVE", Red) }
        }
    }
}

@Composable
fun Badge(text: String, color: Color) {
    Text(
        text, color = Color.White, fontSize = 12.sp, fontWeight = FontWeight.Bold,
        modifier = Modifier.clip(RoundedCornerShape(50)).background(color.copy(alpha = 0.88f))
            .padding(horizontal = 10.dp, vertical = 4.dp)
    )
}

@Composable
fun Placeholder(icon: ImageVector, text: String, accent: Color) {
    Column(
        Modifier.fillMaxSize().background(StageBg).padding(16.dp),
        verticalArrangement = Arrangement.Center, horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Box(Modifier.size(64.dp).clip(CircleShape).background(accent.copy(alpha = 0.18f)), contentAlignment = Alignment.Center) {
            Icon(icon, null, tint = accent, modifier = Modifier.size(34.dp))
        }
        Spacer(Modifier.height(10.dp))
        Text(text, color = Color.White.copy(alpha = 0.8f), fontSize = 13.sp, textAlign = TextAlign.Center)
    }
}

@Composable
fun MediaWithBoxes(bmp: Bitmap?, dets: List<Det>, icon: ImageVector, hint: String, accent: Color) {
    if (bmp == null) { Placeholder(icon, hint, accent); return }
    val img = remember(bmp) { bmp.asImageBitmap() }
    Box(Modifier.fillMaxSize()) {
        // ContentScale.Fit keeps the aspect ratio → no stretching
        Image(img, null, Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
        BoxOverlay(dets, bmp.width, bmp.height)
    }
}

@Composable
fun LiveStage(vm: Controller, accent: Color) {
    Box(Modifier.fillMaxSize()) {
        AndroidView(
            factory = { c ->
                PreviewView(c).apply {
                    scaleType = PreviewView.ScaleType.FIT_CENTER
                    implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                }
            },
            update = { vm.attachPreview(it) },
            onRelease = { vm.detachPreview(it) },
            modifier = Modifier.fillMaxSize()
        )
        if (vm.liveRunning) {
            BoxOverlay(vm.liveDets, vm.liveW, vm.liveH)
        } else {
            val fz = vm.frozenBmp
            Box(Modifier.fillMaxSize().background(StageBg)) {
                if (fz != null) MediaWithBoxes(fz, vm.frozenDets, Icons.Rounded.Videocam, "", accent)
                else Placeholder(Icons.Rounded.Videocam, "Press Start Camera to begin live detection", accent)
            }
        }
    }
}

/** Draws boxes exactly over the letterboxed image rectangle. */
@Composable
fun BoxOverlay(dets: List<Det>, iw: Int, ih: Int) {
    val painter = remember { DetPainter() }
    Canvas(Modifier.fillMaxSize()) {
        if (dets.isEmpty() || iw <= 0 || ih <= 0) return@Canvas
        val s = min(size.width / iw, size.height / ih)
        val w = iw * s; val h = ih * s
        val rect = RectF((size.width - w) / 2, (size.height - h) / 2, (size.width + w) / 2, (size.height + h) / 2)
        drawIntoCanvas { painter.draw(it.nativeCanvas, dets, rect) }
    }
}

// ───────────────────────────── Panels ──────────────────────────────────────

@Composable
fun Panel(title: String, accent: Color, content: @Composable ColumnScope.() -> Unit) {
    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(18.dp), color = Color.White, shadowElevation = 2.dp) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.width(4.dp).height(16.dp).clip(RoundedCornerShape(2.dp)).background(accent))
                Spacer(Modifier.width(8.dp))
                Text(title, fontWeight = FontWeight.Bold, fontSize = 14.sp, color = Ink)
            }
            content()
        }
    }
}

@Composable
fun InfoPanel(vm: Controller) {
    val accent = ModeAccent[vm.mode]
    when (vm.mode) {
        0 -> Panel("Image", accent) {
            Text(if (vm.imgBmp == null) "No image loaded" else vm.imgName, color = Muted, fontSize = 13.sp,
                maxLines = 2, overflow = TextOverflow.Ellipsis)
        }
        1 -> Panel("Video", accent) {
            Text(if (!vm.vidLoaded) "No video loaded" else vm.vidName, color = Muted, fontSize = 13.sp,
                maxLines = 2, overflow = TextOverflow.Ellipsis)
            if (vm.vidLoaded) {
                LinearProgressIndicator(
                    progress = { vm.vidProgress }, modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(3.dp)),
                    color = accent, trackColor = accent.copy(alpha = 0.15f)
                )
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text(vm.vidTime, fontSize = 12.sp, color = Muted)
                    Text(if (vm.vidPlaying) "▶ playing" else if (vm.vidAlive) "⏸ paused" else "■ stopped",
                        fontSize = 12.sp, color = accent, fontWeight = FontWeight.SemiBold)
                }
            }
        }
        else -> Panel("Cameras", accent) {
            if (vm.camInfos.isEmpty()) {
                Text("No cameras detected — press Rescan (USB webcams need Android 14+ / UVC support).",
                    color = Muted, fontSize = 13.sp)
            } else {
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    vm.camInfos.forEachIndexed { i, c ->
                        FilterChip(
                            selected = i == vm.camIndex, onClick = { vm.selectCamera(i) },
                            label = { Text("${c.name}  (id ${c.id})", fontSize = 12.sp) },
                            leadingIcon = { Icon(Icons.Rounded.PhotoCamera, null, Modifier.size(16.dp)) },
                            colors = FilterChipDefaults.filterChipColors(
                                selectedContainerColor = accent.copy(alpha = 0.16f), selectedLabelColor = accent,
                                selectedLeadingIconColor = accent
                            )
                        )
                    }
                }
            }
        }
    }
}

@Composable
fun DetectionsPanel(vm: Controller) {
    val dets = vm.currentDets()
    Panel("Detections  (${dets.size})", ModeAccent[vm.mode]) {
        if (dets.isEmpty()) {
            Text("Nothing detected yet", color = Muted, fontSize = 13.sp)
        } else {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                dets.groupBy { it.cls }.entries.sortedBy { it.key }.forEach { (cls, list) ->
                    val c = Color(classColor(cls))
                    Row(
                        Modifier.clip(RoundedCornerShape(50)).background(c.copy(alpha = 0.14f))
                            .border(1.dp, c.copy(alpha = 0.5f), RoundedCornerShape(50))
                            .padding(horizontal = 10.dp, vertical = 5.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Box(Modifier.size(10.dp).clip(CircleShape).background(c))
                        Spacer(Modifier.width(6.dp))
                        val top = (list.maxOf { it.conf } * 100).toInt()
                        Text("${list.first().label} ×${list.size} • $top%", fontSize = 12.sp, color = Ink, fontWeight = FontWeight.Medium)
                    }
                }
            }
        }
    }
}

@Composable
fun SettingsPanel(vm: Controller) {
    val accent = ModeAccent[vm.mode]
    val sc = SliderDefaults.colors(thumbColor = accent, activeTrackColor = accent, inactiveTrackColor = accent.copy(alpha = 0.2f))
    Panel("Detection settings", accent) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("Confidence threshold", fontSize = 13.sp, color = Ink)
            Text("${(vm.conf * 100).toInt()}%", fontSize = 13.sp, fontWeight = FontWeight.Bold, color = accent)
        }
        Slider(vm.conf, { vm.conf = it }, valueRange = 0.05f..0.95f, onValueChangeFinished = { vm.onThresholdChanged() }, colors = sc)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("NMS IoU threshold", fontSize = 13.sp, color = Ink)
            Text("${(vm.iou * 100).toInt()}%", fontSize = 13.sp, fontWeight = FontWeight.Bold, color = accent)
        }
        Slider(vm.iou, { vm.iou = it }, valueRange = 0.1f..0.9f, onValueChangeFinished = { vm.onThresholdChanged() }, colors = sc)
        Text("Compute backend", fontSize = 13.sp, color = Ink)
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            listOf("CPU", "GPU", "NNAPI").forEach { b ->
                FilterChip(
                    selected = vm.backend == b, onClick = { vm.selectBackend(b) }, label = { Text(b, fontSize = 12.sp) },
                    colors = FilterChipDefaults.filterChipColors(selectedContainerColor = accent.copy(alpha = 0.16f), selectedLabelColor = accent)
                )
            }
        }
        if (vm.mode == 1) {
            val chipColors = FilterChipDefaults.filterChipColors(selectedContainerColor = accent.copy(alpha = 0.16f), selectedLabelColor = accent)
            Text("Playback mode", fontSize = 13.sp, color = Ink)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                FilterChip(selected = !vm.vidFrameSkip, onClick = { vm.setVideoFrameSkip(false) },
                    label = { Text("Original Speed", fontSize = 12.sp) }, colors = chipColors)
                FilterChip(selected = vm.vidFrameSkip, onClick = { vm.setVideoFrameSkip(true) },
                    label = { Text("Frame skip", fontSize = 12.sp) }, colors = chipColors)
            }
            if (vm.vidFrameSkip) {
                Text("Analyse every N-th frame", fontSize = 12.sp, color = Muted)
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf(2, 3, 5).forEach { n ->
                        FilterChip(selected = vm.vidSkipN == n, onClick = { vm.setVideoSkipN(n) },
                            label = { Text("${n}x", fontSize = 12.sp) }, colors = chipColors)
                    }
                }
                Text("Runs slower than real time: every analysed frame is shown until the video ends.",
                    fontSize = 11.sp, color = Muted)
            }
        }
        Text("Running on ${vm.backendUsed}  •  input ${vm.inputSize}  •  ${vm.classCount} classes", fontSize = 12.sp, color = Muted)
    }
}

// ───────────────────────────── Action buttons (always visible) ─────────────

class Act(val label: String, val icon: ImageVector, val color: Color, val enabled: Boolean = true, val onClick: () -> Unit)

@Composable
fun ActionDock(vm: Controller) {
    val acts: List<Act> = when (vm.mode) {
        0 -> listOf(                                                       // 3 → one row of 3
            Act("Select Image", Icons.Rounded.AddPhotoAlternate, Violet) { vm.pickImage() },
            Act("Clear", Icons.Rounded.DeleteSweep, Slate, vm.imgBmp != null) { vm.clearImage() },
            Act("Save Result", Icons.Rounded.Save, Blue, vm.imgBmp != null) { vm.saveImage() }
        )
        1 -> listOf(                                                       // 4 → 2 × 2
            Act("Select Video", Icons.Rounded.VideoLibrary, Orange) { vm.pickVideo() },
            Act(if (vm.vidPlaying) "Pause" else "Play", if (vm.vidPlaying) Icons.Rounded.Pause else Icons.Rounded.PlayArrow,
                Emerald, vm.vidLoaded) { vm.toggleVideo() },
            Act("Stop", Icons.Rounded.Stop, Red, vm.vidAlive || vm.vidProgress > 0f) { vm.stopVideo() },
            Act("Clear", Icons.Rounded.DeleteSweep, Slate, vm.vidLoaded) { vm.clearVideo() }
        )
        else -> listOf(                                                    // 6 → 3 + 3
            Act("Start Camera", Icons.Rounded.Videocam, Emerald, !vm.liveRunning) { vm.startLive() },
            Act("Swap Cam", Icons.Rounded.Cameraswitch, Blue, vm.camInfos.size > 1) { vm.swapCamera() },
            Act("Stop", Icons.Rounded.Stop, Red, vm.liveRunning) { vm.stopLive() },
            Act("Clear", Icons.Rounded.DeleteSweep, Slate, vm.liveRunning || vm.frozenBmp != null) { vm.clearLive() },
            Act("Capture", Icons.Rounded.PhotoCamera, Pink, vm.liveRunning || vm.frozenBmp != null) { vm.capture() },
            Act("Rescan", Icons.Rounded.Refresh, Teal) { vm.rescanCameras() }
        )
    }
    val cols = if (acts.size == 4) 2 else 3
    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(20.dp), color = Color.White, shadowElevation = 4.dp) {
        Column(Modifier.padding(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            acts.chunked(cols).forEach { row ->
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    row.forEach { ActionButton(it, Modifier.weight(1f)) }
                }
            }
        }
    }
}

@Composable
fun ActionButton(a: Act, modifier: Modifier) {
    Button(
        onClick = a.onClick, enabled = a.enabled,
        modifier = modifier.height(58.dp), shape = RoundedCornerShape(16.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = a.color, contentColor = Color.White,
            disabledContainerColor = a.color.copy(alpha = 0.25f), disabledContentColor = Color.White.copy(alpha = 0.85f)
        ),
        contentPadding = PaddingValues(horizontal = 4.dp, vertical = 4.dp)
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center) {
            Icon(a.icon, null, Modifier.size(22.dp))
            Text(a.label, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
        }
    }
}

// ───────────────────────────── Status bar ──────────────────────────────────

@Composable
fun StatusBar(vm: Controller) {
    val dot = when (vm.statusKind) {
        Kind.OK -> Color(0xFF22C55E); Kind.BUSY -> Color(0xFF3B82F6)
        Kind.WARN -> Color(0xFFF59E0B); Kind.ERROR -> Red
    }
    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(14.dp), color = Color.White, shadowElevation = 2.dp) {
        Row(Modifier.padding(horizontal = 12.dp, vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(10.dp).clip(CircleShape).background(dot))
            Spacer(Modifier.width(8.dp))
            Text(vm.status, Modifier.weight(1f), fontSize = 12.sp, color = Ink, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Spacer(Modifier.width(8.dp))
            Text("${vm.backendUsed} • ${vm.inputSize}", fontSize = 11.sp, color = Muted, fontWeight = FontWeight.Medium, maxLines = 1)
        }
    }
}