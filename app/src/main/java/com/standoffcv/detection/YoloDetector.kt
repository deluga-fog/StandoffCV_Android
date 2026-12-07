package com.standoffcv.detection

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.Build
import android.os.SystemClock
import android.system.Os
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo

/**
 * Детектор YOLO для Standoff.
 *
 * TFLite-модели идут через существующий нативный C++ путь / [LegacyDetector].
 * Для явно выбранной `.onnx`-модели используется ONNX Runtime + QNN HTP.
 * QNN создаётся только для выбранного `best_qnn.onnx`, без тихого перехода
 * на CPU/TFLite при ошибке EPContext.
 */
class YoloDetector(
    context: Context,
    private val modelName: String = "yolo11n_int8.tflite",
    private val inputSize: Int = 640,
    private val confThreshold: Float = 0.25f,
    private val nmsThreshold: Float = 0.45f,
    /**
     * Позволяет собрать детектор на конкретном бэкенде, минуя настройки.
     * Нужно для экрана «Тест бэкендов», где все режимы прогоняются подряд.
     */
    private val backendOverride: String? = null
) {

    companion object {
        private const val TAG = "YoloDetector"

        /** Сколько CPU-потоков отдаём движку. */
        private const val DEFAULT_THREADS = 4
        private const val QNN_PROVIDER_NAME = "QNNExecutionProvider"
        private val qnnRegistrationLock = Any()
        @Volatile private var qnnProviderRegistered = false

        val standoffLabels = arrayOf(
            "Terrorist",
            "Counter-Terrorist",
            "Terrorist Head",
            "Counter-Terrorist Head"
        )

        val cocoLabels = arrayOf(
            "person", "bicycle", "car", "motorcycle", "airplane", "bus",
            "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign",
            "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
            "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
            "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
            "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
            "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
            "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table",
            "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
            "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
            "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
        )
    }

    private val appContext = context.applicationContext

    private var nativeHandle: Long = 0L
    private var legacy: LegacyDetector? = null

    // ONNX/QNN используется только если явно выбрана .onnx-модель.
    private val qnnMode = backendOverride == null && modelName.endsWith(".onnx", ignoreCase = true)
    private var ortEnvironment: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private var ortSessionOptions: OrtSession.SessionOptions? = null
    private var qnnInputName: String? = null
    private var qnnOutputName: String? = null
    private var qnnInitError: String? = null
    private var qnnInputFloats: FloatBuffer? = null

    private var sourceBitmap: Bitmap? = null
    private var letterboxBitmap: Bitmap? = null
    private var letterboxCanvas: Canvas? = null
    private val letterboxRect = RectF()
    private val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private var sourcePixels = IntArray(0)
    private var scaledPixels = IntArray(0)
    private var letterboxScale = 1f
    private var letterboxPadX = 0f
    private var letterboxPadY = 0f
    private var lastHudSampleMs = 0L
    private var lastQnnErrorLogMs = 0L
    @Volatile private var qnnHudR = 0f
    @Volatile private var qnnHudG = 0f
    @Volatile private var qnnHudB = 0f

    @Volatile
    private var backendName: String = "CPU"

    @Volatile
    private var lastPreprocessMs: Double = 0.0

    @Volatile
    private var lastInferenceMs: Double = 0.0

    @Volatile
    private var lastPostprocessMs: Double = 0.0

    @Volatile
    private var lastTotalMs: Double = 0.0

    @Volatile
    private var hudTeam: String = "enemy"

    @Volatile
    private var hudR: Float = 0f

    @Volatile
    private var hudG: Float = 0f

    @Volatile
    private var hudB: Float = 0f

    private val backendMode: String = run {
        val prefs = appContext.getSharedPreferences("StandoffCV", Context.MODE_PRIVATE)
        backendOverride ?: (
            prefs.getString(
                "backend_mode",
                if (prefs.getBoolean("use_nnapi", true)) "nnapi_accel" else "cpu"
            ) ?: "nnapi_accel"
        )
    }

    init {
        if (qnnMode) initializeQnn() else initializeTfliteBackend()
    }

    private fun initializeTfliteBackend() {
        if (NativeBridge.isAvailable) {
            try {
                val modelFile = ModelStore.materialize(appContext, modelName)
                if (modelFile != null) {
                    val handle = NativeBridge.nativeCreate(
                        modelFile.absolutePath,
                        backendToNative(backendMode),
                        DEFAULT_THREADS,
                        appContext.cacheDir.absolutePath,
                        modelName.replace('.', '_'),
                        inputSize
                    )
                    if (handle != 0L) {
                        nativeHandle = handle
                        backendName = NativeBridge.nativeBackendName(handle)
                        val shape = NativeBridge.nativeOutputShape(handle)
                        Log.i(TAG, "Native detector ready: $backendName, output=${shape.contentToString()}, model=${modelFile.name}")
                    } else {
                        Log.e(TAG, "Native engine not created: ${NativeBridge.nativeLastError()}")
                    }
                }
            } catch (e: Throwable) {
                Log.e(TAG, "Native init failed, fallback to Kotlin implementation", e)
            }
        }
        if (nativeHandle == 0L) {
            Log.w(TAG, "Native path unavailable — используем Kotlin-реализацию")
            legacy = LegacyDetector(appContext, modelName, inputSize, confThreshold, nmsThreshold, backendMode)
            backendName = legacy!!.backendName
        }
    }

    private fun configureQnnRuntimeSearchPaths() {
        val appNativeDir = appContext.applicationInfo.nativeLibraryDir
        val vendorPaths = listOf(
            "/odm/lib/rfsa/adsp", "/vendor/lib/rfsa/adsp/", "/system/lib/rfsa/adsp",
            "/system/vendor/lib/rfsa/adsp", "/dsp"
        )
        val existing = System.getenv("ADSP_LIBRARY_PATH")?.split(';')?.filter { it.isNotBlank() }.orEmpty()
        Os.setenv("ADSP_LIBRARY_PATH", (listOf(appNativeDir) + vendorPaths + existing).distinct().joinToString(";"), true)
    }

    private fun initializeQnn() {
        backendName = "QNN-HTP"
        try {
            if (Build.VERSION.SDK_INT < 27) throw IllegalStateException("QNN HTP требует Android API 27+")
            val modelFile = ModelStore.materialize(appContext, modelName)
                ?: throw IllegalStateException("Не найден asset $modelName в app/src/main/assets/")
            configureQnnRuntimeSearchPaths()
            val env = OrtEnvironment.getEnvironment()
            val options = OrtSession.SessionOptions()
            var createdSession: OrtSession? = null
            try {
                options.setIntraOpNumThreads(1)
                val pluginFile = File(appContext.applicationInfo.nativeLibraryDir, "libonnxruntime_providers_qnn.so")
                if (!pluginFile.isFile) throw IllegalStateException("QNN EP plugin не найден: ${pluginFile.absolutePath}")
                synchronized(qnnRegistrationLock) {
                    if (!qnnProviderRegistered) {
                        env.registerExecutionProviderLibrary(QNN_PROVIDER_NAME, pluginFile.absolutePath)
                        qnnProviderRegistered = true
                    }
                }
                val qnnDevices = env.epDevices.filter { it.epName == QNN_PROVIDER_NAME }
                if (qnnDevices.isEmpty()) throw IllegalStateException("ONNX Runtime не обнаружил QNN-устройство")
                options.addExecutionProvider(qnnDevices, mapOf("backend_path" to "libQnnHtp.so"))
                options.addConfigEntry("session.disable_cpu_ep_fallback", "1")
                val session = env.createSession(modelFile.absolutePath, options)
                createdSession = session
                val inputName = session.inputNames.firstOrNull() ?: error("Нет входного тензора")
                val outputName = session.outputNames.firstOrNull() ?: error("Нет выходного тензора")
                val inputInfo = session.inputInfo[inputName]?.info as? TensorInfo ?: error("Нет TensorInfo входа")
                val outputInfo = session.outputInfo[outputName]?.info as? TensorInfo ?: error("Нет TensorInfo выхода")
                require(inputInfo.type == OnnxJavaType.FLOAT && outputInfo.type == OnnxJavaType.FLOAT) {
                    "Ожидались Float32 тензоры; input=${inputInfo.type}, output=${outputInfo.type}"
                }
                require(inputInfo.shape.contentEquals(longArrayOf(1, 960, 960, 3))) {
                    "Неожиданная форма входа: ${inputInfo.shape.contentToString()}"
                }
                require(outputInfo.shape.contentEquals(longArrayOf(1, 8, 18900))) {
                    "Неожиданная форма выхода: ${outputInfo.shape.contentToString()}"
                }
                val floatBuffer = ByteBuffer.allocateDirect(960 * 960 * 3 * 4)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer()
                val pixels = IntArray(960 * 960)
                ortEnvironment = env
                ortSession = session
                ortSessionOptions = options
                qnnInputName = inputName
                qnnOutputName = outputName
                qnnInputFloats = floatBuffer
                scaledPixels = pixels
                backendName = "QNN-HTP/EPContext"
                Log.i(TAG, "QNN session ready: input=$inputName ${inputInfo.shape.contentToString()}, output=$outputName ${outputInfo.shape.contentToString()}")
            } catch (e: Throwable) {
                try { createdSession?.close() } catch (_: Throwable) {}
                try { options.close() } catch (_: Throwable) {}
                throw e
            }
        } catch (e: Throwable) {
            qnnInitError = "${e.javaClass.simpleName}: ${e.message ?: "ошибка инициализации QNN"}"
            backendName = "QNN-HTP ERROR"
            Log.e(TAG, "QNN HTP init failed; CPU fallback disabled", e)
        }
    }

    private fun backendToNative(mode: String): Int = when (mode) {
        "nnapi_accel" -> NativeBridge.BACKEND_NNAPI_ACCEL
        "nnapi_compat" -> NativeBridge.BACKEND_NNAPI_COMPAT
        "xnnpack" -> NativeBridge.BACKEND_XNNPACK
        else -> NativeBridge.BACKEND_CPU
    }

    /**
     * Основной путь: кадр из MediaProjection без промежуточных Bitmap.
     */
    @Synchronized
    fun detectFrame(frame: FrameBuffer): List<DetectionResult> {
        if (qnnMode) return detectQnnFrame(frame)
        val handle = nativeHandle
        if (handle == 0L) {
            val fallback = legacy ?: return emptyList()
            val bitmap = fallback.frameToBitmap(frame) ?: return emptyList()
            return fallback.detect(bitmap)
        }

        val count = NativeBridge.detect(
            handle, frame, confThreshold, nmsThreshold
        )
        if (count <= 0) return emptyList()

        val meta = NativeBridge.metaBuffer
        hudR = meta.get(0)
        hudG = meta.get(1)
        hudB = meta.get(2)
        lastPreprocessMs = meta.get(3).toDouble()
        lastInferenceMs = meta.get(4).toDouble()
        lastPostprocessMs = meta.get(5).toDouble()
        lastTotalMs = meta.get(6).toDouble()
        hudTeam = if (hudB > hudR + 25f) "teammate" else "enemy"

        val results = NativeBridge.resultsBuffer
        val out = ArrayList<DetectionResult>(count)
        for (i in 0 until count) {
            val base = i * NativeBridge.FLOATS_PER_DETECTION
            val flags = results.get(base + 6).toInt()
            val custom = (flags and NativeBridge.FLAG_CUSTOM) != 0
            val classId = results.get(base + 5).toInt()
            val label = if (custom) {
                standoffLabels.getOrElse(classId) { "class_$classId" }
            } else {
                cocoLabels.getOrElse(classId) { "class_$classId" }
            }
            val isEnemy = if (custom) {
                (flags and NativeBridge.FLAG_ENEMY) != 0
            } else {
                // Для COCO-моделей команду определяет HUD-полоска — она считается
                // один раз на кадр, а не по разу на каждую детекцию.
                hudTeam == "enemy"
            }

            out.add(
                DetectionResult(
                    x1Percent = results.get(base),
                    y1Percent = results.get(base + 1),
                    x2Percent = results.get(base + 2),
                    y2Percent = results.get(base + 3),
                    label = label,
                    confidence = results.get(base + 4),
                    isEnemy = isEnemy
                )
            )
        }
        return out
    }

    private data class QnnCandidate(
        val x1: Float, val y1: Float, val x2: Float, val y2: Float,
        val confidence: Float, val classId: Int
    )

    private fun detectQnnFrame(frame: FrameBuffer): List<DetectionResult> {
        val session = ortSession ?: return emptyList()
        val env = ortEnvironment ?: return emptyList()
        val inputName = qnnInputName ?: return emptyList()
        val outputName = qnnOutputName ?: return emptyList()
        require(frame.width > 0 && frame.height > 0 && frame.pixelStride >= 4) { "Некорректный RGBA-кадр" }
        val totalStart = System.nanoTime()
        val preStart = System.nanoTime()
        prepareQnnInput(frame)
        sampleHudIfDue(frame)
        val preMs = elapsed(preStart)

        val inferStart = System.nanoTime()
        val input = OnnxTensor.createTensor(env, qnnInputFloats ?: return emptyList(), longArrayOf(1, 960, 960, 3))
        val output = try {
            input.use {
                session.run(mapOf(inputName to input)).use { result ->
                    val tensor = result.get(0) as? OnnxTensor ?: error("Выход $outputName не Tensor")
                    val values = tensor.floatBuffer ?: error("Выход $outputName не Float32")
                    values.rewind()
                    values
                }
            }
        } catch (e: Throwable) {
            val now = SystemClock.elapsedRealtime()
            if (now - lastQnnErrorLogMs >= 5000L) {
                lastQnnErrorLogMs = now
                Log.e(TAG, "QNN HTP inference failed; CPU fallback is disabled", e)
            }
            return emptyList()
        }
        val inferMs = elapsed(inferStart)

        val postStart = System.nanoTime()
        val detections = parseQnnOutput(output, frame.width, frame.height)
        val results = suppressQnn(detections)
        val postMs = elapsed(postStart)
        lastPreprocessMs = preMs
        lastInferenceMs = inferMs
        lastPostprocessMs = postMs
        lastTotalMs = elapsed(totalStart)
        if (qnnHudB > qnnHudR + 25f) hudTeam = "teammate"
        else if (qnnHudR > qnnHudB + 25f) hudTeam = "enemy"
        return results
    }

    private fun prepareQnnInput(frame: FrameBuffer) {
        require(frame.rowStride > 0 && frame.rowStride >= (frame.width - 1) * frame.pixelStride + 4) {
            "Некорректный rowStride=${frame.rowStride}"
        }
        val base = frame.data.position()
        val lastByte = base.toLong() + (frame.height - 1L) * frame.rowStride +
            (frame.width - 1L) * frame.pixelStride + 3L
        require(lastByte < frame.data.limit().toLong()) { "Буфер короче размеров/stride кадра" }
        val buffer = frame.data.duplicate()
        val n = frame.width * frame.height
        if (sourcePixels.size != n) sourcePixels = IntArray(n)
        var out = 0
        for (y in 0 until frame.height) {
            var pos = base + y * frame.rowStride
            for (x in 0 until frame.width) {
                val r = buffer.get(pos).toInt() and 255
                val g = buffer.get(pos + 1).toInt() and 255
                val b = buffer.get(pos + 2).toInt() and 255
                val a = buffer.get(pos + 3).toInt() and 255
                sourcePixels[out++] = (a shl 24) or (r shl 16) or (g shl 8) or b
                pos += frame.pixelStride
            }
        }
        val src = ensureSourceBitmap(frame.width, frame.height)
        src.setPixels(sourcePixels, 0, frame.width, 0, 0, frame.width, frame.height)

        val scale = min(960f / frame.width, 960f / frame.height)
        val w = frame.width * scale
        val h = frame.height * scale
        letterboxScale = scale
        letterboxPadX = (960f - w) * 0.5f
        letterboxPadY = (960f - h) * 0.5f
        val target = ensureLetterboxBitmap()
        val canvas = letterboxCanvas ?: Canvas(target).also { letterboxCanvas = it }
        canvas.drawColor(Color.rgb(114, 114, 114))
        letterboxRect.set(letterboxPadX, letterboxPadY, letterboxPadX + w, letterboxPadY + h)
        canvas.drawBitmap(src, null, letterboxRect, bitmapPaint)
        target.getPixels(scaledPixels, 0, 960, 0, 0, 960, 960)
        val floats = qnnInputFloats ?: error("FloatBuffer QNN не создан")
        floats.clear()
        for (pixel in scaledPixels) {
            floats.put(((pixel shr 16) and 255) / 255f)
            floats.put(((pixel shr 8) and 255) / 255f)
            floats.put((pixel and 255) / 255f)
        }
        floats.flip()
    }

    private fun ensureSourceBitmap(width: Int, height: Int): Bitmap {
        val current = sourceBitmap
        if (current != null && !current.isRecycled && current.width == width && current.height == height) return current
        try { current?.recycle() } catch (_: Throwable) {}
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
            sourceBitmap = it
            sourcePixels = IntArray(width * height)
        }
    }

    private fun ensureLetterboxBitmap(): Bitmap {
        val current = letterboxBitmap
        if (current != null && !current.isRecycled) return current
        return Bitmap.createBitmap(960, 960, Bitmap.Config.ARGB_8888).also { letterboxBitmap = it }
    }

    private fun parseQnnOutput(output: FloatBuffer, width: Int, height: Int): List<QnnCandidate> {
        val anchors = 18900
        require(output.capacity() >= 8 * anchors) { "Короткий QNN output buffer: ${output.capacity()}" }
        val candidates = ArrayList<QnnCandidate>()
        for (i in 0 until anchors) {
            var classId = 0
            var score = output.get(4 * anchors + i)
            for (c in 1..3) {
                val current = output.get((4 + c) * anchors + i)
                if (current > score) { score = current; classId = c }
            }
            if (!score.isFinite() || score < confThreshold) continue
            val cx = output.get(i); val cy = output.get(anchors + i)
            val w = output.get(2 * anchors + i); val h = output.get(3 * anchors + i)
            if (!cx.isFinite() || !cy.isFinite() || !w.isFinite() || !h.isFinite() || w <= 0f || h <= 0f) continue
            val x1 = ((cx - w / 2f - letterboxPadX) / letterboxScale / width).coerceIn(0f, 1f)
            val y1 = ((cy - h / 2f - letterboxPadY) / letterboxScale / height).coerceIn(0f, 1f)
            val x2 = ((cx + w / 2f - letterboxPadX) / letterboxScale / width).coerceIn(0f, 1f)
            val y2 = ((cy + h / 2f - letterboxPadY) / letterboxScale / height).coerceIn(0f, 1f)
            if (x2 > x1 && y2 > y1) candidates.add(QnnCandidate(x1, y1, x2, y2, score, classId))
        }
        return candidates
    }

    private fun suppressQnn(input: List<QnnCandidate>): List<DetectionResult> {
        val selected = ArrayList<QnnCandidate>(64)
        for (candidate in input.sortedByDescending { it.confidence }) {
            var overlap = false
            for (kept in selected) {
                if (candidate.classId == kept.classId && qnnIou(candidate, kept) > nmsThreshold) {
                    overlap = true; break
                }
            }
            if (!overlap) {
                selected.add(candidate)
                if (selected.size == 64) break
            }
        }
        return selected.map {
            DetectionResult(it.x1, it.y1, it.x2, it.y2, standoffLabels[it.classId], it.confidence,
                isEnemy = it.classId == 0 || it.classId == 2)
        }
    }

    private fun qnnIou(a: QnnCandidate, b: QnnCandidate): Float {
        val iw = max(0f, min(a.x2, b.x2) - max(a.x1, b.x1))
        val ih = max(0f, min(a.y2, b.y2) - max(a.y1, b.y1))
        val intersection = iw * ih
        val union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - intersection
        return if (union > 0f) intersection / union else 0f
    }

    private fun sampleHudIfDue(frame: FrameBuffer) {
        val now = SystemClock.elapsedRealtime()
        if (lastHudSampleMs != 0L && now - lastHudSampleMs < 10_000L) return
        lastHudSampleMs = now
        val left = (frame.width * 0.37f).toInt().coerceIn(0, frame.width - 1)
        val right = (frame.width * 0.425f).toInt().coerceIn(left + 1, frame.width)
        val top = (frame.height * 0.959f).toInt().coerceIn(0, frame.height - 1)
        val bottom = (frame.height * 0.970f).toInt().coerceIn(top + 1, frame.height)
        val buffer = frame.data.duplicate(); val base = frame.data.position()
        var r = 0L; var g = 0L; var b = 0L; var count = 0
        for (y in top until bottom) {
            var pos = base + y * frame.rowStride + left * frame.pixelStride
            for (x in left until right) {
                r += buffer.get(pos).toInt() and 255
                g += buffer.get(pos + 1).toInt() and 255
                b += buffer.get(pos + 2).toInt() and 255
                count++; pos += frame.pixelStride
            }
        }
        if (count > 0) {
            qnnHudR = r.toFloat() / count; qnnHudG = g.toFloat() / count; qnnHudB = b.toFloat() / count
            if (qnnHudB > qnnHudR + 25f) hudTeam = "teammate"
            else if (qnnHudR > qnnHudB + 25f) hudTeam = "enemy"
        }
    }

    private fun benchmarkQnnInference(iterations: Int): FloatArray? {
        val session = ortSession ?: return null
        val env = ortEnvironment ?: return null
        val inputName = qnnInputName ?: return null
        val inputBuffer = qnnInputFloats ?: return null
        if (iterations <= 0) return null
        return try {
            val tensor = OnnxTensor.createTensor(env, inputBuffer, longArrayOf(1, 960, 960, 3))
            tensor.use {
                repeat(3) { session.run(mapOf(inputName to tensor)).use { } }
                val times = FloatArray(iterations)
                for (i in 0 until iterations) {
                    val start = System.nanoTime()
                    session.run(mapOf(inputName to tensor)).use { }
                    times[i] = (System.nanoTime() - start) / 1_000_000f
                }
                val sorted = times.sorted()
                floatArrayOf(times.average().toFloat(), sorted.first(), sorted.last())
            }
        } catch (e: Throwable) {
            Log.e(TAG, "QNN benchmark failed; no CPU fallback", e)
            null
        }
    }

    private fun elapsed(startNanos: Long): Double = (System.nanoTime() - startNanos) / 1_000_000.0

    /**
     * Совместимость со старым API: Bitmap на входе.
     * Нативный путь копирует пиксели один раз и дальше работает как обычно.
     */
    fun detect(bitmap: Bitmap): List<DetectionResult> {
        if (qnnMode) {
            val frame = bitmapToFrame(bitmap) ?: return emptyList()
            return detectFrame(frame)
        }
        val handle = nativeHandle
        if (handle == 0L) {
            return legacy?.detect(bitmap) ?: emptyList()
        }
        val frame = bitmapToFrame(bitmap) ?: return emptyList()
        return detectFrame(frame)
    }

    private fun bitmapToFrame(bitmap: Bitmap): FrameBuffer? {
        if (bitmap.config != Bitmap.Config.ARGB_8888) return null
        return try {
            val width = bitmap.width
            val height = bitmap.height
            val buffer = ByteBuffer
                .allocateDirect(width * height * 4)
                .order(ByteOrder.nativeOrder())
            bitmap.copyPixelsToBuffer(buffer)
            buffer.rewind()
            FrameBuffer(buffer, width, height, width * 4, 4)
        } catch (e: Exception) {
            Log.e(TAG, "Не удалось скопировать Bitmap в буфер", e)
            null
        }
    }

    fun getLastPerformanceText(): String {
        if (qnnMode && ortSession == null && qnnInitError != null) {
            return "AI $backendName: $qnnInitError"
        }
        return "AI $backendName  pre:${lastPreprocessMs.toInt()}ms  " +
                "inf:${lastInferenceMs.toInt()}ms  post:${lastPostprocessMs.toInt()}ms  " +
                "total:${lastTotalMs.toInt()}ms"
    }

    fun getBackendName(): String = backendName

    /** Работает ли нативный путь (а не Kotlin-фолбэк). */
    fun isNative(): Boolean = nativeHandle != 0L || ortSession != null

    /**
     * Замер чистого инференса: [avg, min, max] в миллисекундах.
     * Возвращает null, если нативный движок недоступен.
     */
    fun benchmarkInference(iterations: Int = 15): FloatArray? {
        if (qnnMode) return benchmarkQnnInference(iterations)
        val handle = nativeHandle
        if (handle == 0L) return null
        return NativeBridge.benchmark(handle, iterations)
    }

    /**
     * Команда по нижней HUD-полоске (из последнего обработанного кадра).
     */
    fun getTeamByHealthBar(): String = hudTeam

    fun getTeamDebugText(): String {
        val r = if (qnnMode) qnnHudR else hudR
        val g = if (qnnMode) qnnHudG else hudG
        val b = if (qnnMode) qnnHudB else hudB
        return "HUD $hudTeam  R:${r.toInt()} G:${g.toInt()} B:${b.toInt()}  " +
                "B-R:${(b - r).toInt()}  ROI 37-42.5% / 95.9-97.0%"
    }

    /** Старый вариант: считает команду по конкретному Bitmap. */
    fun getTeamByHealthBar(bitmap: Bitmap): String {
        if (qnnMode) return hudTeam
        val fallback = legacy ?: return hudTeam
        return fallback.getTeamByHealthBar(bitmap)
    }

    /** Старый вариант: отладочный текст по конкретному Bitmap. */
    fun getTeamDebugText(bitmap: Bitmap): String {
        if (qnnMode) return getTeamDebugText()
        val fallback = legacy ?: return getTeamDebugText()
        return fallback.getTeamDebugText(bitmap)
    }

    fun close() {
        try { ortSession?.close() } catch (_: Throwable) {}
        ortSession = null
        try { ortSessionOptions?.close() } catch (_: Throwable) {}
        ortSessionOptions = null
        qnnInputFloats = null
        sourceBitmap?.let { try { it.recycle() } catch (_: Throwable) {} }
        sourceBitmap = null
        letterboxBitmap?.let { try { it.recycle() } catch (_: Throwable) {} }
        letterboxBitmap = null
        letterboxCanvas = null
        if (nativeHandle != 0L) {
            NativeBridge.nativeRelease(nativeHandle)
            nativeHandle = 0L
        }
        legacy?.close()
        legacy = null
    }
}
