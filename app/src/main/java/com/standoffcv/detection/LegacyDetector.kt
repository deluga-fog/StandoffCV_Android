package com.standoffcv.detection

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

/**
 * Kotlin-реализация детектора — запасной путь.
 *
 * Используется только если нативная библиотека не загрузилась или модель не
 * открылась через C API. Логика та же, что была в исходной версии проекта:
 * TFLite на Java, letterbox через Canvas, разбор выхода и NMS в Kotlin.
 *
 * Основной путь — нативный (см. [YoloDetector]).
 */
internal class LegacyDetector(
    context: Context,
    private val modelName: String = "yolo11n_int8.tflite",
    private val inputSize: Int = 640,
    private val confThreshold: Float = 0.25f,
    private val nmsThreshold: Float = 0.45f,
    backendMode: String = "nnapi_accel"
) {

    companion object {
        private const val TAG = "LegacyDetector"
    }

    private var interpreter: Interpreter? = null
    private var nnApiDelegate: NnApiDelegate? = null
    private var outputShape: IntArray = intArrayOf()

    var backendName: String = "CPU"
        private set

    private val reusablePixels = IntArray(inputSize * inputSize)
    private var reusableOutput: Array<Array<FloatArray>>? = null
    private var reusableInput: ByteBuffer? = null

    private val reusableLetterboxBitmap = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
    private val reusableLetterboxCanvas = Canvas(reusableLetterboxBitmap)
    private val reusableLetterboxRect = RectF()
    private val reusableBitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG)

    init {
        val model: MappedByteBuffer? = try {
            val modelFile = ModelStore.materialize(context, modelName)
                ?: throw IllegalStateException("Model asset not found: $modelName")
            FileInputStream(modelFile).channel.use { channel ->
                channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size())
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to map model file: $modelName", e)
            null
        }

        if (model != null) {
            try {
                val options = Interpreter.Options().apply { setNumThreads(4) }

                if (backendMode != "cpu") {
                    val nnOptions = NnApiDelegate.Options().apply {
                        // ВАЖНО: в NNAPI всего три значения —
                        // 0 = LOW_POWER, 1 = FAST_SINGLE_ANSWER, 2 = SUSTAINED_SPEED.
                        // В исходной версии стояло 3, такого значения нет.
                        setExecutionPreference(2)
                        setAllowFp16(true)
                        setCacheDir(context.cacheDir.absolutePath)
                        setModelToken(modelName.replace('.', '_'))
                        setUseNnapiCpu(backendMode != "nnapi_accel")
                    }
                    nnApiDelegate = NnApiDelegate(nnOptions)
                    options.addDelegate(nnApiDelegate)
                    backendName = if (backendMode == "nnapi_accel") "NNAPI-ACCEL" else "NNAPI-COMPAT"
                } else {
                    backendName = "CPU"
                }

                interpreter = Interpreter(model, options)
                outputShape = interpreter?.getOutputTensor(0)?.shape() ?: intArrayOf()
                Log.d(
                    TAG,
                    "Loaded model=$modelName backend=$backendName outputShape=${outputShape.joinToString(prefix = "[", postfix = "]")}"
                )
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load model with backend=$backendMode, fallback to CPU", e)
                try { nnApiDelegate?.close() } catch (_: Exception) {}
                nnApiDelegate = null
                backendName = "CPU-FALLBACK"
                try {
                    val cpuOptions = Interpreter.Options().apply { setNumThreads(4) }
                    interpreter = Interpreter(model, cpuOptions)
                    outputShape = interpreter?.getOutputTensor(0)?.shape() ?: intArrayOf()
                } catch (cpuError: Exception) {
                    Log.e(TAG, "CPU fallback failed for model: $modelName", cpuError)
                    interpreter = null
                }
            }
        }
    }

    /** Конвертирует кадр из MediaProjection в Bitmap (используется только в запасном пути). */
    fun frameToBitmap(frame: FrameBuffer): Bitmap? {
        return try {
            val rowPadding = frame.rowStride - frame.pixelStride * frame.width
            val padded = Bitmap.createBitmap(
                frame.width + rowPadding / frame.pixelStride,
                frame.height,
                Bitmap.Config.ARGB_8888
            )
            val buffer = frame.data.duplicate()
            buffer.rewind()
            padded.copyPixelsFromBuffer(buffer)

            if (rowPadding == 0) {
                padded
            } else {
                val cropped = Bitmap.createBitmap(padded, 0, 0, frame.width, frame.height)
                padded.recycle()
                cropped
            }
        } catch (e: Exception) {
            Log.e(TAG, "Не удалось построить Bitmap из кадра", e)
            null
        }
    }

    fun detect(bitmap: Bitmap): List<DetectionResult> {
        val tflite = interpreter ?: return emptyList()
        if (outputShape.size != 3 || outputShape[0] != 1) {
            Log.e(TAG, "Unsupported output shape: ${outputShape.joinToString()}")
            return emptyList()
        }

        val originalWidth = bitmap.width
        val originalHeight = bitmap.height

        val letterbox = letterboxBitmap(bitmap, inputSize, inputSize)
        val inputBuffer = bitmapToByteBuffer(letterbox.bitmap)

        val dim1 = outputShape[1]
        val dim2 = outputShape[2]
        val output = reusableOutput ?: Array(1) { Array(dim1) { FloatArray(dim2) } }.also {
            reusableOutput = it
        }

        try {
            tflite.run(inputBuffer, output)
        } catch (e: Exception) {
            Log.e(TAG, "Inference failed", e)
            return emptyList()
        }

        val rawResults = parseOutput(output, dim1, dim2, letterbox, originalWidth, originalHeight)
        val filtered = nms(rawResults, nmsThreshold)

        // Команда считается ОДИН раз на кадр. В исходной версии
        // getTeamByHealthBar() вызывался на каждую детекцию — это создавало
        // Bitmap-кроп и целый массив пикселей на каждую находку.
        val teamByHealthBar = getTeamByHealthBar(bitmap)

        return filtered.map { det ->
            DetectionResult(
                x1Percent = det.x1 / originalWidth.toFloat(),
                y1Percent = det.y1 / originalHeight.toFloat(),
                x2Percent = det.x2 / originalWidth.toFloat(),
                y2Percent = det.y2 / originalHeight.toFloat(),
                label = det.label,
                confidence = det.confidence,
                isEnemy = det.isEnemy ?: (teamByHealthBar == "enemy")
            )
        }
    }

    private fun parseOutput(
        output: Array<Array<FloatArray>>,
        dim1: Int,
        dim2: Int,
        letterbox: LetterboxResult,
        originalWidth: Int,
        originalHeight: Int
    ): MutableList<RawDetection> {
        val rawResults = mutableListOf<RawDetection>()

        // YOLOv8/YOLO11 often: [1, attrs, anchors], e.g. [1, 8, 8400] for 4 custom classes.
        val channelsFirst = dim1 <= 32 && dim2 > dim1

        if (channelsFirst) {
            val attrs = dim1
            val anchors = dim2
            val numClasses = attrs - 4
            val custom4 = numClasses == 4

            for (i in 0 until anchors) {
                val cx = output[0][0][i]
                val cy = output[0][1][i]
                val w = output[0][2][i]
                val h = output[0][3][i]

                var bestClass = 0
                var bestScore = 0f
                for (c in 0 until numClasses) {
                    val s = output[0][4 + c][i]
                    if (s > bestScore) {
                        bestScore = s
                        bestClass = c
                    }
                }

                if (bestScore < confThreshold) continue

                addRawDetection(
                    rawResults, cx, cy, w, h, bestScore, bestClass, custom4,
                    letterbox, originalWidth, originalHeight
                )
            }
        } else {
            // YOLOv5 or YOLOv8/11 rows-last: [1, anchors, attrs]
            val anchors = dim1
            val attrs = dim2

            for (i in 0 until anchors) {
                val row = output[0][i]
                if (attrs < 6) continue

                val customV5 = attrs == 9
                val customNoObj = attrs == 8

                val cx = row[0]
                val cy = row[1]
                val w = row[2]
                val h = row[3]

                var bestClass = 0
                var confidence = 0f
                var custom4 = false

                if (customNoObj) {
                    custom4 = true
                    for (c in 0 until 4) {
                        val s = row[4 + c]
                        if (s > confidence) {
                            confidence = s
                            bestClass = c
                        }
                    }
                } else {
                    val objectness = row[4]
                    val numClasses = attrs - 5
                    custom4 = customV5 || numClasses == 4

                    if (!custom4 && attrs >= 85) {
                        bestClass = 0
                        confidence = objectness * row[5]
                    } else {
                        var bestClassScore = 0f
                        for (c in 0 until numClasses) {
                            val s = row[5 + c]
                            if (s > bestClassScore) {
                                bestClassScore = s
                                bestClass = c
                            }
                        }
                        confidence = objectness * bestClassScore
                    }
                }

                if (confidence < confThreshold) continue

                addRawDetection(
                    rawResults, cx, cy, w, h, confidence, bestClass, custom4,
                    letterbox, originalWidth, originalHeight
                )
            }
        }

        return rawResults
    }

    private fun addRawDetection(
        out: MutableList<RawDetection>,
        rawCx: Float,
        rawCy: Float,
        rawW: Float,
        rawH: Float,
        confidence: Float,
        classId: Int,
        custom4: Boolean,
        letterbox: LetterboxResult,
        originalWidth: Int,
        originalHeight: Int
    ) {
        // Some exports return normalized coords 0..1, some return pixels 0..640.
        val scaleCoord = if (max(max(rawCx, rawCy), max(rawW, rawH)) <= 2f) inputSize.toFloat() else 1f

        val cx = rawCx * scaleCoord
        val cy = rawCy * scaleCoord
        val w = rawW * scaleCoord
        val h = rawH * scaleCoord

        var x1 = cx - w / 2f
        var y1 = cy - h / 2f
        var x2 = cx + w / 2f
        var y2 = cy + h / 2f

        // Undo letterbox.
        x1 = (x1 - letterbox.padX) / letterbox.scale
        y1 = (y1 - letterbox.padY) / letterbox.scale
        x2 = (x2 - letterbox.padX) / letterbox.scale
        y2 = (y2 - letterbox.padY) / letterbox.scale

        x1 = x1.coerceIn(0f, originalWidth.toFloat())
        y1 = y1.coerceIn(0f, originalHeight.toFloat())
        x2 = x2.coerceIn(0f, originalWidth.toFloat())
        y2 = y2.coerceIn(0f, originalHeight.toFloat())

        if (x2 <= x1 || y2 <= y1) return

        val label = if (custom4) {
            YoloDetector.standoffLabels.getOrElse(classId) { "class_$classId" }
        } else {
            YoloDetector.cocoLabels.getOrElse(classId) { "class_$classId" }
        }

        val isEnemy: Boolean? = if (custom4) {
            label.startsWith("Terrorist")
        } else {
            null
        }

        out.add(
            RawDetection(
                x1 = x1, y1 = y1, x2 = x2, y2 = y2,
                confidence = confidence,
                classId = classId,
                label = label,
                isEnemy = isEnemy
            )
        )
    }

    private data class RawDetection(
        val x1: Float,
        val y1: Float,
        val x2: Float,
        val y2: Float,
        val confidence: Float,
        val classId: Int,
        val label: String,
        val isEnemy: Boolean?
    )

    private data class LetterboxResult(
        val bitmap: Bitmap,
        val scale: Float,
        val padX: Float,
        val padY: Float
    )

    private fun letterboxBitmap(src: Bitmap, dstWidth: Int, dstHeight: Int): LetterboxResult {
        val srcWidth = src.width
        val srcHeight = src.height

        val scale = min(
            dstWidth.toFloat() / srcWidth.toFloat(),
            dstHeight.toFloat() / srcHeight.toFloat()
        )

        val newWidth = (srcWidth * scale).toInt()
        val newHeight = (srcHeight * scale).toInt()

        val padX = (dstWidth - newWidth) / 2f
        val padY = (dstHeight - newHeight) / 2f

        reusableLetterboxCanvas.drawColor(Color.rgb(114, 114, 114))
        reusableLetterboxRect.set(padX, padY, padX + newWidth, padY + newHeight)
        reusableLetterboxCanvas.drawBitmap(src, null, reusableLetterboxRect, reusableBitmapPaint)

        return LetterboxResult(reusableLetterboxBitmap, scale, padX, padY)
    }

    private fun bitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        val inputBuffer = reusableInput ?: ByteBuffer
            .allocateDirect(1 * inputSize * inputSize * 3 * 4)
            .order(ByteOrder.nativeOrder())
            .also { reusableInput = it }

        inputBuffer.rewind()
        bitmap.getPixels(reusablePixels, 0, inputSize, 0, 0, inputSize, inputSize)

        for (pixel in reusablePixels) {
            inputBuffer.putFloat(Color.red(pixel) / 255.0f)
            inputBuffer.putFloat(Color.green(pixel) / 255.0f)
            inputBuffer.putFloat(Color.blue(pixel) / 255.0f)
        }

        inputBuffer.rewind()
        return inputBuffer
    }

    private fun nms(detections: List<RawDetection>, threshold: Float): List<RawDetection> {
        val sorted = detections.sortedByDescending { it.confidence }.toMutableList()
        val selected = mutableListOf<RawDetection>()

        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            selected.add(best)

            val iterator = sorted.iterator()
            while (iterator.hasNext()) {
                val other = iterator.next()
                if (best.classId == other.classId && iou(best, other) > threshold) {
                    iterator.remove()
                }
            }
        }
        return selected
    }

    private fun iou(a: RawDetection, b: RawDetection): Float {
        val left = max(a.x1, b.x1)
        val top = max(a.y1, b.y1)
        val right = min(a.x2, b.x2)
        val bottom = min(a.y2, b.y2)

        val intersectionWidth = max(0f, right - left)
        val intersectionHeight = max(0f, bottom - top)
        val intersectionArea = intersectionWidth * intersectionHeight

        val areaA = max(0f, a.x2 - a.x1) * max(0f, a.y2 - a.y1)
        val areaB = max(0f, b.x2 - b.x1) * max(0f, b.y2 - b.y1)
        val union = areaA + areaB - intersectionArea

        return if (union <= 0f) 0f else intersectionArea / union
    }

    /**
     * Fallback/debug для старой логики определения команды по нижней HUD-полоске.
     * Текущая зона проверки: X 37.0% - 42.5%, Y 95.9% - 97.0%.
     */
    fun getTeamByHealthBar(bitmap: Bitmap): String {
        val info = getTeamDebugInfo(bitmap)
        return info.team
    }

    fun getTeamDebugText(bitmap: Bitmap): String {
        val info = getTeamDebugInfo(bitmap)
        return "HUD ${info.team}  R:${info.r.toInt()} G:${info.g.toInt()} B:${info.b.toInt()}  " +
                "B-R:${(info.b - info.r).toInt()}  ROI 37-42.5% / 95.9-97.0%"
    }

    private data class TeamDebugInfo(
        val team: String,
        val r: Float,
        val g: Float,
        val b: Float
    )

    private fun getTeamDebugInfo(bitmap: Bitmap): TeamDebugInfo {
        val width = bitmap.width
        val height = bitmap.height

        val left = (width * 0.37f).toInt().coerceIn(0, width - 1)
        val right = (width * 0.425f).toInt().coerceIn(left + 1, width)
        val top = (height * 0.959f).toInt().coerceIn(0, height - 1)
        val bottom = (height * 0.970f).toInt().coerceIn(top + 1, height)

        val roiWidth = right - left
        val roiHeight = bottom - top
        if (roiWidth <= 0 || roiHeight <= 0) {
            return TeamDebugInfo("enemy", 0f, 0f, 0f)
        }

        val roi = Bitmap.createBitmap(bitmap, left, top, roiWidth, roiHeight)
        val avgColor = getAverageColor(roi)
        roi.recycle()

        val team = if (avgColor.b > avgColor.r + 25f) "teammate" else "enemy"
        return TeamDebugInfo(team, avgColor.r, avgColor.g, avgColor.b)
    }

    private data class AverageColor(val r: Float, val g: Float, val b: Float)

    private fun getAverageColor(bitmap: Bitmap): AverageColor {
        var r = 0L
        var g = 0L
        var b = 0L

        val pixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)

        for (pixel in pixels) {
            r += Color.red(pixel).toLong()
            g += Color.green(pixel).toLong()
            b += Color.blue(pixel).toLong()
        }

        val count = pixels.size.coerceAtLeast(1).toFloat()
        return AverageColor(r / count, g / count, b / count)
    }

    fun close() {
        interpreter?.close()
        interpreter = null
        try { nnApiDelegate?.close() } catch (_: Exception) {}
        nnApiDelegate = null
        reusableLetterboxBitmap.recycle()
    }
}
