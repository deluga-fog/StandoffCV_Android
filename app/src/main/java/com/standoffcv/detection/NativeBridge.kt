package com.standoffcv.detection

import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Мост к нативному ядру (C++/NDK, libstandoffcv.so).
 *
 * Нативная часть делает весь кадр целиком: letterbox → RGB float32 → инференс →
 * разбор выхода → NMS → сэмплирование HUD. В Java возвращаются только числа,
 * поэтому на кадр не остаётся ни одного объекта и ни одной лишней копии.
 *
 * Формат результатов (FloatBuffer, [x1, y1, x2, y2, confidence, classId, flags]):
 *   x1..y2 — доли кадра (0..1), confidence — уверенность, classId — класс модели,
 *   flags — бит 0: «враг» (только для кастомной 4-классовой модели),
 *           бит 1: модель кастомная (T/CT/T-Head/CT-Head).
 *
 * Формат меты (FloatBuffer, 8 float): hudR, hudG, hudB, preMs, infMs, postMs, totalMs, team.
 */
object NativeBridge {

    private const val TAG = "NativeBridge"

    /** NNAPI: только реальный ускоритель, без CPU-fallback внутри NNAPI. */
    const val BACKEND_NNAPI_ACCEL = 0

    /** NNAPI: совместимый режим, Android сам решает, чем считать. */
    const val BACKEND_NNAPI_COMPAT = 1

    /** Обычные CPU-ядра TFLite. */
    const val BACKEND_CPU = 2

    /** XNNPACK — самый быстрый CPU-путь (быстрее голых ядер TFLite в разы). */
    const val BACKEND_XNNPACK = 3

    /** Сколько детекций максимум отдаём за кадр. */
    const val MAX_DETECTIONS = 64

    /** Сколько float на одну детекцию. */
    const val FLOATS_PER_DETECTION = 7

    /** Сколько float в мете. */
    const val META_FLOATS = 8

    /** Бит «враг». */
    const val FLAG_ENEMY = 1

    /** Бит «кастомная 4-классовая модель». */
    const val FLAG_CUSTOM = 2

    /** Загрузилась ли нативная библиотека. */
    val isAvailable: Boolean = try {
        System.loadLibrary("standoffcv")
        true
    } catch (e: UnsatisfiedLinkError) {
        Log.e(TAG, "Не удалось загрузить libstandoffcv.so — работаем на Kotlin-реализации", e)
        false
    }

    // Буферы переиспользуются между кадрами: аллокаций на кадр нет.
    internal val resultsBuffer: FloatBuffer = ByteBuffer
        .allocateDirect(MAX_DETECTIONS * FLOATS_PER_DETECTION * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()

    internal val metaBuffer: FloatBuffer = ByteBuffer
        .allocateDirect(META_FLOATS * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()

    /**
     * Прогоняет кадр через нативное ядро. Синхронизировано, потому что буферы
     * результатов общие на весь процесс.
     */
    /**
     * Замер чистого инференса на текущем бэкенде.
     *
     * @return `[avg, min, max]` в миллисекундах или `null`, если замер не удался.
     */
    @Synchronized
    internal fun benchmark(handle: Long, iterations: Int = 15): FloatArray? {
        if (handle == 0L) return null
        return nativeBenchmark(handle, iterations)
    }

    @Synchronized
    internal fun detect(
        handle: Long,
        frame: FrameBuffer,
        confThreshold: Float,
        nmsThreshold: Float
    ): Int = nativeDetect(
        handle,
        frame.data,
        frame.width,
        frame.height,
        frame.rowStride,
        frame.pixelStride,
        confThreshold,
        nmsThreshold,
        resultsBuffer,
        metaBuffer
    )

    @JvmStatic
    external fun nativeCreate(
        modelPath: String,
        backend: Int,
        numThreads: Int,
        cacheDir: String,
        modelToken: String,
        inputSize: Int
    ): Long

    @JvmStatic
    external fun nativeOutputShape(handle: Long): IntArray

    @JvmStatic
    external fun nativeBackendName(handle: Long): String

    @JvmStatic
    external fun nativeDetect(
        handle: Long,
        src: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int,
        confThreshold: Float,
        nmsThreshold: Float,
        results: FloatBuffer,
        meta: FloatBuffer
    ): Int

    @JvmStatic
    external fun nativeBenchmark(handle: Long, iterations: Int): FloatArray?

    @JvmStatic
    external fun nativeRelease(handle: Long)

    @JvmStatic
    external fun nativeLastError(): String

    @JvmStatic
    external fun nativeVersion(): String
}
