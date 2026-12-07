package com.standoffcv.detection

import java.nio.ByteBuffer

/**
 * Кадр экрана из MediaProjection.
 *
 * Это ровно тот буфер, который отдаёт ImageReader: прямой ByteBuffer с
 * RGBA_8888 и геометрия буфера (rowStride может быть больше width * 4 из-за
 * выравнивания, pixelStride обычно 4).
 *
 * Ни Bitmap, ни копий — нативное ядро читает пиксели прямо отсюда.
 */
data class FrameBuffer(
    val data: ByteBuffer,
    val width: Int,
    val height: Int,
    val rowStride: Int,
    val pixelStride: Int
)
