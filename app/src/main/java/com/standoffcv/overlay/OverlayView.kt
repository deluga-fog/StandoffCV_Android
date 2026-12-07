package com.standoffcv.overlay

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.View
import com.standoffcv.detection.DetectionResult

/**
 * Оверлей с рамками детекций и диагностикой.
 *
 * Подписи и их ширина считаются один раз на кадр (в updateDetections),
 * а не заново на каждый вызов onDraw — onDraw может вызываться несколько
 * раз на кадр (инвалидация, layout, анимация системы).
 */
class OverlayView(context: Context) : View(context) {

    private class RenderItem(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float,
        val label: String,
        val labelWidth: Float,
        val color: Int
    )

    private val boxPaint = Paint().apply {
        strokeWidth = 5f
        style = Paint.Style.STROKE
        isAntiAlias = true
    }

    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 34f
        style = Paint.Style.FILL
        isAntiAlias = true
        setShadowLayer(4f, 2f, 2f, Color.BLACK)
    }

    private val statusPaint = Paint().apply {
        color = Color.WHITE
        textSize = 32f
        style = Paint.Style.FILL
        isAntiAlias = true
        setShadowLayer(4f, 2f, 2f, Color.BLACK)
    }

    private val bgPaint = Paint().apply {
        color = Color.argb(165, 0, 0, 0)
        style = Paint.Style.FILL
    }

    private val hudRoiPaint = Paint().apply {
        color = Color.YELLOW
        strokeWidth = 3f
        style = Paint.Style.STROKE
        isAntiAlias = true
    }

    private var renderItems: List<RenderItem> = emptyList()
    private var teamStatusText: String = "HUD team: --"
    private var performanceText: String = "AI --"
    private var thermalText: String = "TMP --"

    private var teamStatusWidth = 0f
    private var performanceWidth = 0f
    private var thermalWidth = 0f

    fun updateDetections(
        newDetections: List<DetectionResult>,
        newTeamStatusText: String = teamStatusText,
        newPerformanceText: String = performanceText,
        newThermalText: String = thermalText
    ) {
        teamStatusText = newTeamStatusText
        performanceText = newPerformanceText
        thermalText = newThermalText

        teamStatusWidth = statusPaint.measureText(teamStatusText)
        performanceWidth = statusPaint.measureText(performanceText)
        thermalWidth = statusPaint.measureText(thermalText)

        // DetectionResult хранит координаты в долях 0.0..1.0, НЕ в процентах 0..100.
        renderItems = newDetections.map { det ->
            val label = "${det.label} ${(det.confidence * 100f).toInt()}%"
            RenderItem(
                left = det.x1Percent.coerceIn(0f, 1f),
                top = det.y1Percent.coerceIn(0f, 1f),
                right = det.x2Percent.coerceIn(0f, 1f),
                bottom = det.y2Percent.coerceIn(0f, 1f),
                label = label,
                labelWidth = textPaint.measureText(label),
                color = if (det.isEnemy) Color.RED else Color.BLUE
            )
        }

        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        drawTeamStatus(canvas)
        drawPerformanceStatus(canvas)
        drawThermalStatus(canvas)
        drawHudRoiDebug(canvas)

        val viewWidth = width.toFloat()
        val viewHeight = height.toFloat()

        for (item in renderItems) {
            val left = item.left * viewWidth
            val top = item.top * viewHeight
            val right = item.right * viewWidth
            val bottom = item.bottom * viewHeight

            boxPaint.color = item.color
            canvas.drawRect(left, top, right, bottom, boxPaint)

            val textY = (top - 12f).coerceAtLeast(36f)
            canvas.drawRect(left, textY - 34f, left + item.labelWidth + 16f, textY + 8f, bgPaint)
            canvas.drawText(item.label, left + 8f, textY, textPaint)
        }
    }

    private fun drawTeamStatus(canvas: Canvas) {
        val x = 14f
        val y = 38f

        bgPaint.color = Color.argb(175, 0, 0, 0)
        canvas.drawRect(6f, 6f, x + teamStatusWidth + 14f, y + 14f, bgPaint)

        statusPaint.color = when {
            teamStatusText.contains("teammate", ignoreCase = true) -> Color.rgb(80, 170, 255)
            teamStatusText.contains("enemy", ignoreCase = true) -> Color.rgb(255, 80, 80)
            else -> Color.WHITE
        }
        canvas.drawText(teamStatusText, x, y, statusPaint)
    }

    private fun drawPerformanceStatus(canvas: Canvas) {
        val x = 14f
        val y = 76f

        bgPaint.color = Color.argb(175, 0, 0, 0)
        canvas.drawRect(6f, 44f, x + performanceWidth + 14f, y + 14f, bgPaint)

        statusPaint.color = Color.rgb(120, 255, 180)
        canvas.drawText(performanceText, x, y, statusPaint)
    }

    private fun drawThermalStatus(canvas: Canvas) {
        val x = 14f
        val y = 114f

        bgPaint.color = Color.argb(175, 0, 0, 0)
        canvas.drawRect(6f, 82f, x + thermalWidth + 14f, y + 14f, bgPaint)

        statusPaint.color = Color.rgb(255, 210, 120)
        canvas.drawText(thermalText, x, y, statusPaint)
    }

    private fun drawHudRoiDebug(canvas: Canvas) {
        // Показывает, какую зону снизу экрана приложение проверяет как HUD-полоску команды.
        // Если прямоугольник не попадает на нужную полоску — надо будет подправить проценты.
        val left = width * 0.37f
        val right = width * 0.425f
        val top = height * 0.959f
        val bottom = height * 0.970f
        canvas.drawRect(left, top, right, bottom, hudRoiPaint)
    }
}
