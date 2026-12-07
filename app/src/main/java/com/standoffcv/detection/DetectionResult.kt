package com.standoffcv.detection

data class DetectionResult(
    val x1Percent: Float,
    val y1Percent: Float,
    val x2Percent: Float,
    val y2Percent: Float,
    val label: String,
    val confidence: Float,
    val isEnemy: Boolean
)