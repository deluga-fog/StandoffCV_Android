package com.standoffcv.overlay

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.util.DisplayMetrics
import android.util.Log
import android.view.WindowManager
import android.widget.Toast
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import com.standoffcv.MainActivity
import com.standoffcv.R
import com.standoffcv.detection.FrameBuffer
import com.standoffcv.detection.YoloDetector
import com.standoffcv.monitor.ThermalMonitor
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min

/**
 * Сервис оверлея: захват экрана через MediaProjection + детекция YOLO.
 *
 * Кадр обрабатывается прямо в буфере ImageReader — он уходит в нативное ядро
 * без превращения в Bitmap. Поэтому шаг "cap" (копирование кадра) исчез как
 * класс: раньше он стоил 8-15 мс и копировал ~10 МБ на кадр.
 */
class OverlayService : Service() {

    companion object {
        private const val TAG = "OverlayService"
        private const val NOTIFICATION_ID = 101
        private const val CHANNEL_ID = "standoffcv_overlay"
        private const val DEFAULT_CAPTURE_INTERVAL_MS = 0L // Максимальная скорость: каждый доступный кадр.
    }

    private var windowManager: WindowManager? = null
    private var overlayView: OverlayView? = null

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null

    private var yoloDetector: YoloDetector? = null
    private val thermalMonitor = ThermalMonitor()

    private var workerThread: HandlerThread? = null
    private var workerHandler: Handler? = null
    private val isProcessing = AtomicBoolean(false)
    private var lastProcessTime = 0L
    private var captureIntervalMs = DEFAULT_CAPTURE_INTERVAL_MS

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            Log.d(TAG, "MediaProjection stopped")
            stopSelf()
        }
    }

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ServiceCompat.startForeground(
                this,
                NOTIFICATION_ID,
                buildNotification(),
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
            )
        } else {
            startForeground(NOTIFICATION_ID, buildNotification())
        }

        workerThread = HandlerThread("StandoffCV-Detector").apply { start() }
        workerHandler = Handler(workerThread!!.looper)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val resultCode = intent?.getIntExtra("resultCode", 0) ?: 0
        val data = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent?.getParcelableExtra("data", Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent?.getParcelableExtra<Intent>("data")
        }

        if (data == null || resultCode == 0) {
            Toast.makeText(this, "Нет разрешения на захват экрана", Toast.LENGTH_LONG).show()
            stopSelf()
            return START_NOT_STICKY
        }

        try {
            setupOverlay()
            setupDetector()
            setupMediaProjection(resultCode, data)
            Toast.makeText(this, "Оверлей и YOLO запущены", Toast.LENGTH_SHORT).show()
        } catch (e: Exception) {
            Log.e(TAG, "Start error", e)
            Toast.makeText(this, "Ошибка запуска: ${e.message}", Toast.LENGTH_LONG).show()
            stopSelf()
        }

        return START_STICKY
    }

    private fun setupOverlay() {
        if (overlayView != null) return

        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        overlayView = OverlayView(this)

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
            } else {
                @Suppress("DEPRECATION")
                WindowManager.LayoutParams.TYPE_PHONE
            },
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                    WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                    WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                    WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT
        )

        windowManager?.addView(overlayView, params)
    }

    private fun setupDetector() {
        if (yoloDetector != null) return

        val prefs = getSharedPreferences("StandoffCV", MODE_PRIVATE)
        // TFLite-модели и скомпилированная QNN-модель выбираются отдельно.
        val savedModelName = prefs.getString("selected_model", "yolo11n_int8.tflite") ?: "yolo11n_int8.tflite"
        val modelName = when (savedModelName) {
            "yolo11n_int8.tflite", "yolo11s_int8.tflite", "best_qnn.onnx" -> savedModelName
            else -> {
                prefs.edit().putString("selected_model", "yolo11n_int8.tflite").apply()
                "yolo11n_int8.tflite"
            }
        }
        captureIntervalMs = prefs.getLong("capture_interval_ms", DEFAULT_CAPTURE_INTERVAL_MS)
            .coerceIn(0L, 1000L)
        Log.d(TAG, "YOLO capture interval: ${captureIntervalMs}ms")

        yoloDetector = YoloDetector(
            context = this,
            modelName = modelName,
            confThreshold = prefs.getFloat("conf_threshold", 0.20f),
            nmsThreshold = prefs.getFloat("nms_threshold", 0.45f)
        )
    }

    private fun setupMediaProjection(resultCode: Int, data: Intent) {
        val manager = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        mediaProjection = manager.getMediaProjection(resultCode, data)
        mediaProjection?.registerCallback(projectionCallback, workerHandler)

        // ВАЖНО: нельзя брать resources.displayMetrics.
        // В игре экран горизонтальный, а resources у сервиса часто остаётся portrait.
        // Из-за этого детекция шла по портретному буферу, а рамки рисовались на landscape-экране.
        val screen = getCurrentScreenConfig()
        val width = screen.width
        val height = screen.height
        val density = screen.densityDpi

        Log.d(TAG, "Screen capture size: ${width}x${height}, density=$density")

        imageReader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2)
        imageReader?.setOnImageAvailableListener({ reader ->
            val now = System.currentTimeMillis()
            // 0ms = пытаться обрабатывать каждый новый кадр.
            // Если нейросеть ещё занята, isProcessing ниже всё равно пропустит лишние кадры.
            if (captureIntervalMs > 0L && now - lastProcessTime < captureIntervalMs) {
                reader.acquireLatestImage()?.close()
                return@setOnImageAvailableListener
            }
            lastProcessTime = now

            if (!isProcessing.compareAndSet(false, true)) {
                reader.acquireLatestImage()?.close()
                return@setOnImageAvailableListener
            }

            val image = reader.acquireLatestImage()
            if (image == null) {
                isProcessing.set(false)
                return@setOnImageAvailableListener
            }

            // Всё дальше — в этом же потоке (worker HandlerThread).
            // Раньше кадр ещё и перекладывался в Bitmap, а потом уезжал
            // в worker через post() — это лишний ход и лишние копии.
            try {
                val detector = yoloDetector
                if (detector == null) {
                    return@setOnImageAvailableListener
                }

                val plane = image.planes[0]
                val frame = FrameBuffer(
                    data = plane.buffer,
                    width = image.width,
                    height = image.height,
                    rowStride = plane.rowStride,
                    pixelStride = plane.pixelStride
                )

                val detections = detector.detectFrame(frame)
                val teamStatus = detector.getTeamDebugText()
                val performanceText = "${detector.getLastPerformanceText()}  det:${detections.size}"
                val thermalText = thermalMonitor.getStatusText()

                overlayView?.post {
                    overlayView?.updateDetections(detections, teamStatus, performanceText, thermalText)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Detection error", e)
            } finally {
                try { image.close() } catch (_: Exception) {}
                isProcessing.set(false)
            }
        }, workerHandler)

        virtualDisplay = mediaProjection?.createVirtualDisplay(
            "StandoffCVScreenCapture",
            width,
            height,
            density,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader?.surface,
            null,
            workerHandler
        )
    }

    private data class ScreenConfig(
        val width: Int,
        val height: Int,
        val densityDpi: Int
    )

    private fun getCurrentScreenConfig(): ScreenConfig {
        val wm = getSystemService(WINDOW_SERVICE) as WindowManager
        val density = resources.displayMetrics.densityDpi

        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = wm.currentWindowMetrics.bounds
            val rawWidth = bounds.width().coerceAtLeast(1)
            val rawHeight = bounds.height().coerceAtLeast(1)
            // Приложение теперь может быть вертикальным, но игра — горизонтальная.
            // Для Standoff принудительно используем landscape-размер захвата.
            ScreenConfig(
                width = max(rawWidth, rawHeight),
                height = min(rawWidth, rawHeight),
                densityDpi = density
            )
        } else {
            @Suppress("DEPRECATION")
            val display = wm.defaultDisplay
            val metrics = DisplayMetrics()
            @Suppress("DEPRECATION")
            display.getRealMetrics(metrics)
            val rawWidth = metrics.widthPixels.coerceAtLeast(1)
            val rawHeight = metrics.heightPixels.coerceAtLeast(1)
            // Приложение может быть portrait, но игра — landscape.
            ScreenConfig(
                width = max(rawWidth, rawHeight),
                height = min(rawWidth, rawHeight),
                densityDpi = metrics.densityDpi
            )
        }
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "StandoffCV Overlay",
                NotificationManager.IMPORTANCE_LOW
            )
            val manager = getSystemService(NotificationManager::class.java)
            manager.createNotificationChannel(channel)
        }
    }

    private fun buildNotification(): Notification {
        val pendingIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle("StandoffCV работает")
            .setContentText("Идёт захват экрана и детекция YOLO")
            .setContentIntent(pendingIntent)
            .setOngoing(true)
            .build()
    }

    override fun onDestroy() {
        super.onDestroy()
        try { overlayView?.let { windowManager?.removeView(it) } } catch (_: Exception) {}
        overlayView = null

        try { virtualDisplay?.release() } catch (_: Exception) {}
        virtualDisplay = null

        try { imageReader?.close() } catch (_: Exception) {}
        imageReader = null

        try { mediaProjection?.unregisterCallback(projectionCallback) } catch (_: Exception) {}
        try { mediaProjection?.stop() } catch (_: Exception) {}
        mediaProjection = null

        try { yoloDetector?.close() } catch (_: Exception) {}
        yoloDetector = null

        thermalMonitor.shutdown()

        workerThread?.quitSafely()
        workerThread = null
        workerHandler = null
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
