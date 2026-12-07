package com.standoffcv

import android.content.Context
import android.os.Bundle
import android.widget.Button
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity

class SettingsActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_settings)

        val prefs = getSharedPreferences("StandoffCV", Context.MODE_PRIVATE)

        setupModelSettings(prefs)
        setupBackendSettings(prefs)
        setupCaptureIntervalSettings(prefs)
        setupBenchmark()
        setupQnnBenchmark()
    }

    private fun setupModelSettings(prefs: android.content.SharedPreferences) {
        val radioGroup: RadioGroup = findViewById(R.id.radio_group_models)

        // TFLite-модели и QNN EPContext ONNX выбираются раздельно.
        val savedModel = prefs.getString("selected_model", "yolo11n_int8.tflite")
        when (savedModel) {
            "yolo11n_int8.tflite" -> findViewById<RadioButton>(R.id.radio_n).isChecked = true
            "yolo11s_int8.tflite" -> findViewById<RadioButton>(R.id.radio_s).isChecked = true
            "best_qnn.onnx" -> findViewById<RadioButton>(R.id.radio_m).isChecked = true
            else -> {
                // Миграция со старых версий, где могли быть yolov5n/so2_detector_v2.
                prefs.edit().putString("selected_model", "yolo11n_int8.tflite").apply()
                findViewById<RadioButton>(R.id.radio_n).isChecked = true
            }
        }

        radioGroup.setOnCheckedChangeListener { _, checkedId ->
            val modelName = when (checkedId) {
                R.id.radio_n -> "yolo11n_int8.tflite"
                R.id.radio_s -> "yolo11s_int8.tflite"
                // Резерв под будущие модели. Пока используем быструю n-версию.
                R.id.radio_m -> "best_qnn.onnx"
                R.id.radio_l -> "yolo11s_int8.tflite"
                R.id.radio_x -> "yolo11s_int8.tflite"
                else -> "yolo11n_int8.tflite"
            }

            prefs.edit().putString("selected_model", modelName).apply()
        }
    }

    private fun setupBackendSettings(prefs: android.content.SharedPreferences) {
        val radioGroup: RadioGroup = findViewById(R.id.radio_group_backend)
        val savedMode = prefs.getString(
            "backend_mode",
            if (prefs.getBoolean("use_nnapi", true)) "nnapi_accel" else "cpu"
        ) ?: "nnapi_accel"

        when (savedMode) {
            "nnapi_accel" -> findViewById<RadioButton>(R.id.radio_backend_nnapi_accel).isChecked = true
            "nnapi_compat" -> findViewById<RadioButton>(R.id.radio_backend_nnapi).isChecked = true
            "cpu" -> findViewById<RadioButton>(R.id.radio_backend_cpu).isChecked = true
            "xnnpack" -> findViewById<RadioButton>(R.id.radio_backend_xnnpack).isChecked = true
            else -> findViewById<RadioButton>(R.id.radio_backend_nnapi_accel).isChecked = true
        }

        radioGroup.setOnCheckedChangeListener { _, checkedId ->
            val mode = when (checkedId) {
                R.id.radio_backend_nnapi_accel -> "nnapi_accel" // просим реальный ускоритель, без NNAPI CPU fallback
                R.id.radio_backend_nnapi -> "nnapi_compat"       // совместимый NNAPI, fallback внутри NNAPI разрешён
                R.id.radio_backend_cpu -> "cpu"                 // обычные CPU-ядра TFLite
                R.id.radio_backend_xnnpack -> "xnnpack"         // XNNPACK: самый быстрый CPU-путь
                else -> "nnapi_accel"
            }
            prefs.edit()
                .putString("backend_mode", mode)
                .putBoolean("use_nnapi", mode != "cpu" && mode != "xnnpack") // backward compatibility
                .apply()
        }
    }

    private fun setupCaptureIntervalSettings(prefs: android.content.SharedPreferences) {
        val radioGroup: RadioGroup = findViewById(R.id.radio_group_interval)
        val savedInterval = prefs.getLong("capture_interval_ms", 0L)

        val selectedId = when (savedInterval) {
            0L -> R.id.radio_interval_0
            16L -> R.id.radio_interval_16
            33L -> R.id.radio_interval_33
            50L -> R.id.radio_interval_50
            100L -> R.id.radio_interval_100
            180L -> R.id.radio_interval_180
            250L -> R.id.radio_interval_250
            else -> R.id.radio_interval_0
        }
        findViewById<RadioButton>(selectedId).isChecked = true

        radioGroup.setOnCheckedChangeListener { _, checkedId ->
            val interval = when (checkedId) {
                R.id.radio_interval_0 -> 0L      // каждый доступный кадр, если ИИ успевает
                R.id.radio_interval_16 -> 16L    // примерно 60 FPS
                R.id.radio_interval_33 -> 33L    // примерно 30 FPS
                R.id.radio_interval_50 -> 50L    // примерно 20 FPS
                R.id.radio_interval_100 -> 100L  // примерно 10 FPS
                R.id.radio_interval_180 -> 180L  // примерно 5-6 FPS
                R.id.radio_interval_250 -> 250L  // примерно 4 FPS
                else -> 33L
            }

            prefs.edit().putLong("capture_interval_ms", interval).apply()
        }
    }

    // ------------------------------------------------------------------
    // Тест бэкендов: прогоняет модель по очереди на всех ускорителях
    // и показывает время чистого инференса. Главный вопрос, на который
    // это отвечает: «модель реально ушла на NPU или нет?»
    // ------------------------------------------------------------------

    private fun setupBenchmark() {
        val button: Button = findViewById(R.id.btn_benchmark)
        val status: TextView = findViewById(R.id.text_benchmark_status)

        button.setOnClickListener {
            button.isEnabled = false
            status.text = "Замеряю… это займёт несколько секунд"

            // Этот прогон оставлен отдельным тестом старых TFLite-бэкендов.
            // QNN EPContext проверяется собственной кнопкой ниже.
            Thread {
                val report = buildBenchmarkReport("yolo11n_int8.tflite")
                runOnUiThread {
                    button.isEnabled = true
                    status.text = ""
                    AlertDialog.Builder(this)
                        .setTitle("Тест бэкендов")
                        .setMessage(report)
                        .setPositiveButton("OK", null)
                        .show()
                }
            }.start()
        }
    }

    private fun setupQnnBenchmark() {
        val button: Button = findViewById(R.id.btn_benchmark_qnn)
        val status: TextView = findViewById(R.id.text_qnn_benchmark_status)
        button.setOnClickListener {
            button.isEnabled = false
            status.text = "Проверяю QNN HTP / EPContext…"
            Thread {
                val report = buildQnnBenchmarkReport()
                runOnUiThread {
                    button.isEnabled = true
                    status.text = ""
                    AlertDialog.Builder(this)
                        .setTitle("Отдельный тест QNN HTP")
                        .setMessage(report)
                        .setPositiveButton("OK", null)
                        .show()
                }
            }.start()
        }
    }

    private fun buildQnnBenchmarkReport(): String {
        return try {
            val detector = com.standoffcv.detection.YoloDetector(this, modelName = "best_qnn.onnx")
            try {
                if (!detector.getBackendName().startsWith("QNN-HTP/")) {
                    "QNN-сессия не создана.\n${detector.getLastPerformanceText()}\n\n" +
                        "CPU fallback отключён; тест не переключается на TFLite или CPU."
                } else {
                    val times = detector.benchmarkInference(15)
                    if (times == null) {
                        "QNN HTP benchmark завершился ошибкой.\n${detector.getLastPerformanceText()}"
                    } else {
                        String.format(
                            java.util.Locale.US,
                            "Модель: best_qnn.onnx\nБэкенд: %s\nСреднее: %.1f мс\nМинимум: %.1f мс\nМаксимум: %.1f мс\n\n" +
                                "Это отдельный QNN HTP тест. CPU EP fallback отключён.",
                            detector.getBackendName(), times[0], times[1], times[2]
                        )
                    }
                }
            } finally {
                detector.close()
            }
        } catch (e: Throwable) {
            "Ошибка QNN теста: ${e.javaClass.simpleName}: ${e.message}"
        }
    }

    private fun buildBenchmarkReport(modelName: String): String {
        val modes = listOf(
            "xnnpack" to "XNNPACK (CPU)",
            "nnapi_accel" to "NNAPI ACCEL",
            "nnapi_compat" to "NNAPI COMPAT",
            "cpu" to "CPU (без XNNPACK)"
        )

        val times = LinkedHashMap<String, Float>()
        val sb = StringBuilder()

        for ((mode, label) in modes) {
            var detector: com.standoffcv.detection.YoloDetector? = null
            try {
                detector = com.standoffcv.detection.YoloDetector(
                    this, modelName = modelName, backendOverride = mode
                )
                if (!detector.isNative()) {
                    sb.append("$label: нативный путь недоступен (Kotlin-фолбэк)\n")
                    continue
                }
                val result = detector.benchmarkInference(15)
                if (result == null) {
                    sb.append("$label: ошибка замера\n")
                    continue
                }
                times[mode] = result[0]
                sb.append(
                    String.format(
                        "%-18s %5.1f мс   (min %.1f / max %.1f)\n",
                        label, result[0], result[1], result[2]
                    )
                )
            } catch (e: Throwable) {
                sb.append("$label: ${e.javaClass.simpleName}: ${e.message}\n")
            } finally {
                detector?.close()
            }
        }

        sb.append("\n— Что это значит —\n")

        val xnn = times["xnnpack"]
        val nnapi = times["nnapi_accel"]

        if (xnn != null && nnapi != null) {
            if (nnapi <= xnn * 0.85f) {
                val gain = (1f - nnapi / xnn) * 100f
                sb.append(
                    "NNAPI быстрее XNNPACK на ${gain.toInt()}% — часть графа " +
                            "действительно ушла на ускоритель.\n"
                )
            } else if (nnapi < xnn) {
                sb.append(
                    "NNAPI чуть быстрее XNNPACK (в пределах шума) — ускоритель " +
                            "почти не задействован.\n"
                )
            } else {
                sb.append(
                    "NNAPI не быстрее XNNPACK — NPU не задействован.\n" +
                            "Так и должно быть: модель в assets — weight-only (int8-веса, " +
                            "float32 активации), драйвер NNAPI такие свёртки не берёт.\n"
                )
            }
        } else if (xnn == null && nnapi == null) {
            sb.append("Не удалось замерить ни один режим.\n")
        }

        sb.append(
            "\nЭто заключение относится только к TFLite/NNAPI тесту. " +
                    "QNN HTP проверяется отдельной кнопкой для best_qnn.onnx."
        )
        return sb.toString()
    }
}
