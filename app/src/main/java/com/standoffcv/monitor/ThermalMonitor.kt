package com.standoffcv.monitor

import android.util.Log
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.max

/**
 * Reads Android/Linux thermal zones from /sys/class/thermal.
 *
 * OnePlus 15 / OP611FL1 observed thermal names:
 * - CPU: cpu-*, cpullc-*
 * - NPU/DSP/AI fabric candidates: qmx-*, nsphvx-*, nsphmx-*
 * - GPU: gpuss-*
 * - device/body: sys-therm-*, shell_*, board_temp, battery
 *
 * Important: thermal zone names are vendor-specific. Values are read only if Android allows it.
 *
 * Чтение файлов ушло в отдельный поток: раньше getStatusText() дёргалась из
 * потока детекции и блокировала конвейер на несколько миллисекунд раз в секунду.
 */
class ThermalMonitor {

    private data class Zone(
        val type: String,
        val tempC: Float
    )

    @Volatile
    private var cachedText: String = "TMP loading..."

    private val executor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "StandoffCV-Thermal").apply {
            isDaemon = true
            priority = Thread.MIN_PRIORITY
        }
    }

    init {
        executor.execute {
            while (!Thread.currentThread().isInterrupted) {
                try {
                    refresh()
                } catch (e: Exception) {
                    Log.w("ThermalMonitor", "Не удалось прочитать thermal zones", e)
                }
                try {
                    Thread.sleep(1000L)
                } catch (e: InterruptedException) {
                    Thread.currentThread().interrupt()
                    break
                }
            }
        }
    }

    /** Кэшированное значение — без файлового ввода-вывода, можно звать из любого потока. */
    fun getStatusText(): String = cachedText

    /** Синхронное чтение — только для отладочных экранов, не из конвейера детекции. */
    fun getRawZonesText(maxZones: Int = 12): String {
        val zones = readThermalZones()
            .sortedByDescending { it.tempC }
            .take(maxZones)
        if (zones.isEmpty()) return "No thermal zones"
        return zones.joinToString("\n") { "${it.type}: ${fmt(it.tempC)}" }
    }

    fun shutdown() {
        executor.shutdownNow()
    }

    private fun refresh() {
        val zones = readThermalZones()
        if (zones.isEmpty()) {
            cachedText = "TMP unavailable"
            return
        }

        val cpu = pickMax(zones) { type -> isCpuZone(type) }
        val npu = pickMax(zones) { type -> isNpuDspZone(type) }
        val gpu = pickMax(zones) { type -> isGpuZone(type) }
        val body = pickMax(zones) { type -> isBodyZone(type) }

        cachedText = buildString {
            append("TMP")
            append(" CPU:").append(fmt(cpu))
            append(" NPU/DSP:").append(fmt(npu))
            append(" GPU:").append(fmt(gpu))
            append(" BODY:").append(fmt(body))
        }
    }

    private fun isCpuZone(type: String): Boolean {
        return type.contains("cpu") ||
                type.contains("cpullc") ||
                type.contains("cluster") ||
                type.contains("little") ||
                type.contains("big") ||
                type.contains("gold") ||
                type.contains("silver") ||
                type.contains("prime")
    }

    private fun isNpuDspZone(type: String): Boolean {
        return type.contains("npu") ||
                type.contains("ai") ||
                type.contains("aip") ||
                type.contains("htp") ||
                type.contains("hexagon") ||
                type.contains("dsp") ||
                type.contains("cdsp") ||
                type.contains("adsp") ||
                type.contains("q6") ||
                type.contains("nn") ||
                // OnePlus 15 / Snapdragon thermal names seen from your dump:
                // qmx = Qualcomm matrix/interconnect/AI fabric candidate
                // nsphvx/nsphmx = neural/signal/Hexagon-vector/matrix candidates
                type.contains("qmx") ||
                type.contains("nsphvx") ||
                type.contains("nsphmx")
    }

    private fun isGpuZone(type: String): Boolean {
        return type.contains("gpu") ||
                type.contains("gpuss") ||
                type.contains("adreno")
    }

    private fun isBodyZone(type: String): Boolean {
        return type.contains("sys-therm") ||
                type.contains("shell") ||
                type.contains("board") ||
                type.contains("battery") ||
                type.contains("pmh") ||
                type.contains("pmr") ||
                type.contains("pmic") ||
                type.contains("skin")
    }

    private fun readThermalZones(): List<Zone> {
        val root = File("/sys/class/thermal")
        val dirs = root.listFiles { file -> file.isDirectory && file.name.startsWith("thermal_zone") }
            ?: return emptyList()

        val result = mutableListOf<Zone>()
        for (dir in dirs) {
            try {
                val type = File(dir, "type").readText().trim()
                val rawText = File(dir, "temp").readText().trim()
                val raw = rawText.toFloatOrNull() ?: continue
                val temp = normalizeTemp(raw)

                // Filter impossible or placeholder values:
                // -273C is often an unavailable modem/mmWave sensor.
                // 0C often means disabled bcl/vbat level sensor, not real temperature.
                if (temp in 1f..130f) {
                    result.add(Zone(type, temp))
                }
            } catch (_: Exception) {
                // Some zones are not readable by normal apps.
            }
        }
        return result
    }

    private fun normalizeTemp(raw: Float): Float {
        return when {
            raw > 10000f -> raw / 1000f
            raw > 1000f -> raw / 100f
            raw > 100f -> raw / 10f
            else -> raw
        }
    }

    private fun pickMax(zones: List<Zone>, predicate: (String) -> Boolean): Float? {
        var best: Float? = null
        for (zone in zones) {
            val type = zone.type.lowercase(Locale.US)
            if (predicate(type)) {
                best = if (best == null) zone.tempC else max(best, zone.tempC)
            }
        }
        return best
    }

    private fun fmt(value: Float?): String {
        return if (value == null) "--" else String.format(Locale.US, "%.1f°C", value)
    }
}
