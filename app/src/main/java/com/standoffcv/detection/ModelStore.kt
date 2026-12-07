package com.standoffcv.detection

import android.content.Context
import android.util.Log
import java.io.File
import java.io.IOException

/**
 * Готовит файл модели на диске.
 *
 * Нативному TFLite C API нужен настоящий путь к файлу (TfLiteModelCreateFromFile
 * делает mmap), а модель лежит в assets APK. Поэтому один раз копируем её в
 * cacheDir и дальше работаем с файлом — модель не висит в памяти постоянно.
 */
object ModelStore {

    private const val TAG = "ModelStore"

    /**
     * Возвращает готовый файл модели или null, если что-то пошло не так.
     * Копирование происходит только если файла нет или его размер отличается.
     */
    fun materialize(context: Context, assetName: String): File? {
        return try {
            val dir = File(context.cacheDir, "models")
            if (!dir.exists() && !dir.mkdirs()) {
                Log.e(TAG, "Не удалось создать каталог ${dir.absolutePath}")
                return null
            }

            val target = File(dir, assetName)
            val assetSize = assetSize(context, assetName)

            if (target.exists() && (assetSize <= 0L || target.length() == assetSize)) {
                return target
            }

            context.assets.open(assetName).use { input ->
                target.outputStream().use { output -> input.copyTo(output) }
            }

            Log.i(TAG, "Модель скопирована в ${target.absolutePath} (${target.length()} байт)")
            target
        } catch (e: Exception) {
            Log.e(TAG, "Не удалось подготовить модель $assetName", e)
            null
        }
    }

    private fun assetSize(context: Context, assetName: String): Long {
        return try {
            // Работает, если ассет не сжат (в build.gradle стоит noCompress tflite).
            context.assets.openFd(assetName).use { it.length }
        } catch (e: IOException) {
            -1L
        }
    }
}
