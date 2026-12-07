#!/usr/bin/env python3
"""Идемпотентно применяет правки сессии к исходникам StandoffCV.

Песочница иногда откатывает файлы между шагами, поэтому все изменения
собраны в один скрипт: повторный запуск ничего не портит и возвращает
проект в согласованное состояние.

  python3 tools/apply_fixes.py
"""
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JAVA = os.path.join(ROOT, 'app/src/main/java/com/standoffcv')


def path(rel):
    return os.path.join(JAVA, rel)


def read(rel):
    with open(path(rel), encoding='utf-8') as f:
        return f.read()


def write(rel, text):
    with open(path(rel), 'w', encoding='utf-8') as f:
        f.write(text)


def drop_thermal():
    """Полностью убирает монитор температуры (по требованию пользователя)."""
    changed = False

    svc = read('overlay/OverlayService.kt')
    before = svc
    svc = svc.replace("import com.standoffcv.monitor.ThermalMonitor\n", "")
    svc = svc.replace("    private val thermalMonitor = ThermalMonitor()\n", "")
    svc = svc.replace("""                val performanceText = "${detector.getLastPerformanceText()}  det:${detections.size}"
                val thermalText = thermalMonitor.getStatusText()
""", """                val performanceText = detector.getLastPerformanceText()
""")
    svc = svc.replace(
        "overlayView?.updateDetections(detections, teamStatus, performanceText, thermalText)",
        "overlayView?.updateDetections(detections, teamStatus, performanceText)")
    svc = svc.replace("        thermalMonitor.shutdown()\n\n", "")
    if svc != before:
        write('overlay/OverlayService.kt', svc)
        changed = True

    view = read('overlay/OverlayView.kt')
    before = view
    view = view.replace('    private var thermalText: String = "TMP --"\n', '')
    view = view.replace('    private var thermalWidth = 0f\n', '')
    view = view.replace("""        newPerformanceText: String = performanceText,
        newThermalText: String = thermalText
    ) {""", """        newPerformanceText: String = performanceText
    ) {""")
    view = view.replace("""        performanceText = newPerformanceText
        thermalText = newThermalText
""", """        performanceText = newPerformanceText
""")
    view = view.replace("        thermalWidth = statusPaint.measureText(thermalText)\n", "")
    view = view.replace("        drawThermalStatus(canvas)\n", "")
    view = re.sub(r"\n    private fun drawThermalStatus\(canvas: Canvas\) \{.*?\n    \}\n", "\n", view,
                  flags=re.S)
    if view != before:
        write('overlay/OverlayView.kt', view)
        changed = True

    return changed


def multiline_status():
    """Оверлей рисует текст статуса построчно (диагностика = вторая строка)."""
    view = read('overlay/OverlayView.kt')
    if 'performanceLines' in view:
        return False

    view = view.replace('    private var performanceText: String = "AI --"\n',
                        '    private var performanceLines: List<String> = listOf("AI --")\n')
    view = view.replace("""        performanceText = newPerformanceText
""", """        performanceText = newPerformanceText
        performanceLines = newPerformanceText.split('\\n')
""")
    view = view.replace('        performanceWidth = statusPaint.measureText(performanceText)\n',
                        '        performanceWidth = performanceLines.maxOfOrNull '
                        '{ statusPaint.measureText(it) } ?: 0f\n')
    view = view.replace("""    private fun drawPerformanceStatus(canvas: Canvas) {
        val x = 14f
        val y = 76f

        bgPaint.color = Color.argb(175, 0, 0, 0)
        canvas.drawRect(6f, 44f, x + performanceWidth + 14f, y + 14f, bgPaint)

        statusPaint.color = Color.rgb(120, 255, 180)
        canvas.drawText(performanceText, x, y, statusPaint)
    }""", """    private fun drawPerformanceStatus(canvas: Canvas) {
        val x = 14f
        var y = 76f
        val lineHeight = 36f
        val lastBaseline = y + (performanceLines.size - 1) * lineHeight

        bgPaint.color = Color.argb(175, 0, 0, 0)
        canvas.drawRect(6f, 44f, x + performanceWidth + 14f, lastBaseline + 14f, bgPaint)

        statusPaint.color = Color.rgb(120, 255, 180)
        for (line in performanceLines) {
            canvas.drawText(line, x, y, statusPaint)
            y += lineHeight
        }
    }""")
    write('overlay/OverlayView.kt', view)
    return True


def remove_thermal_files():
    monitor_dir = os.path.join(JAVA, 'monitor')
    removed = False
    for name in ('ThermalMonitor.kt',):
        f = os.path.join(monitor_dir, name)
        if os.path.exists(f):
            os.remove(f)
            removed = True
    if os.path.isdir(monitor_dir) and not os.listdir(monitor_dir):
        os.rmdir(monitor_dir)
        removed = True
    for doc in ('THERMAL_MONITOR_UPDATE.md', 'ONEPLUS15_THERMAL_NAMES.md'):
        f = os.path.join(ROOT, doc)
        if os.path.exists(f):
            os.remove(f)
            removed = True
    return removed


def repair_compilation():
    """Возвращает правки, без которых сборка не компилируется (идемпотентно)."""
    changed = False

    # OverlayView: поле performanceText переименовано в performanceLines.
    text = read('overlay/OverlayView.kt')
    if 'newPerformanceText: String = performanceText' in text:
        text = text.replace("""        newPerformanceText: String = performanceText
    ) {
        teamStatusText = newTeamStatusText
        performanceText = newPerformanceText
        performanceLines = newPerformanceText.split('\\n')""",
"""        newPerformanceText: String = performanceLines.joinToString("\\n")
    ) {
        teamStatusText = newTeamStatusText
        performanceLines = newPerformanceText.split('\\n')""")
        write('overlay/OverlayView.kt', text)
        changed = True

    # ModelStore: materializeMapped нужен LegacyDetector'у вместо FileUtil.
    text = read('detection/ModelStore.kt')
    if 'materializeMapped' not in text:
        text = text.replace("import java.io.File\nimport java.io.IOException",
                            "import java.io.File\nimport java.io.FileInputStream\n"
                            "import java.io.IOException\nimport java.nio.MappedByteBuffer\n"
                            "import java.nio.channels.FileChannel")
        text = text.replace("""    private fun assetSize(context: Context, assetName: String): Long {""",
"""    /**
     * Тот же файл модели, но как MappedByteBuffer — так его ждёт Interpreter
     * из tensorflow-lite (запасной Kotlin-путь). Раньше это делал FileUtil из
     * tensorflow-lite-support; библиотеку убрали, поэтому mmap здесь свой.
     */
    fun materializeMapped(context: Context, assetName: String): MappedByteBuffer? {
        val file = materialize(context, assetName) ?: return null
        return try {
            FileInputStream(file).use { stream ->
                stream.channel.map(FileChannel.MapMode.READ_ONLY, 0, file.length())
            }
        } catch (e: Exception) {
            Log.e(TAG, "Не удалось отобразить модель $assetName в память", e)
            null
        }
    }

    private fun assetSize(context: Context, assetName: String): Long {""")
        write('detection/ModelStore.kt', text)
        changed = True

    # LegacyDetector: без tensorflow-lite-support.
    text = read('detection/LegacyDetector.kt')
    if 'FileUtil' in text or 'tensorflow.lite.support' in text:
        text = text.replace("import org.tensorflow.lite.support.common.FileUtil\n", "")
        text = text.replace("FileUtil.loadMappedFile(context, modelName)",
                            "ModelStore.materializeMapped(context, modelName)")
        write('detection/LegacyDetector.kt', text)
        changed = True

    return changed


def restore_prebuilt():
    """Кладёт обратно готовые NativeBridge.kt и YoloDetector.kt из tools/prebuilt.

    Эти два файла песочница откатывает чаще всего, а правки в них связаны
    между собой (контракт мета-буфера, диагностика, ByteBuffer вместо
    FloatBuffer). Поэтому они хранятся целиком, а не патчатся по кускам.
    """
    changed = False
    prebuilt = os.path.join(ROOT, 'tools/prebuilt')
    targets = {
        'NativeBridge.kt': ('detection/NativeBridge.kt', 'resultsBytes'),
        'YoloDetector.kt': ('detection/YoloDetector.kt', 'private fun readMeta()'),
    }
    for src_name, (dst_rel, marker) in targets.items():
        src = os.path.join(prebuilt, src_name)
        if not os.path.exists(src):
            continue
        text = read(dst_rel)
        if marker in text:
            continue
        shutil.copyfile(src, path(dst_rel))
        changed = True
    return changed


def check_invariants():
    """Проверяет, что ключевые правки на месте, и печатает отчёт."""
    ok = True
    checks = [
        ('native/standoffcv_jni.cpp', 'constexpr int kMetaFloats = 20;'),
        ('app/src/main/java/com/standoffcv/detection/NativeBridge.kt',
         'const val META_FLOATS = 24'),
        ('app/src/main/java/com/standoffcv/detection/YoloDetector.kt', 'framesProcessed'),
        ('app/src/main/java/com/standoffcv/detection/YoloDetector.kt', 'private fun readMeta()'),
        ('native/core/pipeline.cpp', 'coord_scale_from'),
        ('app/src/main/java/com/standoffcv/detection/ModelStore.kt', 'fun materializeMapped'),
        ('app/src/main/java/com/standoffcv/detection/NativeBridge.kt', 'internal val resultsBytes'),
        ('app/src/main/java/com/standoffcv/detection/NativeBridge.kt', 'META_OUT_SIZE = 18'),
        ('app/src/main/java/com/standoffcv/detection/LegacyDetector.kt', 'ModelStore.materializeMapped'),
        ('app/build.gradle', "abiFilters 'arm64-v8a', 'armeabi-v7a'"),
    ]
    for rel, needle in checks:
        full = os.path.join(ROOT, rel)
        text = open(full, encoding='utf-8').read() if os.path.exists(full) else ''
        present = needle in text
        ok = ok and present
        print(('  OK   ' if present else '  FAIL ') + rel + ' :: ' + needle)
    leftovers = []
    for dirpath, _dirnames, filenames in os.walk(JAVA):
        for name in filenames:
            if not name.endswith(('.kt', '.java')):
                continue
            text = open(os.path.join(dirpath, name), encoding='utf-8').read()
            if 'Thermal' in text or 'thermal' in text:
                leftovers.append(os.path.join(dirpath, name))
    print('  thermal-упоминаний: ' + (', '.join(leftovers) if leftovers else 'нет'))
    ok = ok and not leftovers
    return ok


def main():
    steps = [
        ('удаление монитора температуры', drop_thermal),
        ('многострочный статус в оверлее', multiline_status),
        ('удаление файлов температуры', remove_thermal_files),
        ('правки, без которых не компилируется', repair_compilation),
        ('восстановление NativeBridge/YoloDetector', restore_prebuilt),
    ]
    for title, fn in steps:
        print('* ' + title + ': ' + ('изменено' if fn() else 'уже сделано'))
    print('* инварианты:')
    return 0 if check_invariants() else 1


if __name__ == '__main__':
    sys.exit(main())
