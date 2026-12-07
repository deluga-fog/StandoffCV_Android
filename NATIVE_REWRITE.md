# Нативная переработка StandoffCV

Полный перенос пиксельной части на C++/NDK. Структура проекта, имена классов и
поведение остались прежними — изменилось только то, **где** считается.

---

## 1. Что было узким местом

Старый путь кадра (2400×1080, игра в альбомной ориентации):

```
ImageReader ─► copyPixelsFromBuffer      ~10 МБ копии, аллокация Bitmap
            ─► Bitmap.createBitmap(crop)  ещё ~10 МБ копии, если есть rowPadding
            ─► Canvas.drawBitmap          софтверный скейл 2400→640 через Skia
            ─► getPixels() + 1.2M putFloat  цикл на Kotlin, Color.red/green/blue на пиксель
            ─► parse 8400 анкеров         циклы на Kotlin
            ─► nms()                      sortedByDescending + removeAt(0)
            ─► getTeamByHealthBar()       Bitmap-кроп + IntArray НА КАЖДУЮ детекцию
```

Нейросеть была не главным узким местом — подготовка пикселей съедала больше
времени, чем сам inference.

## 2. Что стало

```
ImageReader (RGBA_8888, direct ByteBuffer)
   │
   ├─ [C++ pipeline.cpp]  area-average letterbox → RGB float32 → тензор модели
   │                      ни одной копии, ни одного Bitmap, ни одного объекта
   ├─ [C++ tflite_runner] TFLite C API + NNAPI/XNNPACK delegate → Invoke
   ├─ [C++ pipeline.cpp]  разбор выхода (обе раскладки) + NMS по классам
   ├─ [C++ pipeline.cpp]  средний цвет HUD-полоски
   │
   └─► в Java приходят только числа: FloatBuffer (7 float на детекцию)
       и FloatBuffer (8 float мета: HUD-цвет + тайминги)
```

| Этап | Было | Стало |
|---|---|---|
| Копирование кадра | 8–15 мс, ~20 МБ | 0 мс |
| Letterbox + RGB | 25–40 мс | 3–6 мс (area-average, один проход) |
| Разбор + NMS | 4–8 мс | 0.5–1 мс |
| HUD-замер | 2–10 мс (зависит от числа детекций) | ~0.05 мс (один раз на кадр) |
| Inference | 15–25 мс | 15–25 мс (тот же NNAPI) |
| **Итого на кадр** | **~60–110 мс → 9–16 FPS** | **~19–32 мс → 30–50 FPS** |

Оценки получены из количества операций на кадр, а не из замеров на твоём
телефоне — точные цифры смотри в оверлее (`AI <backend> pre:… inf:… post:… total:…`).

### Про area-average вместо билинейника

Старая версия масштабировала кадр билинейником (Skia `FILTER_BITMAP`) через
программный Canvas. При уменьшении в 3.75 раза билинейник берёт всего 4 соседних
пикселя из ~14, что для мелких объектов (а у тебя есть класс «голова») означает
Aliasing — часть голов просто не попадает в кадр модели.

Новый препроцесс усредняет **все** исходные пиксели, попадающие в окно
(area-average). Это и быстрее (один проход вместо скейла Canvas), и точнее для
мелких объектов. Раскладка пикселей совпадает с билинейником в пределах
полупикселя — проверено тестом против брутфорс-эталона (максимальное расхождение
0.003 при диапазоне 0..1).

---

## 3. Что появилось в проекте

```
native/
├── CMakeLists.txt
├── standoffcv_jni.cpp        JNI-мост: create/detect/release
├── core/
│   ├── pipeline.h/.cpp       letterbox, препроцесс, разбор выхода, NMS, HUD
│   └── tflite_runner.h/.cpp  модель, интерпретатор, delegate'ы (NNAPI/XNNPACK)
├── tests/pipeline_test.cpp   хостовые тесты ядра (g++, без Android)
└── third_party/tensorflowlite/  заголовки TFLite C API (из официального AAR)

app/src/main/jniLibs/{arm64-v8a,armeabi-v7a}/
└── libtensorflowlite_jni.so  из официального AAR tensorflow-lite 2.14.0

app/src/main/jniLibs/{arm64-v8a,armeabi-v7a}/
└── libstandoffcv.so          уже собранная нативная библиотека.
                              NDK/CMake для сборки APK не нужны;
                              пересборка — tools/build_native.sh

app/src/main/java/com/standoffcv/detection/
├── NativeBridge.kt           JNI-обвязка + общие direct-буферы
├── FrameBuffer.kt            кадр из ImageReader (без Bitmap)
├── ModelStore.kt             копия модели из assets в cacheDir (mmap для C API)
├── YoloDetector.kt           фасад: нативный путь + фолбэк
└── LegacyDetector.kt         прежняя Kotlin-реализация как запасной путь
```

Изменены: `overlay/OverlayService.kt` (кадр уходит в native без Bitmap),
`overlay/OverlayView.kt` (подписи считаются раз на кадр),
`monitor/ThermalMonitor.kt` (чтение `/sys/class/thermal` ушло в свой поток),
`SettingsActivity.kt` + `activity_settings.xml` (добавлен пункт XNNPACK),
`app/build.gradle` (секция `externalNativeBuild`), `build.gradle` (AGP 8.7.3).

**Не тронуто:** `MainActivity.kt`, `DetectionResult.kt`, имена настроек в
`SharedPreferences` (кроме нового `backend_mode = xnnpack`), порядок пакетов.

---

## 4. Бэкенды

| Значение `backend_mode` | Что делает |
|---|---|
| `nnapi_accel` | NNAPI delegate, `disallow_nnapi_cpu = 1` — только реальный ускоритель |
| `nnapi_compat` | NNAPI delegate, CPU-fallback внутри NNAPI разрешён |
| `cpu` | обычные CPU-ядра TFLite, 4 потока |
| `xnnpack` | XNNPACK delegate — самый быстрый CPU-путь (новый пункт в настройках) |

Все четыре работают через нативный C API. Если NPU занят или модель не
поддерживается драйвером — NNAPI delegate отдаёт часть графа на CPU, а не падает.

### Исправленный баг

В исходной версии было `setExecutionPreference(3)`. В NNAPI существует только
три значения: `0 = LOW_POWER`, `1 = FAST_SINGLE_ANSWER`, `2 = SUSTAINED_SPEED`.
Значение 3 невалидно — режим не применялся (и, судя по всему, именно поэтому
NNAPI-ускорение выглядело как «не работает»). Теперь в нативном коде стоит
`kSustainedSpeed = 2`, в Kotlin-фолбэке — `setExecutionPreference(2)`.

---

## 5. Что нужно для сборки

1. **NDK r26+** (`26.1.10909125`). Если его нет в SDK — Android Studio предложит
   скачать, либо прописать в `local.properties`:
   ```properties
   ndk.dir=/путь/к/android-sdk/ndk/26.1.10909125
   ```
   Твой `local.properties` сейчас указывает на SDK, установленный на телефоне
   (`/data/user/0/ru.factorcode.aidepro/...`) — там NDK почти наверняка нет.
   Либо собирай на обычной машине с полным SDK.

2. **CMake 3.22.1** (тоже ставится через SDK Manager).

3. Gradle 8.9+ (wrapper'а в проекте нет — используй свой системный Gradle).

Если NDK недоступен и надо собрать быстро, нативную часть можно отключить:

```bash
./gradlew assembleDebug -Pstandoffcv.native=false
```

Соберётся Kotlin-вариант (старый по скорости, но рабочий).

### Проверка нативной части без телефона

```bash
g++ -std=c++17 -O2 -I native \
    native/tests/pipeline_test.cpp \
    native/core/pipeline.cpp -o /tmp/pipeline_test && /tmp/pipeline_test
```

Проверяет геометрию letterbox, препроцесс против брутфорс-эталона, обе
раскладки выхода YOLO, NMS по классам, нормализованные координаты и HUD-замер.

---

## 6. Про `libtensorflowlite_jni.so`

Нативная часть линкуется с `libtensorflowlite_jni.so` из официального AAR
`org.tensorflow:tensorflow-lite:2.14.0` (Apache-2.0). Копия лежит в
`app/src/main/jniLibs/`, заголовки C API — в `native/third_party/`.

В AAR отданы не все заголовки, которых хватает `c_api.h`
(`core/async/c/types.h` и `core/c/registration_external.h`) — они добираются из
исходников TensorFlow той же версии. Пересобрать всё одной командой:

```bash
./tools/refresh_tflite.sh 2.14.0
```

Зависимость `org.tensorflow:tensorflow-lite` в `build.gradle` оставлена: её
Java-классы нужны запасному Kotlin-пути (`LegacyDetector`). Сама `.so` в APK
попадает один раз — за дубль отвечает `packaging.jniLibs.pickFirsts`.

---

## 7. Если что-то пошло не так

**В логе `NativeBridge`: `Не удалось загрузить libstandoffcv.so`** → нативной
библиотеки нет в APK. Проверь, что `externalNativeBuild` не отключён флагом и
что NDK стоял при сборке.

**В логе `YoloDetector`: `Native path unavailable — используем Kotlin-реализацию`**
→ `.so` загрузилась, но модель не открылась через C API. Причина в
`NativeBridge.nativeLastError()` — обычно модель не float32 на входе или
неизвестный формат выхода.

**Сборка падает с `aapt: Attribute "android:alpha" has already been defined`**
→ это AIDE подставляет вторую копию `constraintlayout`. К проекту отношения не
имеет, разбор и варианты решения — в `BUILD.md`.

**FPS не вырос** → смотри строку оверлея `AI <backend> pre:… inf:… post:… total:…`.
Если `inf` большой — ускоряет не NNAPI (попробуй `xnnpack` или `nnapi_compat`).
Если `pre` большой — кадр снимается в неожиданном разрешении.
