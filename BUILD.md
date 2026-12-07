# Сборка проекта: где и как

Три независимые задачи, у каждой свой ответ:

| Что | Где лучше | Termux на телефоне |
|---|---|---|
| Пересобрать **модель** (.tflite) | Colab / любая x86-машина | Возможно, но только через `proot-distro` Ubuntu |
| Собрать **APK** с нативкой | AIDE (как сейчас) или любой ПК | Возможно с ARM64 aapt2 |
| Собрать **libstandoffcv.so** | Любой ПК с NDK | Возможно через clang из Termux |

---

## 1. Модель .tflite

### Сначала — возможно, пересобирать вообще не нужно

`model.export(format="tflite", int8=True, ...)` в ultralytics создаёт **два** файла:

```
yolo11n_int8.tflite                ← int8-веса, но float32 вход/выход  (это лежит у тебя в assets)
yolo11n_full_integer_quant.tflite  ← int8-веса + int8 вход/выход       (это нужно для NPU)
```

В `assets` лежит **первый**. Второй, скорее всего, остался в той же папке
`yolo11n_saved_model/` на Google-машине, где ты экспортировал. Просто скачай его
и проверь:

```bash
python3 tools/inspect_tflite.py yolo11n_full_integer_quant.tflite \
  native/third_party/tensorflowlite/tensorflow/lite/builtin_ops.h
```

Если в блоке `INPUTS` тип стал `INT8` (а не `FLOAT32`) — это то, что нужно.
Класть его в `assets` вместо текущего можно только после правки нативного
препроцесса: он сейчас ждёт float32 и явно проверяет это при загрузке
(`input tensor is not float32`).

### Если всё же пересобирать

**Colab / x86 — да, самый разумный путь.** Одноразовая задача на 5 минут.

**Termux «как есть» — нет.** `pip install tensorflow` не поставится: TensorFlow
публикует wheels для Linux aarch64 в формате `manylinux` (glibc), а Termux живёт
на Bionic (Android libc). Несовместимо на уровне ABI, не «медленно», а «не
запустится».

**Termux + proot-distro Ubuntu — да, с оговорками.** Внутри proot будет glibc,
и aarch64-колесо TensorFlow встанет:

```bash
pkg install proot-distro
proot-distro install ubuntu
proot-distro login ubuntu

# внутри Ubuntu
apt update && apt install -y python3-pip python3-venv
pip install ultralytics tensorflow onnx onnxslim
```

Реалистичные ожидания на OnePlus 15:

* скачать нужно ~2 ГБ (torch + tensorflow) — по Wi-Fi нормально, по мобильному нет;
* экспорт int8 идёт с калибровкой по датасету — это минуты, не секунды;
* главный риск не скорость, а **память**: конвертер TF любит жрать несколько
  гигабайт, а Android-ядро прибивает процесс по OOM раньше, чем кончится
  «железная» память. Симптом ровно как в issue ultralytics — процесс просто
  убит без ошибки. Помогает `fraction=0.05` (меньше калибровочных картинок);
* телефон будет горячим, и `ThermalMonitor` из твоего же приложения это покажет.

Итог: работает, но Colab дешевле по нервам. Termux имеет смысл, только если
интернета/аккаунта нет.

---

## 2. Сборка APK на телефоне

### Готовый `.so` уже в проекте

Нативная библиотека собрана из текущих исходников и лежит там, где её ищут все
сборщики — в стандартном `jniLibs`:

```
app/src/main/jniLibs/arm64-v8a/libstandoffcv.so      996 032 B
app/src/main/jniLibs/armeabi-v7a/libstandoffcv.so    789 460 B
```

Gradle-связка с CMake убрана: `externalNativeBuild` больше не настроен. Причина
простая — AIDE не запускает CMake, но и нестандартные папки не подхватывает,
поэтому APK собирался без нативной библиотеки и молча съезжал на медленный
Kotlin-фолбэк. Теперь источник `.so` один.

NDK и CMake для сборки APK **не нужны вообще**. Ни в AIDE, ни в Termux, ни на ПК.

> Если правил C++ — пересобери `.so` на ПК (`tools/build_native.sh`) и закоммить
> обновлённый файл. Иначе правки не попадут в APK.

### Про ошибку aapt «Attribute has already been defined»

Если сборка падает так:

```
values.xml
aapt: Attribute "android:alpha" has already been defined
aapt: Attribute "android:translationX" has already been defined
aapt: Attribute "android:translationY" has already been defined
aapt: Attribute "android:translationZ" has already been defined
```

это **не ошибка проекта**. Ровно эти четыре атрибута объявляет библиотека
`androidx.constraintlayout` — и они попадают в сборку дважды, когда одна и та
же библиотека оказывается на пути ресурсов в двух копиях.

В проекте `constraintlayout` не используется и не объявлен в зависимостях, то
есть его подставляет сам AIDE из своих встроенных библиотек — обычно вместе
со своей копией, которая конфликтует с той, что тянется через androidx.

Что делать (по возрастанию усилий):

1. **Посмотреть путь к файлу.** В AIDE нажми на ошибку — он покажет
   `.../constraintlayout-<версия>/res/values/values.xml`. Если в пути есть
   `constraintlayout` — диагноз подтверждён.
2. **Убрать дубль в AIDE.** Меню проекта → свойства/библиотеки → удалить
   неиспользуемые библиотеки (`constraintlayout`, `material`), затем
   **Clean** и пересборка. AIDE кеширует слитые ресурсы, поэтому без clean
   ошибка останется.
3. **Собрать Gradle'ом**, если AIDE продолжает настаивать. Тогда используется
   штатный aapt2 и конфликт невозможен — см. ниже.

### Сборка APK через Gradle на телефоне

Единственная проблема на arm64 — `aapt2` из AGP существует только под x86_64.
Обходится одной строкой в `gradle.properties` (**не** в проектном файле, чтобы
машинный путь не попал в репозиторий):

```properties
# ~/.gradle/gradle.properties
android.aapt2FromMavenOverride=/data/data/com.termux/files/usr/bin/aapt2
```

`aapt2` берётся из Termux (`pkg install aapt`) или из статических arm64-сборок
android-sdk-tools. После этого:

```bash
./gradlew assembleDebug
```

## 3. Сборка `libstandoffcv.so` на ПК

```bash
export NDK=/path/to/android-ndk-r26d
cmake -S native -B build-native \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-native -j

cp build-native/libstandoffcv.so app/src/main/jniLibs/arm64-v8a/
```

Для armeabi-v7a — то же с `-DANDROID_ABI=armeabi-v7a`.

Проверка, что всё на месте:

```bash
readelf -W --dyn-syms app/src/main/jniLibs/arm64-v8a/libstandoffcv.so | grep -c Java_com_standoffcv
# должно быть 8
readelf -d app/src/main/jniLibs/arm64-v8a/libstandoffcv.so | grep NEEDED
# libtensorflowlite_jni.so liblog.so libandroid.so libm.so libdl.so libc.so
```

Логика пайплайна проверяется без Android вообще:

```bash
g++ -std=c++17 -O2 -I native \
    native/tests/pipeline_test.cpp \
    native/core/pipeline.cpp -o /tmp/pipeline_test && /tmp/pipeline_test
```

---

## 4. Компиляция `.so` прямо в Termux (без NDK)

Трюк в том, что clang из Termux — **нативный aarch64-компилятор, который по
умолчанию таргетит Android/Bionic**. Это тот же libc, что в NDK sysroot, так
что библиотеку можно собрать на телефоне:

```bash
pkg install clang cmake make openjdk-17

# jni.h из Termux-овского JDK
JH=$PREFIX/opt/openjdk/include

clang++ -std=c++17 -O2 -fPIC -shared -fvisibility=hidden \
  -DANDROID -D__ANDROID_API__=24 \
  -Inative \
  -Inative/third_party/tensorflowlite \
  -I"$JH" -I"$JH/linux" \
  --target=aarch64-linux-android24 \
  native/standoffcv_jni.cpp \
  native/core/pipeline.cpp \
  native/core/tflite_runner.cpp \
  -L/system/lib64 -llog -landroid -lm -ldl \
  -o app/src/main/jniLibs/arm64-v8a/libstandoffcv.so
```

Дальше — линковка с TFLite: `libtensorflowlite_jni.so` лежит в
`app/src/main/jniLibs/arm64-v8a/`, добавь `-L` на эту папку и `-ltensorflowlite_jni`.

> Этот путь **не проверен на устройстве** (у меня нет arm64-Android под рукой).
> Если clang ругнётся на несовпадение sysroot — не мучайся, собери `.so` на ПК
> по разделу 3: результат идентичен, а времени уйдёт меньше.

---

## 5. Короткий ответ

* **Модель**: скорее всего не надо ничего собирать — забери
  `*_full_integer_quant.tflite` из той же папки, где делал экспорт.
* **APK в Termux**: да, `.so` уже в `jniLibs`, NDK не нужен
  (+ `android.aapt2FromMavenOverride`, если Gradle упрётся в aapt2).
* **Ошибка aapt «Attribute already defined»**: это AIDE подставляет вторую
  копию `constraintlayout`. Чистить библиотеки в AIDE или собирать Gradle'ом.
* **Модель в Termux**: только через `proot-distro` Ubuntu, и Colab всё равно проще.

---

## 6. Почему исходники C++ лежат в `native/`, а не в `app/src/main/cpp`

Так их не видит AIDE. Он определяет проект как нативный по стандартному для
AGP пути `app/src/main/cpp/CMakeLists.txt` и пытается запустить CMake:

```
NDK: error: java.io.IOException: Cannot run program
".../android-sdk/cmake/share/bin/cmake": No such file or directory
```

CMake в комплекте AIDE нет и не будет, а он для сборки APK и не нужен —
готовая `libstandoffcv.so` уже лежит в `app/src/main/jniLibs/<abi>/`.

Поэтому:

* исходники и `CMakeLists.txt` — в `native/` в корне проекта (AIDE их не трогает);
* собранные `.so` — в `app/src/main/jniLibs/` (их AIDE упаковывает как обычно);
* пересборка нативных исходников — `tools/build_native.sh` на любой машине с NDK.

Если AIDE всё равно пытается лезть в CMake — удали папку `native/` из копии на
телефоне. Для сборки APK она не нужна вообще, `.so` уже собран.

---

## 7. Если падает dex (R8 `CompilationFailedException`)

```
Packaging error: com.android.tools.r8.CompilationFailedException:
Compilation failed to complete, origin: .../classes.jar.dex.zip:classes.dex
```

Это ошибка упаковщика, а не компилятора. Что помогает по порядку:

1. **Удалить `app/build`** — там кеш прошлых сборок; после нескольких неудачных
   попыток он часто остаётся битым. `Clean` в AIDE его не всегда вычищает.
2. **Builder → Gradle** в настройках проекта: штатный D8/R8 терпимее к тому,
   что подсовывает мобильный тулчейн.
3. Если ошибка повторяется — нужен полный лог (AIDE → лог сборки), по одной
   строке `CompilationFailedException` причину не определить.

Что уже сделано в проекте, чтобы dex был легче:

* **убрана `tensorflow-lite-support`** — из неё использовался единственный
  `FileUtil.loadMappedFile`, теперь его роль играет `ModelStore.materializeMapped`
  (10 строк своего кода вместо библиотеки);
* **байткод Java 17 → Java 11** (`compileOptions` + `jvmTarget`): нашему коду
  Java 17 API не нужны, а старым D8/R8 в мобильных сборщиках версия 55
  переваривается надёжнее, чем 61.

## 8. Монитор температуры удалён

`ThermalMonitor` (`monitor/ThermalMonitor.kt`) и его отрисовка в оверлее
(`TMP ..°C`) убраны полностью — по требованию: датчик не нужен.

Что это дало по производительности: раньше `getStatusText()` вызывался
**в потоке детекции на каждый кадр** и читал ~20 файлов `/sys/class/thermal`
вместе с `String.format`. Это десятки системных вызовов в критическом пути.
Теперь в потоке детекции остался только `getLastPerformanceText()`.

Изменения: `OverlayService` (поле/импорт/shutdown), `OverlayView`
(`thermalText`, `thermalWidth`, `drawThermalStatus`, параметр
`updateDetections`). API `updateDetections(detections, team, performance)`.

## 9. Диагностика в оверлее (что значат поля)

Вторая строка статуса:

```
fr:4387 mx:0.83 cd:7 rw:5 cm:0.31 o:0.41/0.37/0.09 nz:67200/67200
```

| поле | смысл | как читать |
|---|---|---|
| `[nat]` / `[KOTLIN]` | работает нативный путь или фолбэк | `[KOTLIN]` + `ERR ...` — натив не поднялся |
| `fr` | кадров через `detectFrame` | растёт — кадры идут, дело не в капчуре |
| `mx` | лучшая оценка класса до порога | `mx≈0` — модель ничего не видит |
| `cd` | анкеров с оценкой ≥ 0.05 | 0 при `mx>0.2` — рассинхрон порогов |
| `rw` | боксов после порога, до NMS | 0 при `cd>0` — боксы отсекаются геометрией |
| `cm` | медиана \|cx,cy,w,h\| | ≈0.3 — координаты нормированы, ≈300 — пиксели |
| `o:` | сырые `out[0]`, `out[1]`, `out[4]` | нули — читается не тот тензор |
| `nz:` | ненулевых значений в выходе / всего | `0/67200` — выход модели пустой (чёрный вход) |
| `ERR n1:..` | код ошибки натива + текст | 1 — упал инференс, 2 — буфер кадра, 3 — буфер результатов |

## 10. Почему детекция не работала вообще (найдено по HUD `nz:0/0`)

`GetDirectBufferCapacity` в JNI возвращает **байты только для `ByteBuffer`**.
Для типизированной вьюхи (`bb.asFloatBuffer()`) тот же вызов отдаёт **число
элементов**. Натив делил значение на `sizeof(float)` и получал ёмкость в
6 раз меньше реальной:

```c
// было: FloatBuffer в JNI -> вернулось 24 (элемента), а не 96 байт
const jlong meta_capacity_floats = env->GetDirectBufferCapacity(meta) / sizeof(float); // = 6
if (meta_capacity_floats < kMetaFloats) return 0;  // 6 < 20 -> выход на первом кадре
```

Дальше кадр отвергался ещё до letterbox: ни таймингов, ни диагностики, ни кода
ошибки записать было некуда (мета-буфер «недоступен»), а `fr` продолжал
расти, потому что считается в Kotlin. Ровно то, что показывал оверлей:
`fr:4632 mx:0 cd:0 rw:0 cm:0 o:0/0/0 nz:0/0`, `[nat]`, без `ERR`.

Исправление (два независимых уровня защиты):

1. В JNI передаются `ByteBuffer` (`resultsBytes`, `metaBytes`), а вьюхи
   `FloatBuffer` остались только для чтения в Kotlin — они смотрят в ту же
   память.
2. Натив больше не считает неположительную ёмкость фатальной: `bytes <= 0`
   → считаем ёмкость равной ожидаемой, а не отвергаем кадр.
3. `nativeLastError()` спрашивается на каждом кадре с нулём детекций, даже
   если код ошибки нулевой — иначе сообщение «meta buffer is not direct or
   too small» оставалось невидимым (именно это скрывало баг).

Проверка семантики (HotSpot, тот же контракт JNI):

```
ByteBuffer direct : addr=140414896950304 cap=96
FloatBuffer view  : addr=140414896950304 cap=24
```
