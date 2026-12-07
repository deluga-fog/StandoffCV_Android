# Stage 2 + Stage 4 update

## Stage 2: profiler overlay

Добавлен вывод времени по стадиям в верхней части экрана:

```text
cap:3ms  AI NNAPI-ACCEL pre:8ms inf:22ms post:2ms total:32ms det:4
```

Где:

- `cap` — время копирования кадра из `ImageReader` в Bitmap;
- `pre` — letterbox + перевод Bitmap в input tensor;
- `inf` — сам TFLite inference;
- `post` — parse output + NMS + сбор DetectionResult;
- `total` — полный AI pipeline внутри `YoloDetector`;
- `det` — число найденных объектов;
- `NNAPI-ACCEL / NNAPI-COMPAT / CPU / CPU-FALLBACK` — фактический backend, который попытался использовать детектор.

Это нужно, чтобы понять, что реально тормозит: захват, preprocessing, inference или postprocess.

## Stage 4: более серьёзный NNAPI режим

Раньше использовалось простое:

```kotlin
setUseNNAPI(true)
```

Теперь используется явный `NnApiDelegate`:

```kotlin
NnApiDelegate.Options()
```

Добавлены режимы:

1. `NNAPI ACCEL`
   - `setUseNnapiCpu(false)`;
   - просим Android не использовать NNAPI CPU fallback;
   - цель — подтолкнуть выполнение к реальному ускорителю: NPU/DSP/GPU;
   - если драйвер не поддержит модель, приложение автоматически fallback на CPU, чтобы не упасть.

2. `NNAPI COMPAT`
   - `setUseNnapiCpu(true)`;
   - совместимый режим;
   - Android может использовать accelerator или CPU внутри NNAPI.

3. `CPU`
   - обычный стабильный режим через CPU/XNNPACK.

## Важно про настоящий QNN/SNPE

Это ещё не полноценная интеграция Qualcomm QNN/SNPE. Для настоящего прямого Hexagon/NPU pipeline нужно:

- Qualcomm QNN SDK или SNPE SDK;
- native `.so` библиотеки под arm64;
- отдельный converter модели в формат QNN/SNPE;
- JNI/NDK integration;
- проверка поддерживаемых ops;
- benchmark на конкретном OnePlus/Snapdragon.

Текущий шаг — максимально возможное усиление через стандартный Android NNAPI без внедрения проприетарного SDK.

## Zero-copy

Полный zero-copy через `HardwareBuffer` пока не реализован. Стандартный TFLite Java `Interpreter.run()` всё ещё ожидает input tensor buffer. Для настоящего zero-copy нужен native/OpenGL/Vulkan/QNN pipeline.

Но уже сделано безопасное уменьшение аллокаций:

- reusable input ByteBuffer;
- reusable output array;
- reusable 640x640 letterbox Bitmap;
- no extra crop Bitmap when ImageReader rowPadding == 0.
