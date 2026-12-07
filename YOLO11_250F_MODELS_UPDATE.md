# YOLO11 INT8 250F models update

В этой версии YOLOv5 удалён из проекта.

Добавлены новые модели из `Yolo11n-s-250-f`:

```text
app/src/main/assets/yolo11n_int8.tflite
app/src/main/assets/yolo11s_int8.tflite
```

## Модель по умолчанию

```text
yolo11n_int8.tflite
```

`n` — быстрее, лучше для realtime.
`s` — тяжелее, потенциально точнее, но может дать больше задержку.

## Формат моделей

Проверено:

```text
input:  [1, 640, 640, 3] float32
output: [1, 8, 8400] float32
```

Классы:

```text
0 Terrorist
1 Counter-Terrorist
2 Terrorist Head
3 Counter-Terrorist Head
```

Важно: INT8 в названии означает внутреннее квантование модели. Вход и выход всё равно float32.

## Ускоритель

По умолчанию включён NNAPI:

```kotlin
setUseNNAPI(true)
```

На OnePlus/Snapdragon Android попробует отправить поддерживаемые операции на NPU/DSP/GPU через NNAPI. Это не гарантирует 100% NPU, зависит от драйвера устройства.

В настройках можно переключить:

```text
NNAPI / NPU-DSP
CPU
```

## Оптимизация задержки

В `YoloDetector.kt` добавлено переиспользование буферов:

- input ByteBuffer больше не создаётся каждый кадр;
- pixel array переиспользуется;
- output array переиспользуется.

Это должно снизить GC-паузы и микролаги при обработке каждого кадра.
