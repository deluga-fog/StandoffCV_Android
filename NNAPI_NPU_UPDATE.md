# NNAPI / NPU update

В этой версии добавлен режим ускорителя ИИ.

## Что изменено

1. `YoloDetector.kt`
   - По умолчанию включает:

```kotlin
setUseNNAPI(true)
```

   - Это просит Android выполнить TensorFlow Lite модель через NNAPI.
   - На Snapdragon/OnePlus Android может отправить поддерживаемые операции на Hexagon NPU/DSP/GPU.
   - Если драйвер не поддержит модель полностью, Android может частично или полностью откатиться на CPU.

2. `SettingsActivity.kt`
   - Добавлена настройка backend:
     - `NNAPI / NPU-DSP`
     - `CPU`
   - По умолчанию включён NNAPI.

3. `activity_settings.xml`
   - Добавлен блок `Ускоритель ИИ`.

## Важно

NNAPI не гарантирует, что 100% вычислений уйдёт именно на NPU. Это зависит от прошивки, драйвера Qualcomm/OnePlus и поддерживаемых TFLite ops.

Если в игре станет медленнее, появятся пропуски или ошибки — переключи backend на CPU.

Для реального сравнения проверь оба режима:

- NNAPI
- CPU

и сравни задержку/нагрев/FPS.
