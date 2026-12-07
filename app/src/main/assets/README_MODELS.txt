=== МОДЕЛИ ДЛЯ ПРОЕКТА ===

YOLOv5 удалён. Сейчас используются новые кастомные модели YOLO11 INT8, обученные на 250F.

Файлы в assets:

1. yolo11n_int8.tflite
   - быстрая модель;
   - выбрана по умолчанию;
   - лучше для realtime.

2. yolo11s_int8.tflite
   - тяжелее;
   - потенциально точнее;
   - проверять FPS/задержку на телефоне.

Обе модели:

- input: [1, 640, 640, 3] float32 RGB / 255
- output: [1, 8, 8400]
- классы:
  0 Terrorist
  1 Counter-Terrorist
  2 Terrorist Head
  3 Counter-Terrorist Head

В настройках можно выбрать модель и backend:

- NNAPI / NPU-DSP
- CPU

Важно: INT8 в имени означает внутреннее квантование. Вход/выход у этих TFLite моделей всё равно float32.
