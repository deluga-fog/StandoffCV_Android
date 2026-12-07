# Исправление бага с portrait/landscape

Баг: игра горизонтальная, а прямоугольники рисуются как будто экран вертикальный.

Причина: `OverlayService` создавал `ImageReader` через `resources.displayMetrics`. У сервиса эти размеры часто остаются portrait, даже когда игра уже landscape. В итоге YOLO получал кадр одного формата, а `OverlayView` рисовал рамки на другом формате.

Что исправлено:

1. В `OverlayService.kt` вместо `resources.displayMetrics` теперь используется реальный размер текущего окна/дисплея:
   - Android 11+: `WindowManager.currentWindowMetrics.bounds`
   - старые версии: `defaultDisplay.getRealMetrics()`

2. В лог добавлен размер захвата:

```text
Screen capture size: WIDTHxHEIGHT
```

Для горизонтальной игры там должно быть примерно:

```text
Screen capture size: 2400x1080
```

а не:

```text
Screen capture size: 1080x2400
```

3. `MainActivity` и `SettingsActivity` принудительно переведены в landscape через manifest:

```xml
android:screenOrientation="landscape"
```

Это нужно, чтобы разрешение MediaProjection запрашивалось уже в правильной ориентации.

Если после этого рамки всё ещё повернуты на 90 градусов, значит конкретное устройство отдаёт MediaProjection-кадр с аппаратным поворотом. Тогда следующим патчем добавим переключатель `rotateOverlay90` в настройки.
