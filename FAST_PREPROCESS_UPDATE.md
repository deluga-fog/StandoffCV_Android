# Fast preprocessing update

Полный Zero-Copy через HardwareBuffer/Surface пока НЕ включён, потому что стандартный TFLite Java API не принимает MediaProjection HardwareBuffer напрямую как вход модели. Для настоящего zero-copy нужен отдельный native/OpenGL/Vulkan/QNN pipeline.

Что безопасно оптимизировано без поломки текущей логики:

1. `YoloDetector.kt`
   - Убрано создание `Bitmap.createScaledBitmap()` каждый кадр.
   - Убрано создание нового 640x640 output Bitmap каждый кадр.
   - Letterbox теперь рисуется в переиспользуемый `reusableLetterboxBitmap` через `Canvas.drawBitmap()`.
   - Input ByteBuffer, pixel array и output array уже переиспользуются.

2. `OverlayService.kt`
   - Если `ImageReader` отдаёт кадр без row padding, больше не создаётся второй cropped Bitmap.
   - Если padding есть, crop остаётся для корректности координат.

Это не настоящий GPU zero-copy, но уменьшает количество аллокаций/копирований и снижает GC-паузы, не ломая текущую логику.

## Почему не полный HardwareBuffer zero-copy

Для настоящего zero-copy нужно:

- MediaProjection писать в Surface/HardwareBuffer;
- OpenGL/Vulkan shader делать resize/letterbox/normalize;
- TFLite GPU/QNN delegate должен читать данные без возврата на CPU;
- желательно native C++ pipeline;
- модель/делегат должны поддерживать такой путь.

В текущем APK безопаснее оставить NNAPI + TFLite и оптимизировать preprocessing постепенно.
