// StandoffCV — нативное ядро пайплайна детекции.
//
// Здесь живёт всё, что раньше крутилось в Kotlin и было главным узким местом:
//   * препроцесс (letterbox + перевод пикселей в float32 RGB),
//   * разбор выхода YOLO,
//   * NMS,
//   * сэмплирование HUD-полоски.
//
// Пиксели приходят прямо из буфера ImageReader (RGBA_8888), без промежуточных
// Bitmap: ни одного memcpy всего кадра и ни одного Java-объекта на кадр.

#ifndef STANDOFFCV_CORE_PIPELINE_H_
#define STANDOFFCV_CORE_PIPELINE_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace standoffcv {

// Кадр экрана в формате RGBA_8888 — ровно то, что отдаёт ImageReader.
struct FrameView {
  const uint8_t* data = nullptr;
  int width = 0;
  int height = 0;
  int row_stride = 0;    // байт на строку (может быть > width * pixel_stride)
  int pixel_stride = 4;  // байт на пиксель
};

// Детекция в пикселях исходного кадра.
struct RawDetection {
  float x1 = 0.f;
  float y1 = 0.f;
  float x2 = 0.f;
  float y2 = 0.f;
  float confidence = 0.f;
  int class_id = 0;
  bool custom_model = false;  // модель с 4 классами Standoff
  bool enemy = false;         // T-класс (красный)
};

// План вписывания кадра в квадрат входа модели (letterbox).
// Считается один раз на размер кадра и переиспользуется каждый кадр.
class LetterboxPlan {
 public:
  void Build(int src_w, int src_h, int dst_w, int dst_h);

  bool Matches(int src_w, int src_h) const {
    return src_w == src_w_ && src_h == src_h_;
  }

  int dst_width() const { return dst_w_; }
  int dst_height() const { return dst_h_; }
  int content_width() const { return content_w_; }
  int content_height() const { return content_h_; }
  int pad_x() const { return pad_x_; }
  int pad_y() const { return pad_y_; }
  float scale() const { return scale_; }

  // Диапазоны исходных колонок/строк, которые усредняются в одну колонку/строку
  // входа. Это разбиение исходного кадра без дыр и перекрытий.
  const std::vector<int>& col_lo() const { return col_lo_; }
  const std::vector<int>& col_hi() const { return col_hi_; }
  const std::vector<int>& row_lo() const { return row_lo_; }
  const std::vector<int>& row_hi() const { return row_hi_; }

 private:
  int src_w_ = 0;
  int src_h_ = 0;
  int dst_w_ = 0;
  int dst_h_ = 0;
  int content_w_ = 0;
  int content_h_ = 0;
  int pad_x_ = 0;
  int pad_y_ = 0;
  float scale_ = 1.f;
  std::vector<int> col_lo_;
  std::vector<int> col_hi_;
  std::vector<int> row_lo_;
  std::vector<int> row_hi_;
};

// Переводит кадр в float32 RGB [0..1] в формате входа модели (HWC).
// dst должен вмещать dst_w * dst_h * 3 float.
// Padding заполняется серым 114/255 — как в исходной реализации.
void PreprocessRgbaToFloat(const LetterboxPlan& plan, const FrameView& frame, float* dst);

struct DetectParams {
  float conf_threshold = 0.25f;
  float nms_threshold = 0.45f;
  int max_candidates = 1024;  // защита от вырожденных выходов модели
};

// Разбирает выход YOLO и сразу делает NMS (по классам, как в оригинале).
// Поддерживает [1, attrs, anchors] и [1, anchors, attrs], COCO и 4-класную
// кастомную модель — та же логика, что была в Kotlin.
void ParseAndNms(const float* output, int dim1, int dim2, const LetterboxPlan& plan,
                 int orig_w, int orig_h, const DetectParams& params,
                 std::vector<RawDetection>* out);

// Средний цвет прямоугольника кадра (доли 0..1). Для HUD-полоски команды.
bool AverageColorInRegion(const FrameView& frame, float left_frac, float top_frac,
                           float right_frac, float bottom_frac, float* rgb_out);

// Имя класса: кастомная 4-классовая модель или COCO.
const char* ClassLabel(int class_id, bool custom_model);

}  // namespace standoffcv

#endif  // STANDOFFCV_CORE_PIPELINE_H_
