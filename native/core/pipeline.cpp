#include "core/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace standoffcv {
namespace {

const char* const kStandoffLabels[4] = {"Terrorist", "Counter-Terrorist", "Terrorist Head",
                                         "Counter-Terrorist Head"};

const char* const kCocoLabels[80] = {
    "person",  "bicycle",   "car",           "motorcycle", "airplane", "bus",
    "train",   "truck",     "boat",          "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird",     "cat",         "dog",         "horse",
    "sheep",   "cow",       "elephant",      "bear",       "zebra",      "giraffe",
    "backpack", "umbrella", "handbag",       "tie",        "suitcase",   "frisbee",
    "skis",    "snowboard", "sports ball",   "kite",       "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork",    "knife",     "spoon",         "bowl",       "banana",     "apple",
    "sandwich", "orange",   "broccoli",      "carrot",     "hot dog",    "pizza",
    "donut",   "cake",      "chair",         "couch",      "potted plant", "bed",
    "dining table", "toilet", "tv",          "laptop",     "mouse",      "remote",
    "keyboard", "cell phone", "microwave",   "oven",       "toaster",    "sink",
    "refrigerator", "book", "clock",        "vase",       "scissors",   "teddy bear",
    "hair drier", "toothbrush"};

constexpr float kPadGray = 114.0f / 255.0f;

inline float Clamp(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline float IoU(const RawDetection& a, const RawDetection& b) {
  const float left = std::max(a.x1, b.x1);
  const float top = std::max(a.y1, b.y1);
  const float right = std::min(a.x2, b.x2);
  const float bottom = std::min(a.y2, b.y2);
  const float iw = std::max(0.f, right - left);
  const float ih = std::max(0.f, bottom - top);
  const float inter = iw * ih;
  const float area_a = std::max(0.f, a.x2 - a.x1) * std::max(0.f, a.y2 - a.y1);
  const float area_b = std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1);
  const float uni = area_a + area_b - inter;
  return uni <= 0.f ? 0.f : inter / uni;
}

}  // namespace

const char* ClassLabel(int class_id, bool custom_model) {
  if (custom_model) {
    if (class_id >= 0 && class_id < 4) return kStandoffLabels[class_id];
    return "class_unknown";
  }
  if (class_id >= 0 && class_id < 80) return kCocoLabels[class_id];
  return "class_unknown";
}

void LetterboxPlan::Build(int src_w, int src_h, int dst_w, int dst_h) {
  src_w_ = std::max(1, src_w);
  src_h_ = std::max(1, src_h);
  dst_w_ = std::max(1, dst_w);
  dst_h_ = std::max(1, dst_h);

  const float sx = static_cast<float>(dst_w_) / static_cast<float>(src_w_);
  const float sy = static_cast<float>(dst_h_) / static_cast<float>(src_h_);
  scale_ = std::min(sx, sy);

  content_w_ = std::min(dst_w_, static_cast<int>(src_w_ * scale_));
  content_h_ = std::min(dst_h_, static_cast<int>(src_h_ * scale_));
  if (content_w_ < 1) content_w_ = 1;
  if (content_h_ < 1) content_h_ = 1;

  pad_x_ = (dst_w_ - content_w_) / 2;
  pad_y_ = (dst_h_ - content_h_) / 2;

  // Разбиение исходных колонок на колонки входа: непрерывное, без дыр.
  col_lo_.resize(content_w_);
  col_hi_.resize(content_w_);
  int cursor = 0;
  for (int x = 0; x < content_w_; ++x) {
    int hi = static_cast<int>((static_cast<long>(x) + 1) * src_w_ / content_w_);
    if (hi <= cursor) hi = cursor + 1;
    if (hi > src_w_) hi = src_w_;
    int lo = cursor;
    if (lo >= src_w_) {
      lo = src_w_ - 1;
      hi = src_w_;
    }
    col_lo_[x] = lo;
    col_hi_[x] = hi;
    cursor = hi;
  }

  row_lo_.resize(content_h_);
  row_hi_.resize(content_h_);
  cursor = 0;
  for (int y = 0; y < content_h_; ++y) {
    int hi = static_cast<int>((static_cast<long>(y) + 1) * src_h_ / content_h_);
    if (hi <= cursor) hi = cursor + 1;
    if (hi > src_h_) hi = src_h_;
    int lo = cursor;
    if (lo >= src_h_) {
      lo = src_h_ - 1;
      hi = src_h_;
    }
    row_lo_[y] = lo;
    row_hi_[y] = hi;
    cursor = hi;
  }
}

void PreprocessRgbaToFloat(const LetterboxPlan& plan, const FrameView& frame, float* dst) {
  const int dst_w = plan.dst_width();
  const int dst_h = plan.dst_height();
  const int cw = plan.content_width();
  const int ch = plan.content_height();
  const int pad_x = plan.pad_x();
  const int pad_y = plan.pad_y();

  std::fill(dst, dst + static_cast<size_t>(dst_w) * dst_h * 3, kPadGray);

  if (frame.data == nullptr || cw <= 0 || ch <= 0 || frame.width <= 0 || frame.height <= 0) {
    return;
  }

  const int src_w = frame.width;
  const int ps = frame.pixel_stride > 0 ? frame.pixel_stride : 4;
  const int rs = frame.row_stride > 0 ? frame.row_stride : src_w * ps;
  const std::vector<int>& col_hi = plan.col_hi();
  const std::vector<int>& row_lo = plan.row_lo();
  const std::vector<int>& row_hi = plan.row_hi();

  // Накопитель по вертикали: сумма средних по строкам для каждой колонки.
  std::vector<float> acc(static_cast<size_t>(cw) * 3);

  for (int y = 0; y < ch; ++y) {
    const int r0 = row_lo[y];
    const int r1 = row_hi[y];
    const int rows = r1 - r0;
    if (rows <= 0) continue;

    std::fill(acc.begin(), acc.end(), 0.f);

    for (int r = r0; r < r1; ++r) {
      const uint8_t* src_row = frame.data + static_cast<size_t>(r) * rs;

      // Горизонтальное усреднение бегущим суммированием: каждый исходный
      // пиксель читается ровно один раз.
      int x = 0;
      int next_end = col_hi[0];
      float sr = 0.f, sg = 0.f, sb = 0.f;
      int cnt = 0;

      for (int sx = 0; sx < src_w; ++sx) {
        const uint8_t* p = src_row + static_cast<size_t>(sx) * ps;
        sr += static_cast<float>(p[0]);
        sg += static_cast<float>(p[1]);
        sb += static_cast<float>(p[2]);
        ++cnt;

        if (sx + 1 >= next_end) {
          const float inv = 1.f / static_cast<float>(cnt);
          acc[static_cast<size_t>(x) * 3 + 0] += sr * inv;
          acc[static_cast<size_t>(x) * 3 + 1] += sg * inv;
          acc[static_cast<size_t>(x) * 3 + 2] += sb * inv;
          sr = 0.f;
          sg = 0.f;
          sb = 0.f;
          cnt = 0;
          ++x;
          if (x < cw) next_end = col_hi[x];
        }
      }

      // Хвост, если разбиение не покрыло всю строку (страховка).
      if (cnt > 0 && x < cw) {
        const float inv = 1.f / static_cast<float>(cnt);
        acc[static_cast<size_t>(x) * 3 + 0] += sr * inv;
        acc[static_cast<size_t>(x) * 3 + 1] += sg * inv;
        acc[static_cast<size_t>(x) * 3 + 2] += sb * inv;
      }
    }

    const float inv_rows = 1.f / (255.f * static_cast<float>(rows));
    float* out = dst + (static_cast<size_t>(pad_y + y) * dst_w + pad_x) * 3;
    for (int x = 0; x < cw; ++x) {
      out[static_cast<size_t>(x) * 3 + 0] = acc[static_cast<size_t>(x) * 3 + 0] * inv_rows;
      out[static_cast<size_t>(x) * 3 + 1] = acc[static_cast<size_t>(x) * 3 + 1] * inv_rows;
      out[static_cast<size_t>(x) * 3 + 2] = acc[static_cast<size_t>(x) * 3 + 2] * inv_rows;
    }
  }
}

namespace {

void NmsPerClass(std::vector<RawDetection>* dets, float threshold) {
  const size_t n = dets->size();
  if (n < 2) return;

  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [dets](int a, int b) {
    return (*dets)[a].confidence > (*dets)[b].confidence;
  });

  std::vector<char> suppressed(n, 0);
  std::vector<RawDetection> selected;
  selected.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    const int idx = order[i];
    if (suppressed[idx]) continue;
    const RawDetection& best = (*dets)[idx];
    selected.push_back(best);

    for (size_t j = i + 1; j < n; ++j) {
      const int other = order[j];
      if (suppressed[other]) continue;
      if ((*dets)[other].class_id != best.class_id) continue;
      if (IoU(best, (*dets)[other]) > threshold) {
        suppressed[other] = 1;
      }
    }
  }

  dets->swap(selected);
}

}  // namespace

void ParseAndNms(const float* output, int dim1, int dim2, const LetterboxPlan& plan, int orig_w,
                 int orig_h, const DetectParams& params, std::vector<RawDetection>* out) {
  out->clear();
  if (output == nullptr || dim1 <= 0 || dim2 <= 0) return;

  const int dst_w = plan.dst_width();
  const float scale = plan.scale();
  const int pad_x = plan.pad_x();
  const int pad_y = plan.pad_y();
  const float fw = static_cast<float>(std::max(1, orig_w));
  const float fh = static_cast<float>(std::max(1, orig_h));

  std::vector<RawDetection> raw;
  raw.reserve(256);

  // Модели в assets (yolo11n_int8 / yolo11s_int8) отдают координаты
  // НОРМИРОВАННЫМИ в 0..1 — это видно по константе-сетке якорей внутри графа
  // (min 0.00625 = 4/640, max 0.99375 = 636/640). Но у чужих экспортов
  // (например, дефолтный ultralytics) те же поля идут в пикселях 0..640,
  // поэтому определяем масштаб один раз по выборке анкеров, а не на каждой
  // детекции: иначе крошечный бокс у левого верхнего угла в пиксельном
  // пространстве был бы ошибочно умножен на 640.
  constexpr int kCoordProbeAnchors = 64;
  auto coord_scale = [&](float sample_max) {
    return sample_max <= 2.f ? static_cast<float>(dst_w) : 1.f;
  };

  auto add = [&](float raw_cx, float raw_cy, float raw_w, float raw_h, float confidence,
                 int class_id, bool custom4, float scale_coord) {
    const float cx = raw_cx * scale_coord;
    const float cy = raw_cy * scale_coord;
    const float w = raw_w * scale_coord;
    const float h = raw_h * scale_coord;

    float x1 = cx - w * 0.5f;
    float y1 = cy - h * 0.5f;
    float x2 = cx + w * 0.5f;
    float y2 = cy + h * 0.5f;

    // Обратный letterbox.
    x1 = (x1 - static_cast<float>(pad_x)) / scale;
    y1 = (y1 - static_cast<float>(pad_y)) / scale;
    x2 = (x2 - static_cast<float>(pad_x)) / scale;
    y2 = (y2 - static_cast<float>(pad_y)) / scale;

    x1 = Clamp(x1, 0.f, fw);
    y1 = Clamp(y1, 0.f, fh);
    x2 = Clamp(x2, 0.f, fw);
    y2 = Clamp(y2, 0.f, fh);

    if (x2 <= x1 || y2 <= y1) return;

    RawDetection d;
    d.x1 = x1;
    d.y1 = y1;
    d.x2 = x2;
    d.y2 = y2;
    d.confidence = confidence;
    d.class_id = class_id;
    d.custom_model = custom4;
    d.enemy = custom4 && std::strncmp(ClassLabel(class_id, true), "Terrorist", 9) == 0;
    raw.push_back(d);
  };

  const bool channels_first = (dim1 <= 32 && dim2 > dim1);

  if (channels_first) {
    // YOLOv8/11: [1, attrs, anchors]
    const int attrs = dim1;
    const int anchors = dim2;
    const int num_classes = attrs - 4;
    if (num_classes <= 0) return;
    const bool custom4 = (num_classes == 4);

    float sample_max = 0.f;
    const int probe = std::min(anchors, kCoordProbeAnchors);
    for (int i = 0; i < probe; ++i) {
      sample_max = std::max(sample_max, std::fabs(output[i]));
      sample_max = std::max(sample_max, std::fabs(output[static_cast<size_t>(anchors) + i]));
      sample_max = std::max(sample_max, std::fabs(output[static_cast<size_t>(2 * anchors) + i]));
      sample_max = std::max(sample_max, std::fabs(output[static_cast<size_t>(3 * anchors) + i]));
    }
    const float scale_coord = coord_scale(sample_max);

    for (int i = 0; i < anchors; ++i) {
      const float cx = output[i];
      const float cy = output[static_cast<size_t>(anchors) + i];
      const float w = output[static_cast<size_t>(2 * anchors) + i];
      const float h = output[static_cast<size_t>(3 * anchors) + i];

      int best_class = 0;
      float best_score = 0.f;
      for (int c = 0; c < num_classes; ++c) {
        const float s = output[static_cast<size_t>(4 + c) * anchors + i];
        if (s > best_score) {
          best_score = s;
          best_class = c;
        }
      }
      if (best_score < params.conf_threshold) continue;

      add(cx, cy, w, h, best_score, best_class, custom4, scale_coord);
    }
  } else {
    // YOLOv5 или YOLOv8/11 rows-last: [1, anchors, attrs]
    const int anchors = dim1;
    const int attrs = dim2;
    if (attrs < 6) return;

    const bool custom_v5 = (attrs == 9);
    const bool custom_no_obj = (attrs == 8);

    float sample_max = 0.f;
    const int probe = std::min(anchors, kCoordProbeAnchors);
    for (int i = 0; i < probe; ++i) {
      const float* row = output + static_cast<size_t>(i) * attrs;
      sample_max = std::max(sample_max, std::fabs(row[0]));
      sample_max = std::max(sample_max, std::fabs(row[1]));
      sample_max = std::max(sample_max, std::fabs(row[2]));
      sample_max = std::max(sample_max, std::fabs(row[3]));
    }
    const float scale_coord = coord_scale(sample_max);

    for (int i = 0; i < anchors; ++i) {
      const float* row = output + static_cast<size_t>(i) * attrs;
      const float cx = row[0];
      const float cy = row[1];
      const float w = row[2];
      const float h = row[3];

      int best_class = 0;
      float confidence = 0.f;
      bool custom4 = false;

      if (custom_no_obj) {
        custom4 = true;
        for (int c = 0; c < 4; ++c) {
          const float s = row[4 + c];
          if (s > confidence) {
            confidence = s;
            best_class = c;
          }
        }
      } else {
        const float objectness = row[4];
        const int num_classes = attrs - 5;
        custom4 = custom_v5 || num_classes == 4;

        if (!custom4 && attrs >= 85) {
          // COCO: objectness * score класса 0 (person).
          best_class = 0;
          confidence = objectness * row[5];
        } else {
          float best_class_score = 0.f;
          for (int c = 0; c < num_classes; ++c) {
            const float s = row[5 + c];
            if (s > best_class_score) {
              best_class_score = s;
              best_class = c;
            }
          }
          confidence = objectness * best_class_score;
        }
      }

      if (confidence < params.conf_threshold) continue;

      add(cx, cy, w, h, confidence, best_class, custom4, scale_coord);
    }
  }

  if (static_cast<int>(raw.size()) > params.max_candidates) {
    // Оставляем самые уверенные.
    std::stable_sort(raw.begin(), raw.end(),
                     [](const RawDetection& a, const RawDetection& b) {
                       return a.confidence > b.confidence;
                     });
    raw.resize(params.max_candidates);
  }

  NmsPerClass(&raw, params.nms_threshold);
  out->swap(raw);
}

bool AverageColorInRegion(const FrameView& frame, float left_frac, float top_frac,
                           float right_frac, float bottom_frac, float* rgb_out) {
  if (frame.data == nullptr || frame.width <= 0 || frame.height <= 0) return false;

  const int ps = frame.pixel_stride > 0 ? frame.pixel_stride : 4;
  const int rs = frame.row_stride > 0 ? frame.row_stride : frame.width * ps;

  int left = static_cast<int>(frame.width * left_frac);
  int top = static_cast<int>(frame.height * top_frac);
  int right = static_cast<int>(frame.width * right_frac);
  int bottom = static_cast<int>(frame.height * bottom_frac);

  left = std::max(0, std::min(left, frame.width - 1));
  top = std::max(0, std::min(top, frame.height - 1));
  right = std::max(left + 1, std::min(right, frame.width));
  bottom = std::max(top + 1, std::min(bottom, frame.height));

  float r = 0.f, g = 0.f, b = 0.f;
  float count = 0.f;
  for (int y = top; y < bottom; ++y) {
    const uint8_t* row = frame.data + static_cast<size_t>(y) * rs;
    for (int x = left; x < right; ++x) {
      const uint8_t* p = row + static_cast<size_t>(x) * ps;
      r += static_cast<float>(p[0]);
      g += static_cast<float>(p[1]);
      b += static_cast<float>(p[2]);
      count += 1.f;
    }
  }

  if (count <= 0.f) return false;
  rgb_out[0] = r / count;
  rgb_out[1] = g / count;
  rgb_out[2] = b / count;
  return true;
}

}  // namespace standoffcv
