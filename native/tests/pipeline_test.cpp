// Хостовые тесты нативного ядра (не входят в Android-сборку).
//
// Собираются обычным g++:
//   g++ -std=c++17 -O2 -I app/src/main/cpp app/src/main/cpp/tests/pipeline_test.cpp
//       app/src/main/cpp/core/pipeline.cpp -o /tmp/pipeline_test && /tmp/pipeline_test
//
// Проверяем ровно то, что ломается чаще всего: геометрию letterbox, честность
// усреднения пикселей, разбор выхода YOLO в обеих раскладках и NMS.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#include "core/pipeline.h"

using namespace standoffcv;

namespace {

int g_failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::printf("  FAIL: %s\n", what);
    ++g_failures;
  }
}

void CheckNear(float actual, float expected, float eps, const char* what) {
  if (std::fabs(actual - expected) > eps) {
    std::printf("  FAIL: %s (got %.6f, expected %.6f)\n", what, actual, expected);
    ++g_failures;
  }
}

std::vector<uint8_t> MakeFrame(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
  std::vector<uint8_t> data(static_cast<size_t>(w) * h * 4);
  for (size_t i = 0; i < data.size(); i += 4) {
    data[i] = r;
    data[i + 1] = g;
    data[i + 2] = b;
    data[i + 3] = 255;
  }
  return data;
}

// Эталонное усреднение "в лоб": полный перебор всех исходных пикселей,
// попадающих в данный пиксель входа.
std::vector<float> ReferenceAreaAverage(const std::vector<uint8_t>& src, int w, int h, int dst_w,
                                         int dst_h) {
  std::vector<float> out(static_cast<size_t>(dst_w) * dst_h * 3, 0.f);
  const float scale = std::min(static_cast<float>(dst_w) / w, static_cast<float>(dst_h) / h);
  const int cw = std::min(dst_w, static_cast<int>(w * scale));
  const int ch = std::min(dst_h, static_cast<int>(h * scale));
  const int pad_x = (dst_w - cw) / 2;
  const int pad_y = (dst_h - ch) / 2;

  for (int y = 0; y < ch; ++y) {
    const double sy0 = y * static_cast<double>(h) / ch;
    const double sy1 = (y + 1) * static_cast<double>(h) / ch;
    for (int x = 0; x < cw; ++x) {
      const double sx0 = x * static_cast<double>(w) / cw;
      const double sx1 = (x + 1) * static_cast<double>(w) / cw;
      double acc[3] = {0, 0, 0};
      double weight = 0;
      for (int sy = static_cast<int>(std::floor(sy0)); sy < static_cast<int>(std::ceil(sy1)); ++sy) {
        if (sy < 0 || sy >= h) continue;
        const double wy = std::min(sy1, static_cast<double>(sy) + 1.0) - std::max(sy0, static_cast<double>(sy));
        if (wy <= 0) continue;
        for (int sx = static_cast<int>(std::floor(sx0)); sx < static_cast<int>(std::ceil(sx1)); ++sx) {
          if (sx < 0 || sx >= w) continue;
          const double wx = std::min(sx1, static_cast<double>(sx) + 1.0) - std::max(sx0, static_cast<double>(sx));
          if (wx <= 0) continue;
          const double ww = wx * wy;
          const size_t idx = (static_cast<size_t>(sy) * w + sx) * 4;
          acc[0] += ww * src[idx];
          acc[1] += ww * src[idx + 1];
          acc[2] += ww * src[idx + 2];
          weight += ww;
        }
      }
      const size_t dst_idx = (static_cast<size_t>(pad_y + y) * dst_w + pad_x + x) * 3;
      for (int c = 0; c < 3; ++c) {
        out[dst_idx + c] = static_cast<float>(acc[c] / weight / 255.0);
      }
    }
  }
  return out;
}

void TestLetterboxPlan() {
  std::printf("LetterboxPlan\n");
  LetterboxPlan plan;
  plan.Build(2400, 1080, 640, 640);
  CheckNear(plan.scale(), 640.f / 2400.f, 1e-6f, "scale");
  Check(plan.content_width() == 640, "content width == 640");
  Check(plan.content_height() == 288, "content height == 288");
  Check(plan.pad_x() == 0, "pad x == 0");
  Check(plan.pad_y() == 176, "pad y == 176");

  // Разбиение должно быть непрерывным и покрывать весь кадр.
  int cursor = 0;
  bool ok = true;
  for (size_t i = 0; i < plan.col_lo().size(); ++i) {
    if (plan.col_lo()[i] != cursor) ok = false;
    if (plan.col_hi()[i] <= plan.col_lo()[i]) ok = false;
    cursor = plan.col_hi()[i];
  }
  Check(ok && cursor == 2400, "columns partition the frame");
}

void TestPreprocessSolid() {
  std::printf("Preprocess: solid color\n");
  const int w = 2400, h = 1080, dst = 640;
  const auto pixels = MakeFrame(w, h, 255, 0, 0);

  LetterboxPlan plan;
  plan.Build(w, h, dst, dst);
  FrameView frame{pixels.data(), w, h, w * 4, 4};

  std::vector<float> out(static_cast<size_t>(dst) * dst * 3);
  PreprocessRgbaToFloat(plan, frame, out.data());

  // Внутри контента — чистый красный.
  const size_t center = ((static_cast<size_t>(320) * dst) + 320) * 3;
  CheckNear(out[center + 0], 1.0f, 1e-4f, "content red");
  CheckNear(out[center + 1], 0.0f, 1e-4f, "content green");
  CheckNear(out[center + 2], 0.0f, 1e-4f, "content blue");

  // Padding — серый 114/255.
  const size_t pad = 0;  // (0, 0) — это padding сверху
  CheckNear(out[pad + 0], 114.f / 255.f, 1e-5f, "pad gray r");
  CheckNear(out[pad + 1], 114.f / 255.f, 1e-5f, "pad gray g");
  CheckNear(out[pad + 2], 114.f / 255.f, 1e-5f, "pad gray b");
}

void TestPreprocessAgainstReference() {
  std::printf("Preprocess: against brute-force area average\n");
  const int w = 800, h = 360, dst = 640;
  // Плавный градиент без перехода через 0: иначе полупиксельное смещение
  // окна усреднения даёт ложные "огромные" расхождения на разрыве.
  std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * 4);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t idx = (static_cast<size_t>(y) * w + x) * 4;
      pixels[idx + 0] = static_cast<uint8_t>(x * 255.0 / w);
      pixels[idx + 1] = static_cast<uint8_t>(y * 255.0 / h);
      pixels[idx + 2] = static_cast<uint8_t>((x + y) * 127.0 / w);
      pixels[idx + 3] = 255;
    }
  }

  LetterboxPlan plan;
  plan.Build(w, h, dst, dst);
  FrameView frame{pixels.data(), w, h, w * 4, 4};

  std::vector<float> out(static_cast<size_t>(dst) * dst * 3);
  PreprocessRgbaToFloat(plan, frame, out.data());
  const auto reference = ReferenceAreaAverage(pixels, w, h, dst, dst);

  // Сравниваем только контентную область: padding в эталоне не заполнен.
  const int cw = plan.content_width();
  const int ch = plan.content_height();
  const int pad_x = plan.pad_x();
  const int pad_y = plan.pad_y();
  float max_diff = 0.f;
  for (int y = 0; y < ch; ++y) {
    for (int x = 0; x < cw; ++x) {
      const size_t idx = (static_cast<size_t>(pad_y + y) * dst + pad_x + x) * 3;
      for (int c = 0; c < 3; ++c) {
        max_diff = std::max(max_diff, std::fabs(out[idx + c] - reference[idx + c]));
      }
    }
  }
  std::printf("  max abs diff vs reference: %.5f\n", max_diff);
  Check(max_diff < 0.01f, "preprocess matches area average");
}

void TestPreprocessEdgeAlignment() {
  std::printf("Preprocess: edge alignment\n");
  // Вертикальная граница: левая половина чёрная, правая белая.
  // Если окно усреднения смещено, край "размажется" сильнее, чем должен.
  const int w = 800, h = 360, dst = 640;
  std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * 4, 0);
  for (int y = 0; y < h; ++y) {
    for (int x = 400; x < w; ++x) {
      const size_t idx = (static_cast<size_t>(y) * w + x) * 4;
      pixels[idx + 0] = 255;
      pixels[idx + 1] = 255;
      pixels[idx + 2] = 255;
      pixels[idx + 3] = 255;
    }
  }

  LetterboxPlan plan;
  plan.Build(w, h, dst, dst);
  FrameView frame{pixels.data(), w, h, w * 4, 4};
  std::vector<float> out(static_cast<size_t>(dst) * dst * 3);
  PreprocessRgbaToFloat(plan, frame, out.data());

  // Граница исходника x=400 попадает в колонку входа floor(400/1.25) = 320.
  const int y_mid = plan.pad_y() + plan.content_height() / 2;
  const size_t left_idx = (static_cast<size_t>(y_mid) * dst + 319) * 3;
  const size_t right_idx = (static_cast<size_t>(y_mid) * dst + 320) * 3;
  std::printf("  left of edge=%.4f, edge column=%.4f, right of edge=%.4f\n", out[left_idx],
              out[right_idx], out[right_idx + 3 * 1]);
  Check(out[left_idx] < 0.02f, "column before edge is dark");
  Check(out[right_idx] > 0.98f, "column at edge is bright");
}

void TestParseChannelsFirst() {
  std::printf("Parse: [1, attrs, anchors]\n");
  // attrs = 8 (4 класса), anchors = 20.
  constexpr int kAnchors = 20;
  std::vector<float> out(8 * kAnchors, 0.f);
  auto set = [&](int attr, int anchor, float value) {
    out[static_cast<size_t>(attr) * kAnchors + anchor] = value;
  };

  // Якорь 0: класс 0 (Terrorist), уверенность 0.9, бокс 100..200 по x, 100..300 по y.
  set(0, 0, 150.f); set(1, 0, 200.f); set(2, 0, 100.f); set(3, 0, 200.f);
  set(4, 0, 0.9f);
  // Якорь 1: тот же класс, сильно перекрывается — должен быть выбит NMS.
  set(0, 1, 155.f); set(1, 1, 205.f); set(2, 1, 100.f); set(3, 1, 200.f);
  set(4, 1, 0.8f);
  // Якорь 2: другой класс (Counter-Terrorist) — остаётся.
  set(0, 2, 400.f); set(1, 2, 400.f); set(2, 2, 50.f); set(3, 2, 50.f);
  set(5, 2, 0.7f);

  LetterboxPlan plan;
  plan.Build(640, 640, 640, 640);
  DetectParams params;
  params.conf_threshold = 0.25f;
  params.nms_threshold = 0.45f;

  std::vector<RawDetection> dets;
  ParseAndNms(out.data(), 8, kAnchors, plan, 640, 640, params, &dets);

  Check(dets.size() == 2, "two detections survive NMS");
  if (dets.size() == 2) {
    Check(dets[0].class_id == 0, "first is class 0");
    Check(dets[0].enemy, "class 0 is enemy");
    Check(dets[1].class_id == 1, "second is class 1");
    Check(!dets[1].enemy, "class 1 is not enemy");
    CheckNear(dets[0].x1, 100.f, 1e-3f, "x1");
    CheckNear(dets[0].y1, 100.f, 1e-3f, "y1");
    CheckNear(dets[0].x2, 200.f, 1e-3f, "x2");
    CheckNear(dets[0].y2, 300.f, 1e-3f, "y2");
  }
}

void TestParseRowsLast() {
  std::printf("Parse: [1, anchors, attrs]\n");
  // attrs = 8 (xywh + 4 класса, без objectness), anchors = 20.
  constexpr int kAnchors = 20;
  std::vector<float> out(kAnchors * 8, 0.f);
  auto set = [&](int anchor, int attr, float value) {
    out[static_cast<size_t>(anchor) * 8 + attr] = value;
  };

  set(0, 0, 100.f); set(0, 1, 100.f); set(0, 2, 40.f); set(0, 3, 40.f);
  set(0, 4, 0.95f);  // класс 0 = Terrorist
  set(1, 0, 500.f); set(1, 1, 500.f); set(1, 2, 20.f); set(1, 3, 20.f);
  set(1, 7, 0.60f);  // класс 3 = Counter-Terrorist Head

  LetterboxPlan plan;
  plan.Build(640, 640, 640, 640);
  DetectParams params;
  params.conf_threshold = 0.25f;

  std::vector<RawDetection> dets;
  ParseAndNms(out.data(), kAnchors, 8, plan, 640, 640, params, &dets);
  Check(dets.size() == 2, "two detections");
  if (dets.size() == 2) {
    Check(dets[0].class_id == 0 && dets[0].enemy, "det0 is Terrorist");
    Check(dets[1].class_id == 3 && !dets[1].enemy, "det1 is CT head");
  }
}

void TestNormalizedCoordinates() {
  std::printf("Parse: normalized coordinates\n");
  constexpr int kAnchors = 20;
  std::vector<float> out(8 * kAnchors, 0.f);
  auto set = [&](int attr, int anchor, float value) {
    out[static_cast<size_t>(attr) * kAnchors + anchor] = value;
  };
  // Координаты в 0..1 — должны быть домножены на размер входа.
  set(0, 0, 0.5f); set(1, 0, 0.5f); set(2, 0, 0.2f); set(3, 0, 0.2f); set(4, 0, 0.9f);

  LetterboxPlan plan;
  plan.Build(640, 640, 640, 640);
  DetectParams params;
  std::vector<RawDetection> dets;
  ParseAndNms(out.data(), 8, kAnchors, plan, 640, 640, params, &dets);
  Check(dets.size() == 1, "one detection");
  if (dets.size() == 1) {
    // cx=0.5 -> 320 px, w=0.2 -> 128 px => 320 +- 64 = 256..384
    CheckNear(dets[0].x1, 256.f, 1e-2f, "normalized x1 scaled");
    CheckNear(dets[0].x2, 384.f, 1e-2f, "normalized x2 scaled");
    CheckNear(dets[0].y1, 256.f, 1e-2f, "normalized y1 scaled");
    CheckNear(dets[0].y2, 384.f, 1e-2f, "normalized y2 scaled");
  }
}

// Тот же бокс, но координаты в ПИКСЕЛЯХ 0..640 (дефолтный экспорт ultralytics).
// Результат обязан совпасть с нормированным вариантом — иначе масштаб
// определяется неверно и боксы уедут в 640 раз.
void TestPixelCoordinates() {
  std::printf("Parse: pixel coordinates (0..640)\n");
  constexpr int kAnchors = 20;
  std::vector<float> out(8 * kAnchors, 0.f);
  auto set = [&](int attr, int anchor, float value) {
    out[static_cast<size_t>(attr) * kAnchors + anchor] = value;
  };
  set(0, 0, 320.f); set(1, 0, 320.f); set(2, 0, 128.f); set(3, 0, 128.f); set(4, 0, 0.9f);

  LetterboxPlan plan;
  plan.Build(640, 640, 640, 640);
  DetectParams params;
  std::vector<RawDetection> dets;
  ParseAndNms(out.data(), 8, kAnchors, plan, 640, 640, params, &dets);
  Check(dets.size() == 1, "one detection");
  if (dets.size() == 1) {
    CheckNear(dets[0].x1, 256.f, 1e-2f, "pixel x1 not rescaled");
    CheckNear(dets[0].x2, 384.f, 1e-2f, "pixel x2 not rescaled");
    CheckNear(dets[0].y1, 256.f, 1e-2f, "pixel y1 not rescaled");
    CheckNear(dets[0].y2, 384.f, 1e-2f, "pixel y2 not rescaled");
  }
}

// Крошечный бокс у левого верхнего угла в пиксельном пространстве:
// все четыре координаты < 2 px. Раньше эвристика "на каждую детекцию"
// приняла бы их за нормированные и умножила на 640.
void TestSmallPixelBoxNotRescaled() {
  std::printf("Parse: tiny pixel box not mistaken for normalized\n");
  constexpr int kAnchors = 20;
  std::vector<float> out(8 * kAnchors, 0.f);
  auto set = [&](int attr, int anchor, float value) {
    out[static_cast<size_t>(attr) * kAnchors + anchor] = value;
  };
  // Один заведомо пиксельный анкер задаёт масштаб для всего кадра.
  set(0, 1, 320.f); set(1, 1, 320.f); set(2, 1, 200.f); set(3, 1, 200.f); set(4, 1, 0.5f);
  // А это — крошечный бокс 1x1 px в углу.
  set(0, 0, 1.f); set(1, 0, 1.f); set(2, 0, 1.f); set(3, 0, 1.f); set(4, 0, 0.9f);

  LetterboxPlan plan;
  plan.Build(640, 640, 640, 640);
  DetectParams params;
  params.nms_threshold = 0.9f;
  std::vector<RawDetection> dets;
  ParseAndNms(out.data(), 8, kAnchors, plan, 640, 640, params, &dets);
  bool found_small = false;
  for (const auto& d : dets) {
    if (std::fabs(d.confidence - 0.9f) < 1e-3f) {
      found_small = true;
      Check(d.x2 - d.x1 <= 2.f, "tiny box stays tiny");
    }
  }
  Check(found_small, "tiny box present");
}

void TestAverageColor() {
  std::printf("HUD average color\n");
  const int w = 1000, h = 500;
  const auto pixels = MakeFrame(w, h, 10, 20, 200);
  FrameView frame{pixels.data(), w, h, w * 4, 4};
  float rgb[3] = {0, 0, 0};
  Check(AverageColorInRegion(frame, 0.37f, 0.959f, 0.425f, 0.970f, rgb), "region sampled");
  CheckNear(rgb[0], 10.f, 1e-3f, "avg r");
  CheckNear(rgb[1], 20.f, 1e-3f, "avg g");
  CheckNear(rgb[2], 200.f, 1e-3f, "avg b");
}

void TestNmsPerClass() {
  std::printf("NMS: per class\n");
  constexpr int kAnchors = 20;
  std::vector<float> out(kAnchors * 8, 0.f);
  auto set = [&](int anchor, int attr, float value) {
    out[static_cast<size_t>(anchor) * 8 + attr] = value;
  };
  // Два одинаковых класса 0 с почти одинаковыми боксами.
  set(0, 0, 100.f); set(0, 1, 100.f); set(0, 2, 50.f); set(0, 3, 50.f); set(0, 4, 0.9f);
  set(1, 0, 102.f); set(1, 1, 102.f); set(1, 2, 50.f); set(1, 3, 50.f); set(1, 4, 0.8f);
  // Тот же бокс, но класс 1 — подавляться не должен.
  set(2, 0, 101.f); set(2, 1, 101.f); set(2, 2, 50.f); set(2, 3, 50.f); set(2, 5, 0.7f);
  // Совсем другой бокс класса 0 — остаётся.
  set(3, 0, 400.f); set(3, 1, 400.f); set(3, 2, 30.f); set(3, 3, 30.f); set(3, 4, 0.6f);

  LetterboxPlan plan;
  plan.Build(640, 640, 640, 640);
  DetectParams params;
  std::vector<RawDetection> dets;
  ParseAndNms(out.data(), kAnchors, 8, plan, 640, 640, params, &dets);
  Check(dets.size() == 3, "three detections after per-class NMS");
}

}  // namespace

int main() {
  TestLetterboxPlan();
  TestPreprocessSolid();
  TestPreprocessAgainstReference();
  TestPreprocessEdgeAlignment();
  TestParseChannelsFirst();
  TestParseRowsLast();
  TestNormalizedCoordinates();
  TestPixelCoordinates();
  TestSmallPixelBoxNotRescaled();
  TestAverageColor();
  TestNmsPerClass();

  if (g_failures == 0) {
    std::printf("\nALL TESTS PASSED\n");
    return 0;
  }
  std::printf("\n%d FAILURES\n", g_failures);
  return 1;
}
