#!/usr/bin/env python3
"""Возвращает в native/core/pipeline.{h,cpp} фикс определения единиц координат.

Что делает:
  * добавляет struct ParseStats (max_score / candidates / coord_median / raw_count);
  * заменяет «максимум по выборке анкеров» на медиану по ненулевым значениям —
    максимум ломался на выбросах DFL и давал вечный 0 детекций;
  * заполняет статистику в обеих раскладках выхода (channels-first и rows-last).

Идемпотентно: если правка уже на месте, ничего не меняет.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = os.path.join(ROOT, 'native/core/pipeline.h')
CPP = os.path.join(ROOT, 'native/core/pipeline.cpp')


def patch_header():
    text = open(H, encoding='utf-8').read()
    if 'struct ParseStats' in text:
        return False

    text = text.replace("""// Разбирает выход YOLO и сразу делает NMS (по классам, как в оригинале).""",
"""// Диагностика разбора: позволяет увидеть, что модель отдала, даже когда
// после порога не осталось ни одной детекции.
struct ParseStats {
  float max_score = 0.f;     // лучшая оценка класса до порога
  int candidates = 0;        // анкеров с оценкой >= kDiagLowConf
  float coord_median = 0.f;  // медиана |cx,cy,w,h| по ненулевым (единицы координат)
  int raw_count = 0;         // боксов после порога, до NMS
};

// Разбирает выход YOLO и сразу делает NMS (по классам, как в оригинале).""")

    text = text.replace("""void ParseAndNms(const float* output, int dim1, int dim2, const LetterboxPlan& plan,
                 int orig_w, int orig_h, const DetectParams& params,
                 std::vector<RawDetection>* out);""",
"""void ParseAndNms(const float* output, int dim1, int dim2, const LetterboxPlan& plan,
                 int orig_w, int orig_h, const DetectParams& params,
                 std::vector<RawDetection>* out, ParseStats* stats = nullptr);""")
    open(H, 'w', encoding='utf-8').write(text)
    return True


def patch_cpp():
    text = open(CPP, encoding='utf-8').read()
    if 'coord_scale_from' in text:
        return False

    text = text.replace("""void ParseAndNms(const float* output, int dim1, int dim2, const LetterboxPlan& plan, int orig_w,
                 int orig_h, const DetectParams& params, std::vector<RawDetection>* out) {""",
"""void ParseAndNms(const float* output, int dim1, int dim2, const LetterboxPlan& plan, int orig_w,
                 int orig_h, const DetectParams& params, std::vector<RawDetection>* out,
                 ParseStats* stats) {""")

    text = text.replace("""  constexpr int kCoordProbeAnchors = 64;
  auto coord_scale = [&](float sample_max) {
    return sample_max <= 2.f ? static_cast<float>(dst_w) : 1.f;
  };""",
"""  constexpr int kCoordProbeAnchors = 64;
  constexpr float kDiagLowConf = 0.05f;

  // Единицы координат определяем по МЕДИАНЕ модулей выборки анкеров, а не по
  // максимуму: DFL-выход даёт редкие выбросы в десятки, и один такой выброс
  // переключал весь кадр в «пиксельный» режим — нормированные боксы
  // схлопывались в точку и отсеивались (вечный det:0).
  // Медиана по всем значениям тоже не годится: у разреженного выхода
  // большинство анкеров нулевые и медиана уезжает в 0.
  struct CoordScale {
    float scale = 1.f;
    float median = 0.f;
  };
  auto coord_scale_from = [&](std::vector<float>& mags) -> CoordScale {
    std::vector<float> nonzero;
    nonzero.reserve(mags.size());
    for (float v : mags) {
      if (v > 1e-6f) nonzero.push_back(v);
    }
    CoordScale result;
    if (nonzero.empty()) {
      result.scale = static_cast<float>(dst_w);
      result.median = 0.f;
      return result;
    }
    const size_t mid = nonzero.size() / 2;
    std::nth_element(nonzero.begin(), nonzero.begin() + static_cast<long>(mid), nonzero.end());
    result.median = nonzero[mid];
    result.scale = result.median <= 2.f ? static_cast<float>(dst_w) : 1.f;
    return result;
  };
  CoordScale cs;
  float diag_max_score = 0.f;
  int diag_candidates = 0;""")

    # --- channels-first: сбор выборки + статистика
    text = text.replace("""    float sample_max = 0.f;
    const int probe = std::min(anchors, kCoordProbeAnchors);
    for (int i = 0; i < probe; ++i) {
      sample_max = std::max(sample_max, std::fabs(output[i]));
      sample_max = std::max(sample_max, std::fabs(output[static_cast<size_t>(anchors) + i]));
      sample_max = std::max(sample_max, std::fabs(output[static_cast<size_t>(2 * anchors) + i]));
      sample_max = std::max(sample_max, std::fabs(output[static_cast<size_t>(3 * anchors) + i]));
    }
    const float scale_coord = coord_scale(sample_max);
""",
"""    std::vector<float> mags;
    const int probe = std::min(anchors, kCoordProbeAnchors);
    mags.reserve(static_cast<size_t>(probe) * 4);
    for (int i = 0; i < probe; ++i) {
      mags.push_back(std::fabs(output[i]));
      mags.push_back(std::fabs(output[static_cast<size_t>(anchors) + i]));
      mags.push_back(std::fabs(output[static_cast<size_t>(2 * anchors) + i]));
      mags.push_back(std::fabs(output[static_cast<size_t>(3 * anchors) + i]));
    }
    cs = coord_scale_from(mags);
    const float scale_coord = cs.scale;
""")

    text = text.replace("""        if (s > best_score) {
          best_score = s;
          best_class = c;
        }
      }
      if (best_score < params.conf_threshold) continue;

      add(cx, cy, w, h, best_score, best_class, custom4, scale_coord);""",
"""        if (s > best_score) {
          best_score = s;
          best_class = c;
        }
      }
      if (best_score > diag_max_score) diag_max_score = best_score;
      if (best_score >= kDiagLowConf) ++diag_candidates;
      if (best_score < params.conf_threshold) continue;

      add(cx, cy, w, h, best_score, best_class, custom4, scale_coord);""")

    # --- rows-last: сбор выборки + статистика
    text = text.replace("""    float sample_max = 0.f;
    const int probe = std::min(anchors, kCoordProbeAnchors);
    for (int i = 0; i < probe; ++i) {
      const float* row = output + static_cast<size_t>(i) * attrs;
      sample_max = std::max(sample_max, std::fabs(row[0]));
      sample_max = std::max(sample_max, std::fabs(row[1]));
      sample_max = std::max(sample_max, std::fabs(row[2]));
      sample_max = std::max(sample_max, std::fabs(row[3]));
    }
    const float scale_coord = coord_scale(sample_max);
""",
"""    std::vector<float> mags;
    const int probe = std::min(anchors, kCoordProbeAnchors);
    mags.reserve(static_cast<size_t>(probe) * 4);
    for (int i = 0; i < probe; ++i) {
      const float* row = output + static_cast<size_t>(i) * attrs;
      mags.push_back(std::fabs(row[0]));
      mags.push_back(std::fabs(row[1]));
      mags.push_back(std::fabs(row[2]));
      mags.push_back(std::fabs(row[3]));
    }
    cs = coord_scale_from(mags);
    const float scale_coord = cs.scale;
""")

    text = text.replace("""      if (confidence < params.conf_threshold) continue;

      add(cx, cy, w, h, confidence, best_class, custom4, scale_coord);""",
"""      if (confidence > diag_max_score) diag_max_score = confidence;
      if (confidence >= kDiagLowConf) ++diag_candidates;
      if (confidence < params.conf_threshold) continue;

      add(cx, cy, w, h, confidence, best_class, custom4, scale_coord);""")

    # --- запись статистики до обрезки по max_candidates
    text = text.replace("""  if (static_cast<int>(raw.size()) > params.max_candidates) {""",
"""  if (stats != nullptr) {
    stats->max_score = diag_max_score;
    stats->candidates = diag_candidates;
    stats->coord_median = cs.median;
    stats->raw_count = static_cast<int>(raw.size());
  }

  if (static_cast<int>(raw.size()) > params.max_candidates) {""")

    if '#include <algorithm>' not in text:
        text = text.replace('#include "core/pipeline.h"',
                            '#include <algorithm>\n\n#include "core/pipeline.h"', 1)
    open(CPP, 'w', encoding='utf-8').write(text)
    return True


def main():
    changed = False
    changed |= patch_header()
    changed |= patch_cpp()
    cpp = open(CPP, encoding='utf-8').read()
    ok = ('coord_scale_from' in cpp and 'diag_max_score' in cpp and
          'struct ParseStats' in open(H, encoding='utf-8').read())
    print('* pipeline-фикс: ' + ('применён' if changed else 'уже был') +
          ' | проверка: ' + ('OK' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
