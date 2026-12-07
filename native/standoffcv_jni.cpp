// JNI-мост StandoffCV.
//
// Наружу отдаём ровно три вещи:
//   * nativeCreate / nativeRelease — жизненный цикл движка (модель + интерпретатор);
//   * nativeOutputShape           — форма выхода модели;
//   * nativeDetect                — весь кадр целиком: препроцесс + инференс +
//                                   разбор + NMS + HUD, без единого объекта в Java.
//
// Кадр приходит прямо из буфера ImageReader (direct ByteBuffer), результаты
// пишутся в заранее выделенный direct FloatBuffer — аллокаций на кадр нет.

#include <android/log.h>
#include <jni.h>

#include <cmath>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "core/pipeline.h"
#include "core/tflite_runner.h"

using namespace standoffcv;

namespace {

constexpr const char* kTag = "StandoffCV";
// Подставляется из CMakeLists.txt; значение по умолчанию нужно, чтобы файл
// компилировался и вне Gradle-сборки (например, при быстрой проверке синтаксиса).
#ifndef STANDOFFCV_TFLITE_VERSION
#define STANDOFFCV_TFLITE_VERSION "unknown"
#endif

constexpr int kFloatsPerDetection = 7;  // x1, y1, x2, y2, conf, classId, flags
constexpr int kMetaFloats = 20;         // см. раскладку в NativeBridge.kt (META_FLOATS)

// Биты flags.
constexpr int kFlagEnemy = 1;   // T-класс (красный)
constexpr int kFlagCustom = 2;  // кастомная 4-классовая модель

std::string g_last_error;

struct Engine {
  TfliteRunner runner;
  LetterboxPlan plan;
  std::vector<RawDetection> detections;
  std::vector<float> input;
  float hud[3] = {0.f, 0.f, 0.f};
  bool hud_valid = false;
  int frame_w = 0;
  int frame_h = 0;
};

Engine* FromHandle(jlong handle) {
  if (handle == 0) return nullptr;
  return reinterpret_cast<Engine*>(handle);
}

std::string JStringToUtf(JNIEnv* env, jstring value) {
  if (value == nullptr) return std::string();
  const char* chars = env->GetStringUTFChars(value, nullptr);
  if (chars == nullptr) return std::string();
  std::string out(chars);
  env->ReleaseStringUTFChars(value, chars);
  return out;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_com_standoffcv_detection_NativeBridge_nativeCreate(
    JNIEnv* env, jclass /* clazz */, jstring model_path, jint backend, jint num_threads,
    jstring cache_dir, jstring model_token, jint input_size) {
  // input_size приходит из настроек, но размер входа всегда берём из самой
  // модели: если модель пересжали в 320, настройка 640 дала бы мусор.
  (void)input_size;

  const std::string path = JStringToUtf(env, model_path);
  const std::string cache = JStringToUtf(env, cache_dir);
  const std::string token = JStringToUtf(env, model_token);

  auto* engine = new Engine();

  std::string error;
  const bool ok = engine->runner.Load(path, static_cast<Backend>(backend),
                                      static_cast<int>(num_threads), cache, token, &error);
  if (!ok) {
    g_last_error = error;
    delete engine;
    return 0;
  }

  // Размер входа берём из самой модели, а не из настроек.
  const int in_w = engine->runner.input_width();
  const int in_h = engine->runner.input_height();
  engine->input.assign(static_cast<size_t>(in_w) * in_h * 3, 0.f);
  engine->plan.Build(in_w, in_h, in_w, in_h);

  g_last_error.clear();
  return reinterpret_cast<jlong>(engine);
}

JNIEXPORT jintArray JNICALL Java_com_standoffcv_detection_NativeBridge_nativeOutputShape(
    JNIEnv* env, jclass /* clazz */, jlong handle) {
  Engine* engine = FromHandle(handle);
  if (engine == nullptr) return env->NewIntArray(0);

  jint values[4] = {1, engine->runner.out_dim1(), engine->runner.out_dim2(),
                    engine->runner.input_width()};
  jintArray array = env->NewIntArray(4);
  if (array != nullptr) {
    env->SetIntArrayRegion(array, 0, 4, values);
  }
  return array;
}

JNIEXPORT jstring JNICALL Java_com_standoffcv_detection_NativeBridge_nativeBackendName(
    JNIEnv* env, jclass /* clazz */, jlong handle) {
  Engine* engine = FromHandle(handle);
  return env->NewStringUTF(engine != nullptr ? engine->runner.backend_name() : "none");
}

JNIEXPORT jint JNICALL Java_com_standoffcv_detection_NativeBridge_nativeDetect(
    JNIEnv* env, jclass /* clazz */, jlong handle, jobject src, jint width, jint height,
    jint row_stride, jint pixel_stride, jfloat conf_threshold, jfloat nms_threshold,
    jobject results, jobject meta) {
  // Мета-буфер берём ПЕРВЫМ: диагностика должна доехать до Java даже тогда,
  // когда кадр отвергнут на входе (иначе в оверлее снова будут одни нули и
  // будет непонятно, кто виноват).
  auto* meta_floats = static_cast<float*>(env->GetDirectBufferAddress(meta));
  // GetDirectBufferCapacity считает БАЙТЫ только для ByteBuffer. Для
  // типизированной вьюхи (FloatBuffer, полученный из asFloatBuffer()) тот же
  // вызов возвращает число ЭЛЕМЕНТОВ. Из-за деления на sizeof(float) ёмкость
  // мета-буфера выглядела как 6 float вместо 24, проверка ниже не проходила,
  // и кадр отвергался ДО разбора — без таймингов, без диагностики, с нулём
  // детекций. Теперь Java передаёт ByteBuffer, а на всякий случай при
  // неположительной ёмкости считаем её достаточной.
  const jlong meta_bytes = meta != nullptr ? env->GetDirectBufferCapacity(meta) : 0;
  const jlong meta_capacity_floats =
      meta_bytes > 0 ? meta_bytes / static_cast<jlong>(sizeof(float))
                     : static_cast<jlong>(kMetaFloats);
  const bool meta_ok = (meta_floats != nullptr && meta_capacity_floats >= kMetaFloats);

  // Отказ на входе: пишем нули + код ошибки в meta[16].
  auto fail = [&](int code) {
    // Дублируем в logcat: если адрес мета-буфера недоступен, записать код
    // некуда, и это единственный способ увидеть причину.
    __android_log_print(ANDROID_LOG_ERROR, kTag, "detect fail code=%d err=%s", code,
                        g_last_error.c_str());
    if (meta_ok) {
      for (int i = 3; i < kMetaFloats; ++i) meta_floats[i] = 0.f;
      meta_floats[7] = -1.f;
      meta_floats[16] = static_cast<float>(code);
    }
    return 0;
  };

  Engine* engine = FromHandle(handle);
  if (engine == nullptr) {
    g_last_error = "engine handle is null";
    return fail(5);
  }
  if (!meta_ok) {
    g_last_error = "meta buffer is not direct or too small";
    return fail(6);
  }

  auto* src_buffer = static_cast<const uint8_t*>(env->GetDirectBufferAddress(src));
  const jlong src_capacity = env->GetDirectBufferCapacity(src);
  if (src_buffer == nullptr || src_capacity <= 0) {
    g_last_error = "source buffer is not direct";
    return fail(2);
  }

  auto* out_floats = static_cast<float*>(env->GetDirectBufferAddress(results));
  const jlong out_bytes = results != nullptr ? env->GetDirectBufferCapacity(results) : 0;
  const jlong out_capacity_floats =
      out_bytes > 0 ? out_bytes / static_cast<jlong>(sizeof(float))
                    : static_cast<jlong>(kFloatsPerDetection) * 64;
  if (out_floats == nullptr) {
    g_last_error = "result buffer is not direct";
    return fail(3);
  }

  const int w = static_cast<int>(width);
  const int h = static_cast<int>(height);
  if (w <= 0 || h <= 0) {
    g_last_error = "bad frame size";
    return fail(4);
  }

  FrameView frame;
  frame.data = src_buffer;
  frame.width = w;
  frame.height = h;
  frame.row_stride = static_cast<int>(row_stride);
  frame.pixel_stride = static_cast<int>(pixel_stride);

  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  const int64_t t0 = static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;

  if (!engine->plan.Matches(w, h)) {
    engine->plan.Build(w, h, engine->runner.input_width(), engine->runner.input_height());
  }

  // --- Препроцесс: letterbox + RGB float прямо из буфера кадра ---
  PreprocessRgbaToFloat(engine->plan, frame, engine->input.data(),
                        engine->runner.input_channels_first());
  clock_gettime(CLOCK_MONOTONIC, &ts);
  const int64_t t1 = static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
  const double pre_ms = static_cast<double>(t1 - t0) / 1e6;

  // --- Инференс ---
  std::string error;
  if (!engine->runner.Invoke(engine->input.data(), &error)) {
    g_last_error = error;
    __android_log_print(ANDROID_LOG_ERROR, kTag, "%s", error.c_str());
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const int64_t t2 = static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
    if (meta_ok) {
      for (int i = 5; i < kMetaFloats; ++i) meta_floats[i] = 0.f;
      meta_floats[3] = static_cast<float>(pre_ms);
      meta_floats[4] = static_cast<float>(static_cast<double>(t2 - t1) / 1e6);
      meta_floats[6] = meta_floats[3] + meta_floats[4];
      meta_floats[7] = -1.f;
      meta_floats[16] = 1.f;  // инференс упал
    }
    return 0;
  }
  clock_gettime(CLOCK_MONOTONIC, &ts);
  const int64_t t2 = static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;

  // --- Разбор + NMS ---
  DetectParams params;
  params.conf_threshold = conf_threshold;
  params.nms_threshold = nms_threshold;
  ParseStats parse_stats;
  ParseAndNms(engine->runner.output_data(), engine->runner.out_dim1(), engine->runner.out_dim2(),
              engine->plan, w, h, params, &engine->detections, &parse_stats);
  clock_gettime(CLOCK_MONOTONIC, &ts);
  const int64_t t3 = static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;

  // --- HUD-полоска (считаем один раз на кадр, а не на каждую детекцию) ---
  float rgb[3] = {0.f, 0.f, 0.f};
  engine->hud_valid =
      AverageColorInRegion(frame, 0.37f, 0.959f, 0.425f, 0.970f, rgb);
  if (engine->hud_valid) {
    engine->hud[0] = rgb[0];
    engine->hud[1] = rgb[1];
    engine->hud[2] = rgb[2];
  }

  // --- Выдача результатов ---
  const jlong max_detections = out_capacity_floats / kFloatsPerDetection;
  const size_t count =
      static_cast<size_t>(max_detections) < engine->detections.size()
          ? static_cast<size_t>(max_detections)
          : engine->detections.size();

  const float fw = static_cast<float>(w);
  const float fh = static_cast<float>(h);
  for (size_t i = 0; i < count; ++i) {
    const RawDetection& d = engine->detections[i];
    float* out = out_floats + i * kFloatsPerDetection;
    out[0] = d.x1 / fw;
    out[1] = d.y1 / fh;
    out[2] = d.x2 / fw;
    out[3] = d.y2 / fh;
    out[4] = d.confidence;
    out[5] = static_cast<float>(d.class_id);
    out[6] = static_cast<float>((d.enemy ? kFlagEnemy : 0) | (d.custom_model ? kFlagCustom : 0));
  }

  const double inf_ms = static_cast<double>(t2 - t1) / 1e6;
  const double post_ms = static_cast<double>(t3 - t2) / 1e6;

  meta_floats[0] = engine->hud[0];
  meta_floats[1] = engine->hud[1];
  meta_floats[2] = engine->hud[2];
  meta_floats[3] = static_cast<float>(pre_ms);
  meta_floats[4] = static_cast<float>(inf_ms);
  meta_floats[5] = static_cast<float>(post_ms);
  meta_floats[6] = static_cast<float>(pre_ms + inf_ms + post_ms);
  meta_floats[7] = -1.f;  // команда определяется на стороне Java

  // Диагностика разбора: видно, что модель отдаёт даже когда детекций нет.
  meta_floats[8] = parse_stats.max_score;                      // лучшая оценка до порога
  meta_floats[9] = static_cast<float>(parse_stats.candidates);  // анкеров с conf >= 0.05
  meta_floats[10] = parse_stats.coord_median;                   // медиана |cx,cy,w,h|
  meta_floats[11] = static_cast<float>(parse_stats.raw_count);   // боксов до NMS

  // Сырой выход тензора: первые значения [cx,cy,w,h,c0] и сумма модулей.
  // Если здесь нули — модель считает по пустому входу или читается не тот тензор.
  const float* raw = engine->runner.output_data();
  const size_t raw_n =
      static_cast<size_t>(engine->runner.out_dim1()) * engine->runner.out_dim2();
  double abs_sum = 0.0;
  size_t nonzero = 0;
  for (size_t i = 0; i < raw_n; ++i) {
    const float v = raw[i];
    if (v != 0.f) ++nonzero;
    abs_sum += std::fabs(static_cast<double>(v));
  }
  meta_floats[12] = raw_n > 0 ? raw[0] : 0.f;
  meta_floats[13] = raw_n > 1 ? raw[1] : 0.f;
  meta_floats[14] = raw_n > 4 ? raw[4] : 0.f;
  meta_floats[15] = static_cast<float>(abs_sum);
  meta_floats[16] = 0.f;  // код ошибки: 0 = ошибок нет
  meta_floats[17] = static_cast<float>(nonzero);
  meta_floats[18] = static_cast<float>(raw_n);
  meta_floats[19] = static_cast<float>(static_cast<int>(count));

  g_last_error.clear();
  return static_cast<jint>(count);
}

// Замер чистого инференса: сколько миллисекунд занимает Invoke() на этом
// бэкенде. Нужен, чтобы честно ответить на вопрос «а NPU вообще работает?»,
// не полагаясь на ощущения от FPS в игре.
//
// Возвращает массив [avg, min, max] в миллисекундах. Входной тензор уже
// выделен и заполнен нулями — для свёрточной сети содержимое не влияет на
// время выполнения (нет операций, зависящих от данных).
JNIEXPORT jfloatArray JNICALL Java_com_standoffcv_detection_NativeBridge_nativeBenchmark(
    JNIEnv* env, jclass /* clazz */, jlong handle, jint iterations) {
  Engine* engine = FromHandle(handle);
  if (engine == nullptr) return nullptr;

  int iters = static_cast<int>(iterations);
  if (iters < 1) iters = 1;
  if (iters > 200) iters = 200;

  // Прогрев: первый вызов включает ленивую инициализацию ядер, аллокацию
  // скретч-буферов и (для NNAPI) поднятие драйвера. Без него первый замер
  // в разы больше остальных и портит среднее.
  std::string error;
  constexpr int kWarmup = 3;
  for (int i = 0; i < kWarmup; ++i) {
    if (!engine->runner.Invoke(engine->input.data(), &error)) {
      g_last_error = error;
      return nullptr;
    }
  }

  float sum = 0.f;
  float min_ms = 1e9f;
  float max_ms = 0.f;

  for (int i = 0; i < iters; ++i) {
    struct timespec a;
    struct timespec b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    if (!engine->runner.Invoke(engine->input.data(), &error)) {
      g_last_error = error;
      return nullptr;
    }
    clock_gettime(CLOCK_MONOTONIC, &b);

    const float ms = static_cast<float>(b.tv_sec - a.tv_sec) * 1000.f +
                     static_cast<float>(b.tv_nsec - a.tv_nsec) / 1000000.f;
    sum += ms;
    if (ms < min_ms) min_ms = ms;
    if (ms > max_ms) max_ms = ms;
  }

  jfloat values[3] = {sum / static_cast<float>(iters), min_ms, max_ms};
  jfloatArray array = env->NewFloatArray(3);
  if (array != nullptr) {
    env->SetFloatArrayRegion(array, 0, 3, values);
  }
  return array;
}

JNIEXPORT void JNICALL Java_com_standoffcv_detection_NativeBridge_nativeRelease(
    JNIEnv* /* env */, jclass /* clazz */, jlong handle) {
  Engine* engine = FromHandle(handle);
  delete engine;
}

JNIEXPORT jstring JNICALL Java_com_standoffcv_detection_NativeBridge_nativeLastError(
    JNIEnv* env, jclass /* clazz */) {
  return env->NewStringUTF(g_last_error.c_str());
}

JNIEXPORT jstring JNICALL Java_com_standoffcv_detection_NativeBridge_nativeVersion(
    JNIEnv* env, jclass /* clazz */) {
  return env->NewStringUTF("standoffcv-native 1.0 (tflite " STANDOFFCV_TFLITE_VERSION ")");
}

}  // extern "C"
