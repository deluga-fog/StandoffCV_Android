// Обёртка над TensorFlow Lite C API: модель, интерпретатор, delegate.
//
// Инференс идёт полностью нативно, без захода в Java на каждый кадр:
// тензоры адресуются напрямую через TfLiteTensorData().

#ifndef STANDOFFCV_CORE_TFLITE_RUNNER_H_
#define STANDOFFCV_CORE_TFLITE_RUNNER_H_

#include <cstdint>
#include <string>

#include "tensorflow/lite/core/c/c_api.h"

namespace standoffcv {

enum class Backend : int {
  kNnapiAccel = 0,  // NNAPI, реальный ускоритель, без CPU-fallback
  kNnapiCompat = 1, // NNAPI, CPU-fallback внутри NNAPI разрешён
  kCpu = 2,         // обычные ядра TFLite
  kXnnpack = 3,     // XNNPACK — самый быстрый CPU-путь
};

class TfliteRunner {
 public:
  TfliteRunner() = default;
  ~TfliteRunner();

  TfliteRunner(const TfliteRunner&) = delete;
  TfliteRunner& operator=(const TfliteRunner&) = delete;

  // Открывает модель и создаёт интерпретатор. model_path — реальный файл на диске.
  bool Load(const std::string& model_path, Backend backend, int num_threads,
            const std::string& cache_dir, const std::string& model_token, std::string* error);

  void Release();

  bool ready() const { return interpreter_ != nullptr; }

  // Размер входа модели (например 640x640) и каналов.
  int input_width() const { return input_w_; }
  int input_height() const { return input_h_; }
  int input_channels() const { return input_c_; }

  // Форма выхода: [1, dim1, dim2].
  int out_dim1() const { return out_dim1_; }
  int out_dim2() const { return out_dim2_; }

  const char* backend_name() const { return backend_name_; }

  // Копирует вход в тензор и запускает интерпретатор.
  bool Invoke(const float* input, std::string* error);

  // Указатель на данные выходного тензора (валиден после Invoke).
  const float* output_data() const { return output_data_; }

 private:
  TfLiteModel* model_ = nullptr;
  TfLiteInterpreter* interpreter_ = nullptr;
  enum DelegateKind { kDelegateNone = 0, kDelegateNnapi = 1, kDelegateXnnpack = 2 };
  TfLiteDelegate* delegate_ = nullptr;
  DelegateKind delegate_kind_ = kDelegateNone;
  TfLiteTensor* input_tensor_ = nullptr;
  const TfLiteTensor* output_tensor_ = nullptr;

  float* input_data_ = nullptr;
  const float* output_data_ = nullptr;

  int input_w_ = 0;
  int input_h_ = 0;
  int input_c_ = 0;
  int out_dim1_ = 0;
  int out_dim2_ = 0;

  const char* backend_name_ = "none";
};

}  // namespace standoffcv

#endif  // STANDOFFCV_CORE_TFLITE_RUNNER_H_
