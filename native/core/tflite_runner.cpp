#include "core/tflite_runner.h"

#include <android/log.h>
#include <cstring>

#include "tensorflow/lite/core/c/c_api_experimental.h"
#include "tensorflow/lite/delegates/nnapi/nnapi_delegate_c_api.h"

namespace standoffcv {
namespace {

// XNNPack delegate есть в той же библиотеке, но его заголовок не поставляется
// в AAR. Достаточно одного вызова с NULL — используются дефолтные опции
// (число потоков = авто, по числу ядер).
extern "C" TfLiteDelegate* TfLiteXNNPackDelegateCreate(const void* options);
extern "C" void TfLiteXNNPackDelegateDelete(TfLiteDelegate* delegate);

constexpr const char* kTag = "StandoffCV";

}  // namespace

TfliteRunner::~TfliteRunner() { Release(); }

void TfliteRunner::Release() {
  if (interpreter_ != nullptr) {
    TfLiteInterpreterDelete(interpreter_);
    interpreter_ = nullptr;
  }
  if (delegate_ != nullptr) {
    if (delegate_kind_ == kDelegateNnapi) {
      TfLiteNnapiDelegateDelete(delegate_);
    } else if (delegate_kind_ == kDelegateXnnpack) {
      TfLiteXNNPackDelegateDelete(delegate_);
    }
    delegate_ = nullptr;
    delegate_kind_ = kDelegateNone;
  }
  if (model_ != nullptr) {
    TfLiteModelDelete(model_);
    model_ = nullptr;
  }
  input_tensor_ = nullptr;
  output_tensor_ = nullptr;
  input_data_ = nullptr;
  output_data_ = nullptr;
  backend_name_ = "none";
}

bool TfliteRunner::Load(const std::string& model_path, Backend backend, int num_threads,
                        const std::string& cache_dir, const std::string& model_token,
                        std::string* error) {
  Release();

  auto fail = [&](const std::string& msg) {
    if (error != nullptr) *error = msg;
    __android_log_print(ANDROID_LOG_ERROR, kTag, "%s", msg.c_str());
    Release();
    return false;
  };

  model_ = TfLiteModelCreateFromFile(model_path.c_str());
  if (model_ == nullptr) {
    return fail("TfLiteModelCreateFromFile failed: " + model_path);
  }

  TfLiteInterpreterOptions* options = TfLiteInterpreterOptionsCreate();
  if (options == nullptr) {
    return fail("TfLiteInterpreterOptionsCreate failed");
  }
  if (num_threads > 0) {
    TfLiteInterpreterOptionsSetNumThreads(options, num_threads);
  }

  switch (backend) {
    case Backend::kNnapiAccel:
    case Backend::kNnapiCompat: {
      TfLiteNnapiDelegateOptions del_opts = TfLiteNnapiDelegateOptionsDefault();
      // kSustainedSpeed = 2. В исходной Kotlin-версии стояло 3 — такого значения
      // в NNAPI нет (0=LOW_POWER, 1=FAST_SINGLE_ANSWER, 2=SUSTAINED_SPEED),
      // из-за чего выбор режима мог молча не применяться.
      del_opts.execution_preference = TfLiteNnapiDelegateOptions::kSustainedSpeed;
      del_opts.disallow_nnapi_cpu = (backend == Backend::kNnapiAccel) ? 1 : 0;
      del_opts.allow_fp16 = 1;
      if (!cache_dir.empty()) del_opts.cache_dir = cache_dir.c_str();
      if (!model_token.empty()) del_opts.model_token = model_token.c_str();
      del_opts.accelerator_name = nullptr;
      del_opts.max_number_delegated_partitions = 8;

      delegate_ = TfLiteNnapiDelegateCreate(&del_opts);
      if (delegate_ == nullptr) {
        TfLiteInterpreterOptionsDelete(options);
        return fail("TfLiteNnapiDelegateCreate failed");
      }
      TfLiteInterpreterOptionsAddDelegate(options, delegate_);
      delegate_kind_ = kDelegateNnapi;
      // Если NNAPI не осилит часть графа — не падаем, а доигрываем на CPU.
      TfLiteInterpreterOptionsSetEnableDelegateFallback(options, true);
      backend_name_ = (backend == Backend::kNnapiAccel) ? "NNAPI-ACCEL" : "NNAPI-COMPAT";
      break;
    }
    case Backend::kXnnpack: {
      delegate_ = TfLiteXNNPackDelegateCreate(nullptr);
      if (delegate_ == nullptr) {
        TfLiteInterpreterOptionsDelete(options);
        return fail("TfLiteXNNPackDelegateCreate failed");
      }
      TfLiteInterpreterOptionsAddDelegate(options, delegate_);
      delegate_kind_ = kDelegateXnnpack;
      backend_name_ = "XNNPACK";
      break;
    }
    case Backend::kCpu:
    default:
      backend_name_ = "CPU";
      break;
  }

  interpreter_ = TfLiteInterpreterCreate(model_, options);
  TfLiteInterpreterOptionsDelete(options);

  if (interpreter_ == nullptr) {
    return fail("TfLiteInterpreterCreate failed");
  }

  if (TfLiteInterpreterAllocateTensors(interpreter_) != kTfLiteOk) {
    return fail("TfLiteInterpreterAllocateTensors failed");
  }

  input_tensor_ = TfLiteInterpreterGetInputTensor(interpreter_, 0);
  if (input_tensor_ == nullptr) {
    return fail("no input tensor");
  }
  if (TfLiteTensorType(input_tensor_) != kTfLiteFloat32) {
    return fail("input tensor is not float32");
  }

  const int dims = TfLiteTensorNumDims(input_tensor_);
  if (dims == 4) {
    input_h_ = TfLiteTensorDim(input_tensor_, 1);
    input_w_ = TfLiteTensorDim(input_tensor_, 2);
    input_c_ = TfLiteTensorDim(input_tensor_, 3);
  } else if (dims == 3) {
    input_h_ = TfLiteTensorDim(input_tensor_, 0);
    input_w_ = TfLiteTensorDim(input_tensor_, 1);
    input_c_ = TfLiteTensorDim(input_tensor_, 2);
  } else {
    return fail("unsupported input rank");
  }
  if (input_w_ <= 0 || input_h_ <= 0) {
    return fail("bad input size");
  }

  output_tensor_ = TfLiteInterpreterGetOutputTensor(interpreter_, 0);
  if (output_tensor_ == nullptr) {
    return fail("no output tensor");
  }
  if (TfLiteTensorType(output_tensor_) != kTfLiteFloat32) {
    return fail("output tensor is not float32");
  }
  const int out_dims = TfLiteTensorNumDims(output_tensor_);
  if (out_dims != 3) {
    return fail("unsupported output rank");
  }
  out_dim1_ = TfLiteTensorDim(output_tensor_, 1);
  out_dim2_ = TfLiteTensorDim(output_tensor_, 2);

  input_data_ = static_cast<float*>(TfLiteTensorData(input_tensor_));
  output_data_ = static_cast<const float*>(TfLiteTensorData(output_tensor_));
  if (input_data_ == nullptr || output_data_ == nullptr) {
    return fail("null tensor data");
  }

  __android_log_print(ANDROID_LOG_INFO, kTag, "model loaded backend=%s in=%dx%dx%d out=[1,%d,%d]",
                      backend_name_, input_w_, input_h_, input_c_, out_dim1_, out_dim2_);
  return true;
}

bool TfliteRunner::Invoke(const float* input, std::string* error) {
  if (interpreter_ == nullptr) {
    if (error != nullptr) *error = "interpreter is not ready";
    return false;
  }

  const size_t bytes = TfLiteTensorByteSize(input_tensor_);
  std::memcpy(input_data_, input, bytes);

  if (TfLiteInterpreterInvoke(interpreter_) != kTfLiteOk) {
    if (error != nullptr) *error = "TfLiteInterpreterInvoke failed";
    return false;
  }

  // Данные выходного тензора могли переехать после allocate/invoke.
  output_data_ = static_cast<const float*>(TfLiteTensorData(output_tensor_));
  return output_data_ != nullptr;
}

}  // namespace standoffcv
