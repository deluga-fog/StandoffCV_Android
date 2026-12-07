cmake_minimum_required(VERSION 3.22.1)
project(standoffcv LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(STANDOFFCV_TFLITE_VERSION "2.14.0" CACHE STRING "Версия TensorFlow Lite, из которой взяты .so и заголовки")

add_library(standoffcv SHARED
        standoffcv_jni.cpp
        core/pipeline.cpp
        core/tflite_runner.cpp
)

target_include_directories(standoffcv PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/tensorflowlite
)

target_compile_definitions(standoffcv PRIVATE
        STANDOFFCV_TFLITE_VERSION="${STANDOFFCV_TFLITE_VERSION}"
        ANDROID_STANDALONE_TOOLCHAIN=1
)

target_compile_options(standoffcv PRIVATE
        -O3
        -fno-math-errno
        -fno-exceptions
        -fno-rtti
        -fvisibility=hidden
        -ffunction-sections
        -fdata-sections
        -Wall
        -Wextra
        -Wno-unused-parameter
)

# Исходники лежат в native/ (вне app/src/main), чтобы сборщики вроде AIDE не
# принимали проект за NDK-проект и не пытались запускать CMake, которого у них
# нет. libtensorflowlite_jni.so при этом остаётся там, где его ждёт упаковщик:
# app/src/main/jniLibs/<abi>/ — та же библиотека попадёт и в APK.
set(TFLITE_JNI_SO
        "${CMAKE_CURRENT_SOURCE_DIR}/../app/src/main/jniLibs/${ANDROID_ABI}/libtensorflowlite_jni.so")
if(NOT EXISTS "${TFLITE_JNI_SO}")
    message(FATAL_ERROR "Не найден libtensorflowlite_jni.so для ${ANDROID_ABI}: ${TFLITE_JNI_SO}")
endif()

add_library(tensorflowlite_jni SHARED IMPORTED)
set_target_properties(tensorflowlite_jni PROPERTIES
        IMPORTED_LOCATION "${TFLITE_JNI_SO}")

target_link_libraries(standoffcv
        tensorflowlite_jni
        log
        android
)

target_link_options(standoffcv PRIVATE
        -Wl,--gc-sections
        -Wl,-z,max-page-size=16384
)
