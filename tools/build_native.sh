#!/usr/bin/env bash
#
# Сборка libstandoffcv.so для Android из текущих исходников.
#
#   NDK=/path/to/android-ndk-r26d ./tools/build_native.sh
#
# Результат кладётся в app/src/main/jniLibs/<abi>/ — стандартное место,
# которое подхватывают и Gradle, и AIDE, и Termux.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${NDK:?Укажи NDK, например: NDK=/opt/android-ndk-r26d ./tools/build_native.sh}"
ABIS="${ABIS:-arm64-v8a armeabi-v7a}"
BUILD_ROOT="${BUILD_ROOT:-$ROOT/build-native}"

for abi in $ABIS; do
  echo "==> $abi"
  cmake -S "$ROOT/native" -B "$BUILD_ROOT/$abi" \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI="$abi" -DANDROID_PLATFORM=android-24 \
    -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$BUILD_ROOT/$abi" -j"$(nproc 2>/dev/null || echo 4)" >/dev/null

  mkdir -p "$ROOT/app/src/main/jniLibs/$abi"
  cp "$BUILD_ROOT/$abi/libstandoffcv.so" "$ROOT/app/src/main/jniLibs/$abi/"
  size=$(stat -c%s "$ROOT/app/src/main/jniLibs/$abi/libstandoffcv.so" 2>/dev/null || \
         stat -f%z "$ROOT/app/src/main/jniLibs/$abi/libstandoffcv.so")
  echo "    $size байт"
done

echo "==> Готово. .so лежит в app/src/main/jniLibs/<abi>/, можно собирать APK."
