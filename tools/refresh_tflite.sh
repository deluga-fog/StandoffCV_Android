#!/usr/bin/env bash
#
# Обновляет вендоренные заголовки и native-библиотеку TensorFlow Lite
# из официального Maven-артефакта (Apache-2.0).
#
#   ./tools/refresh_tflite.sh 2.14.0
#
# После этого обязательно поправь версию в app/build.gradle
# (implementation 'org.tensorflow:tensorflow-lite:<версия>') и
# STANDOFFCV_TFLITE_VERSION в native/CMakeLists.txt.

set -euo pipefail

VERSION="${1:-2.14.0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CPP="$ROOT/native/third_party/tensorflowlite"
JNILIBS="$ROOT/app/src/main/jniLibs"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

URL="https://repo1.maven.org/maven2/org/tensorflow/tensorflow-lite/${VERSION}/tensorflow-lite-${VERSION}.aar"
echo "==> Качаю $URL"
curl -sSL -f -o "$TMP/tflite.aar" "$URL"

cd "$TMP"
unzip -q tflite.aar

echo "==> Копирую заголовки"
rm -rf "$CPP/tensorflow"
cp -r headers/tensorflow "$CPP/"

# Этих двух заголовков в AAR нет, хотя c_api.h на них ссылается.
# Берём из исходников TensorFlow той же версии.
for header in \
    tensorflow/lite/core/async/c/types.h \
    tensorflow/lite/core/c/registration_external.h ; do
    mkdir -p "$CPP/$(dirname "$header")"
    curl -sSL -f -o "$CPP/$header" \
        "https://raw.githubusercontent.com/tensorflow/tensorflow/v${VERSION}/${header}"
done

echo "==> Копирую .so"
for abi in arm64-v8a armeabi-v7a ; do
    mkdir -p "$JNILIBS/$abi"
    cp "jni/${abi}/libtensorflowlite_jni.so" "$JNILIBS/${abi}/"
done

echo "==> Готово. Версия TFLite: $VERSION"
echo "    Не забудь обновить app/build.gradle и STANDOFFCV_TFLITE_VERSION в CMakeLists.txt"
