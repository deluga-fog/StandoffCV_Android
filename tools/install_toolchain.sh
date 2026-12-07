#!/usr/bin/env bash
#
# Ставит тулчейн для сборки APK на этой машине (Linux x86_64):
#   JDK 17 (Temurin), Gradle 8.13, Android SDK (platform 35 + build-tools 35),
#   NDK r26d, cmake из pip.
#
#   bash tools/install_toolchain.sh
#
# Нужно только для сборки здесь. AIDE на телефоне собирает сам — ему это не надо.

set -euo pipefail

HOME_DIR="${HOME:-/home/user}"
TOOLS="$HOME_DIR/tools"
SDK="$HOME_DIR/android-sdk"
NDK_ROOT="$HOME_DIR/ndk"

mkdir -p "$TOOLS" "$SDK" "$NDK_ROOT"

# --- JDK 17 -----------------------------------------------------------------
if [ ! -x "$TOOLS/jdk17/bin/java" ]; then
  echo "==> JDK 17"
  rm -rf "$TOOLS/jdk17" "$TOOLS/jdk.tar.gz"
  curl -sSL --retry 5 --retry-delay 2 -o "$TOOLS/jdk.tar.gz" \
    "https://api.adoptium.net/v3/binary/latest/17/ga/linux/x64/jdk/hotspot/normal/eclipse"
  mkdir -p "$TOOLS/jdk17"
  tar xzf "$TOOLS/jdk.tar.gz" -C "$TOOLS/jdk17" --strip-components=1
  rm -f "$TOOLS/jdk.tar.gz"
fi
export JAVA_HOME="$TOOLS/jdk17"
export PATH="$JAVA_HOME/bin:$PATH"

# --- Gradle 8.13 ------------------------------------------------------------
if [ ! -x "$TOOLS/gradle-8.13/bin/gradle" ]; then
  echo "==> Gradle 8.13"
  rm -rf "$TOOLS/gradle-8.13" "$TOOLS/gradle.zip" "$TOOLS/gradle-8.13.tmp"
  curl -sSL --retry 5 --retry-delay 2 -o "$TOOLS/gradle.zip" "https://services.gradle.org/distributions/gradle-8.13-bin.zip"
  unzip -q "$TOOLS/gradle.zip" -d "$TOOLS/gradle-8.13.tmp"
  mv "$TOOLS/gradle-8.13.tmp/gradle-8.13" "$TOOLS/gradle-8.13"
  rm -rf "$TOOLS/gradle.zip" "$TOOLS/gradle-8.13.tmp"
fi

# --- Android SDK ------------------------------------------------------------
if [ ! -d "$SDK/build-tools/35.0.0" ] || [ ! -d "$SDK/platforms/android-35" ]; then
  echo "==> Android SDK"
  if [ ! -x "$SDK/cmdline-tools/latest/bin/sdkmanager" ]; then
    rm -rf "$SDK/cmdline-tools"
    mkdir -p "$SDK/cmdline-tools"
    curl -sSL --retry 5 --retry-delay 2 -o "$SDK/cl.zip" \
      "https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip"
    unzip -q "$SDK/cl.zip" -d "$SDK/cmdline-tools"
    rm -f "$SDK/cl.zip"
    mv "$SDK/cmdline-tools/cmdline-tools" "$SDK/cmdline-tools/latest"
  fi
  yes | "$SDK/cmdline-tools/latest/bin/sdkmanager" --sdk_root="$SDK" --licenses >/dev/null 2>&1 || true
  "$SDK/cmdline-tools/latest/bin/sdkmanager" --sdk_root="$SDK" \
    "platforms;android-35" "build-tools;35.0.0" | tail -1
fi

# --- NDK r26d ---------------------------------------------------------------
if [ ! -f "$NDK_ROOT/android-ndk-r26d/build/cmake/android.toolchain.cmake" ]; then
  echo "==> NDK r26d"
  rm -rf "$NDK_ROOT/android-ndk-r26d" "$NDK_ROOT/ndk.zip"
  curl -sSL --retry 5 --retry-delay 2 -o "$NDK_ROOT/ndk.zip" \
    "https://dl.google.com/android/repository/android-ndk-r26d-linux.zip"
  unzip -q "$NDK_ROOT/ndk.zip" -d "$NDK_ROOT"
  rm -f "$NDK_ROOT/ndk.zip"
fi

# --- cmake ------------------------------------------------------------------
if ! command -v cmake >/dev/null 2>&1; then
  echo "==> cmake (pip)"
  pip install --quiet cmake
fi
CMAKE_BIN="$(python3 -c 'import cmake,os;print(os.path.join(os.path.dirname(cmake.__file__),"data/bin"))' 2>/dev/null || true)"
[ -n "$CMAKE_BIN" ] && export PATH="$CMAKE_BIN:$PATH"

echo
echo "Готово. Проверка:"
"$JAVA_HOME/bin/java" -version 2>&1 | head -1
"$TOOLS/gradle-8.13/bin/gradle" --version 2>/dev/null | grep -E "^Gradle|^JVM" | head -2
ls "$SDK/build-tools" "$SDK/platforms"
cmake --version | head -1
