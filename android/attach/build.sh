#!/usr/bin/env bash
# Builds what session.py attaches to a debuggable app's process, into android/.local/attach:
# ledger-dex.jar (the recorder, dexed) and libledgeragent.so / libledgeragent-armv7.so (the JVMTI agent that loads it).
# Needs JDK 21, the Android SDK (build-tools 36.0.0, platform android-37.0) and clang.
set -euo pipefail
cd "$(dirname "$0")/.."
sdk="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
export JAVA_HOME="${JAVA_HOME:-$(/usr/libexec/java_home -v 21)}"
build_tools="$sdk/build-tools/36.0.0"
./build.sh :recorder:assembleDebug "$@"
mkdir -p .local/attach
unzip -p recorder/build/outputs/aar/recorder-debug.aar classes.jar >.local/attach/recorder.jar
"$build_tools/d8" --min-api 26 --lib "$sdk/platforms/android-37.0/android.jar" \
    --output .local/attach/ledger-dex.jar .local/attach/recorder.jar
# The JDK JNI header includes stdio.h but uses no stdio declarations.
# This freestanding probe has no target libc or NDK dependency.
printf '/* Unused by the JNI table declarations. */\n' >.local/attach/stdio.h
clang -target aarch64-linux-android26 -fPIC -ffreestanding -fno-stack-protector \
    -I.local/attach -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/darwin" -c attach/agent.c -o .local/attach/agent.o
"$build_tools/lld" -flavor gnu --shared --no-undefined -o .local/attach/libledgeragent.so .local/attach/agent.o
# The same agent for phones with a 32-bit userspace (armeabi-v7a).
clang -target armv7a-linux-androideabi26 -fPIC -ffreestanding -fno-stack-protector \
    -I.local/attach -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/darwin" -c attach/agent.c -o .local/attach/agent-armv7.o
"$build_tools/lld" -flavor gnu --shared --no-undefined -o .local/attach/libledgeragent-armv7.so .local/attach/agent-armv7.o
