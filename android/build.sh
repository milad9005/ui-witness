#!/usr/bin/env bash
# Runs Gradle in this folder (default task: the recorder library, debug). Needs JDK 21 and the Android SDK.
set -euo pipefail
cd "$(dirname "$0")"
export ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
if [[ -z "${JAVA_HOME:-}" ]]; then export JAVA_HOME="$(/usr/libexec/java_home -v 21)"; fi
gradle_bin="${GRADLE:-}"
if [[ -z "$gradle_bin" ]]; then
    gradle_bin="$(command -v gradle || find "${GRADLE_USER_HOME:-$HOME/.gradle}/wrapper/dists" -path '*/gradle-9.5.0/bin/gradle' -print | head -n 1)"
fi
if [[ -z "$gradle_bin" ]]; then
    echo 'Gradle 9.5.0 is required. Set GRADLE to its bin/gradle path.' >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then set -- :recorder:assembleDebug; fi
exec "$gradle_bin" "$@"
