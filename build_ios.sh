#!/bin/sh
# Builds the iOS recorder.
#   ./build_ios.sh            simulator: build/libledger.dylib (injected by session.py ios launch)
#   ./build_ios.sh --device   iPhone (arm64): build/libledger-device.dylib, signed ad hoc here; the physical-iPhone
#                             tooling (not in this release) signs it again with the app's identity when it builds it
#                             into a copy of the app
set -e
cd "$(dirname "$0")"
mkdir -p build
if [ "$1" = "--device" ]; then
  SDK=$(xcrun --sdk iphoneos --show-sdk-path)
  xcrun --sdk iphoneos clang -target arm64-apple-ios17.0 -isysroot "$SDK" -dynamiclib -fobjc-arc -O2 \
    -install_name @rpath/libledger.dylib \
    -framework UIKit -framework QuartzCore -framework Foundation -framework CoreGraphics ledger/ledger.m -o build/libledger-device.tmp.dylib
  codesign -s - -f build/libledger-device.tmp.dylib 2>/dev/null
  mv build/libledger-device.tmp.dylib build/libledger-device.dylib
  echo built build/libledger-device.dylib
  exit 0
fi
SDK=$(xcrun --sdk iphonesimulator --show-sdk-path)
xcrun --sdk iphonesimulator clang -target arm64-apple-ios17.0-simulator -isysroot "$SDK" -dynamiclib -fobjc-arc -O2 \
  -framework UIKit -framework QuartzCore -framework Foundation -framework CoreGraphics ledger/ledger.m -o build/libledger.tmp.dylib
codesign -s - -f build/libledger.tmp.dylib 2>/dev/null
mv build/libledger.tmp.dylib build/libledger.dylib
echo built build/libledger.dylib
