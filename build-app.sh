#!/bin/sh
# Builds the release app and assembles TraceOn.app (MLX is statically linked,
# so the bundle is a single binary plus Info.plist).
set -eu
cd "$(dirname "$0")"
swift build -c release --product TraceOnApp
APP=dist/TraceOn.app
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp .build/release/TraceOnApp "$APP/Contents/MacOS/TraceOn"
cp Resources/Info.plist "$APP/Contents/"
cp -R .build/release/mlx-swift_Cmlx.bundle "$APP/Contents/Resources/"   # Metal shaders
codesign --force --sign - --entitlements /dev/null "$APP" 2>/dev/null || true
echo "built $APP"
