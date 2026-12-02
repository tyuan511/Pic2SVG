#!/bin/sh
# Builds the release app and assembles TraceOn.app (MLX is statically linked,
# so the bundle is a single binary plus Info.plist and Metal shader bundle).
# Usage:
#   ./build-app.sh                  # Build dist/TraceOn.app
#   ./build-app.sh --dmg [tag]      # Build dist/TraceOn.app and dist/TraceOn[-tag]-arm64.dmg
# Optional env:
#   SIGN_IDENTITY="Developer ID Application: ..."  # Sign with hardened runtime + timestamp
set -eu
cd "$(dirname "$0")"

MAKE_DMG=0
TAG=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dmg)
            MAKE_DMG=1
            if [ $# -ge 2 ] && [ "${2#-}" = "$2" ]; then
                TAG="$2"
                shift
            fi
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
    shift
done

swift build --build-system swiftbuild -c release --product TraceOnApp
BIN_DIR="$(swift build --build-system swiftbuild -c release --show-bin-path)"

METAL_BUNDLE="$BIN_DIR/mlx-swift_Cmlx.bundle"
if [ ! -d "$METAL_BUNDLE" ]; then
    METAL_BUNDLE="$(find .build -name "mlx-swift_Cmlx.bundle" -type d | head -n 1)"
fi
if [ -z "$METAL_BUNDLE" ] || [ ! -d "$METAL_BUNDLE" ]; then
    echo "error: mlx-swift_Cmlx.bundle not found under $BIN_DIR or .build" >&2
    exit 1
fi

APP=dist/TraceOn.app
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN_DIR/TraceOnApp" "$APP/Contents/MacOS/TraceOn"
strip -x "$APP/Contents/MacOS/TraceOn"
cp Resources/Info.plist "$APP/Contents/"
cp Resources/AppIcon.icns "$APP/Contents/Resources/"
cp -R "$METAL_BUNDLE" "$APP/Contents/Resources/mlx-swift_Cmlx.bundle"   # Metal shaders

if [ -n "${SIGN_IDENTITY:-}" ]; then
    codesign --force --deep --options runtime --timestamp --sign "$SIGN_IDENTITY" "$APP"
else
    codesign --force --sign - --entitlements /dev/null "$APP" 2>/dev/null || true
fi
echo "built $APP"

if [ "$MAKE_DMG" -eq 1 ]; then
    if [ -n "$TAG" ]; then
        DMG="dist/TraceOn-${TAG}-arm64.dmg"
    else
        DMG="dist/TraceOn-arm64.dmg"
    fi
    STAGE="$(mktemp -d)"
    trap 'rm -rf "$STAGE"' EXIT
    cp -R "$APP" "$STAGE/TraceOn.app"
    ln -s /Applications "$STAGE/Applications"
    rm -f "$DMG"
    hdiutil create -volname "TraceOn" -srcfolder "$STAGE" -ov -format ULFO "$DMG" >/dev/null
    if [ -n "${SIGN_IDENTITY:-}" ]; then
        codesign --force --timestamp --sign "$SIGN_IDENTITY" "$DMG"
    fi
    echo "built $DMG"
fi
