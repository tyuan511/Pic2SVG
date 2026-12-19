#!/usr/bin/env bash
# 开发阶段一键启动脚本：增量编译、打包并启动 Pic2SVG.app
# 用法:
#   ./start.sh                 # Release 增量编译并启动（默认，MLX 推理全速）
#   ./start.sh -d | --debug    # Debug 增量编译并启动（改 UI 时编译更快）
#   ./start.sh -n | --no-build # 跳过编译，直接重启 dist/Pic2SVG.app
#   ./start.sh -l | --logs     # 前台运行并在终端直接输出日志
#   ./start.sh [图片路径...]   # 启动并打开指定图片开始转换
set -euo pipefail
cd "$(dirname "$0")"

CONFIG="release"
BUILD=1
LOGS=0
FILES=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d|--debug)
            CONFIG="debug"
            ;;
        -n|--no-build)
            BUILD=0
            ;;
        -l|--logs)
            LOGS=1
            ;;
        -h|--help)
            sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            FILES+=("$1")
            ;;
    esac
    shift
done

APP="dist/Pic2SVG.app"

# 关闭已在运行的旧实例，确保加载最新构建
if pkill -x Pic2SVG 2>/dev/null; then
    sleep 0.3
fi

if [[ "$BUILD" -eq 1 ]]; then
    echo "▶ 编译 Pic2SVGApp ($CONFIG)..."
    swift build --build-system swiftbuild -c "$CONFIG" --product Pic2SVGApp

    BIN_DIR="$(swift build --build-system swiftbuild -c "$CONFIG" --show-bin-path)"
    METAL_BUNDLE="$BIN_DIR/mlx-swift_Cmlx.bundle"
    if [[ ! -d "$METAL_BUNDLE" ]]; then
        METAL_BUNDLE="$(find .build -name "mlx-swift_Cmlx.bundle" -type d | head -n 1)"
    fi
    if [[ -z "$METAL_BUNDLE" || ! -d "$METAL_BUNDLE" ]]; then
        echo "错误: 在 $BIN_DIR 或 .build 下未找到 mlx-swift_Cmlx.bundle" >&2
        exit 1
    fi
    rm -rf "$APP"
    mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
    cp "$BIN_DIR/Pic2SVGApp" "$APP/Contents/MacOS/Pic2SVG"
    cp Resources/Info.plist "$APP/Contents/"
    cp Resources/AppIcon.icns "$APP/Contents/Resources/"
    cp -R "$METAL_BUNDLE" "$APP/Contents/Resources/mlx-swift_Cmlx.bundle"
    codesign --force --sign - --entitlements /dev/null "$APP" 2>/dev/null || true
fi

if [[ ! -d "$APP" ]]; then
    echo "错误: 未找到 $APP，请先去掉 --no-build 编译一次。" >&2
    exit 1
fi

echo "▶ 启动 $APP..."
if [[ "$LOGS" -eq 1 ]]; then
    exec "$APP/Contents/MacOS/Pic2SVG" "${FILES[@]}"
elif [[ ${#FILES[@]} -gt 0 ]]; then
    open -a "$PWD/$APP" "${FILES[@]}"
else
    open "$APP"
fi
