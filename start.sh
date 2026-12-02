#!/usr/bin/env bash
# 开发阶段一键启动脚本：增量编译、打包并启动 TraceOn.app
# 用法:
#   ./start.sh                 # Release 增量编译并启动（默认，MLX 推理全速）
#   ./start.sh -d | --debug    # Debug 增量编译并启动（改 UI 时编译更快）
#   ./start.sh -n | --no-build # 跳过编译，直接重启 dist/TraceOn.app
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

APP="dist/TraceOn.app"

# 关闭已在运行的旧实例，确保加载最新构建
if pkill -x TraceOn 2>/dev/null; then
    sleep 0.3
fi

if [[ "$BUILD" -eq 1 ]]; then
    echo "▶ 编译 TraceOnApp ($CONFIG)..."
    swift build -c "$CONFIG" --product TraceOnApp

    BIN_DIR=".build/$CONFIG"
    rm -rf "$APP"
    mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
    cp "$BIN_DIR/TraceOnApp" "$APP/Contents/MacOS/TraceOn"
    cp Resources/Info.plist "$APP/Contents/"
    cp Resources/AppIcon.icns "$APP/Contents/Resources/"
    cp -R "$BIN_DIR/mlx-swift_Cmlx.bundle" "$APP/Contents/Resources/"
    codesign --force --sign - --entitlements /dev/null "$APP" 2>/dev/null || true
fi

if [[ ! -d "$APP" ]]; then
    echo "错误: 未找到 $APP，请先去掉 --no-build 编译一次。" >&2
    exit 1
fi

echo "▶ 启动 $APP..."
if [[ "$LOGS" -eq 1 ]]; then
    exec "$APP/Contents/MacOS/TraceOn" "${FILES[@]}"
elif [[ ${#FILES[@]} -gt 0 ]]; then
    open -a "$PWD/$APP" "${FILES[@]}"
else
    open "$APP"
fi
