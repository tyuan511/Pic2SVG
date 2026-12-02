<div align="center">

<img src="docs/images/logo.png" alt="Pic2SVG Logo" width="128" />

# Pic2SVG

*基于 Baidu Unlimited-SVG 的 macOS 原生图片矢量化客户端 —— 纯 Swift + MLX（Apple Silicon）本地推理，无需 Python。*

[![Platform](https://img.shields.io/badge/macOS-15%2B_Apple_Silicon-000000?style=flat-square&logo=apple&logoColor=white)](Package.swift)
[![Swift](https://img.shields.io/badge/Swift-5.10-F05138?style=flat-square&logo=swift&logoColor=white)](Package.swift)
[![Engine](https://img.shields.io/badge/Engine-MLX_Metal-2563eb?style=flat-square)](https://github.com/ml-explore/mlx-swift)
[![Model](https://img.shields.io/badge/Model-Unlimited--SVG_(MIT)-7c3aed?style=flat-square)](https://github.com/baidu/Unlimited-SVG)
[![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)

[English](README.md) · **简体中文**

[核心特性](#核心特性) • [界面截图](#界面截图) • [快速开始](#快速开始) • [技术架构](#技术架构) • [性能基准](#性能基准)

</div>

---

**Pic2SVG** 是一款运行在 Apple Silicon Mac 上的**本地图片矢量化（Image-to-SVG）工具**，可将架构图、流程图、UI 截图、线稿与 Logo 重绘为**结构化、分层、可编辑的 SVG**。底层基于 [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)（3.3B MoE，每 token 激活 0.5B），推理内核完全使用 **纯 Swift + MLX（Metal）** 实现，不依赖 Python 或 PyTorch。

与传统“扁平路径堆砌”的矢量化工具不同，Pic2SVG 会保留语义化的 `<g id="…">` 分组、清晰的 `<path>` 矢量路径以及带有 `data-ocr` 文本的可编辑 `<text>` 元素，方便直接在客户端内调整或导出继续编辑。

<div align="center">
  <img src="docs/images/ui-vector-layers.png" alt="Pic2SVG macOS 客户端界面：复杂云架构图矢量化结果、162 个交互式 SVG 图层与快捷编辑栏" width="900" />
  <br><sub>15 节点云架构图矢量化效果（共 4,296 tokens、162 个 DOM 图层），支持画布框选、底部快捷编辑栏与右侧图层树筛选。</sub>
</div>

## 核心特性

- **全程本地图片矢量化** — 基于 Apple Silicon Metal GPU 原生加速（MLX），图片不上传云端，无需配置 Python 或 PyTorch 环境。
- **交互式矢量画布** — 解码过程实时流式预览，支持双指/滚轮缩放与平移（`⌘+` / `⌘-` / `⌘0`）、透明格/浅色/深色画板切换、悬停与选中高亮框，以及直接拖拽移动元素。
- **图层树与快捷编辑栏** — 右侧图层抽屉（`⌘⌥L`）支持层级浏览与关键词筛选、显隐切换、删除元素；选中任意元素后底部弹出快捷编辑栏，可修改填充颜色、内联编辑 `<text>` 文本与字号，支持撤销/重做（`⌘Z` / `⌘⇧Z`）。
- **原图 / SVG 实时对比** — 切换到「对比」模式，支持左右卷帘滑块与可调透明度的叠层对比，直观核对矢量化还原度。
- **实时 SVG XML 代码编辑器** — 内置等宽字体「代码」视图，提供实时 XML 语法校验与一键应用回画布。
- **内置模型管理与多格式导出** — 支持一键下载预量化 MLX 模型（`4-bit` 约 2.71 GB / `8-bit` 约 3.92 GB，支持 `hf-mirror.com` 与 `huggingface.co` 断点续传），也可直接加载官方 `baidu/Unlimited-SVG` 权重（支持 `INT4` / `INT8` / `BF16`）。支持保存 `.svg`、复制 XML 代码或导出 `1×` / `2× Retina` / `3×` PNG。
- **中英文双语界面（EN / 中文）** — 默认跟随 macOS 系统语言，也可在「设置」或工具栏菜单中一键即时切换英文 / 简体中文，无需重启客户端。

> [!NOTE]
> Unlimited-SVG 最擅长的场景是**图表、系统架构图、流程图、UI 截图、线稿、Logo 与带文字标注的图形**。自然风景/人物照片并非该模型的目标场景。

## 界面截图

<div align="center">

| 卷帘 A/B 对比视图 | 实时 SVG XML 代码视图 |
| :---: | :---: |
| <img src="docs/images/ui-compare-split.png" alt="原图 PNG 与矢量化 SVG 的卷帘对比界面" /> | <img src="docs/images/ui-code-editor.png" alt="内置 SVG XML 代码编辑器与实时校验" /> |
| **原图 vs. 矢量化 SVG**（卷帘 / 叠层模式） | **结构化 XML 编辑**（`<g>` 分组、`<path>` 与 `data-ocr` 文字） |

</div>

<details>
<summary>更多截图：欢迎页与历史记录卡片</summary>
<br>
<div align="center">
  <img src="docs/images/ui-welcome.png" alt="Pic2SVG 启动欢迎页与历史记录" width="840" />
</div>
</details>

## 快速开始

### 运行环境要求

- **仅支持 Apple Silicon（ARM64）Mac**（M1 / M2 / M3 / M4 及以上，需要 Metal GPU；**不支持 Intel x86_64 Mac**，因为 MLX 依赖 Apple Silicon 统一内存架构）
- **macOS 15.0+**
- 推荐 **16 GB 及以上统一内存**使用 `8-bit` / `INT8` 模型（8 GB 内存 Mac 可使用 `4-bit`）

### 编译并启动 macOS 客户端

```sh
git clone https://github.com/tyuan511/Pic2SVG && cd Pic2SVG
./build-app.sh            # 构建产物位于 dist/Pic2SVG.app
open dist/Pic2SVG.app
```

首次启动后，点击右上角工具栏的模型菜单（或打开「设置」）即可下载本机推荐的预量化 MLX 权重（`< 16 GiB` 内存默认推荐 `4-bit`，`>= 16 GiB` 默认推荐 `8-bit`），也可直接指定本地已下载好的 `baidu/Unlimited-SVG` 权重目录。

> [!TIP]
> 支持直接将 PNG、JPG、WebP、HEIC 或已有 `.svg` 文件拖入窗口、从剪贴板粘贴（`⌘⇧V`），或在访达中右键「使用 Pic2SVG 打开」。

### 命令行工具（`pic2svg`）

```sh
swift build -c release --product pic2svg
.build/release/pic2svg examples/chart.png --model /path/to/Unlimited-SVG --out output --int8 --stream
```

常用参数：

- `--model <dir>` — 指定本地 `baidu/Unlimited-SVG` 或预量化 MLX 模型目录（默认 `DL`）
- `--out <dir>` — 输出目录，保存 `output.svg` 与 `raw.txt`（默认 `output`）
- `--int8` / `--int4e` — 启用 INT8 或 4-bit 专家量化（首次生成后自动缓存到磁盘，默认为 `bf16`）
- `--max-tokens <N>` — 限制最大生成 token 数
- `--no-stream` — 关闭终端流式输出

## 技术架构

Pic2SVG 在 `Pic2SVGKit` 中基于 `mlx-swift` 完整实现了 `baidu/Unlimited-SVG` 多模态推理管线：

```mermaid
flowchart LR
    IMG[PNG / JPG / WebP] --> PRE[预处理<br/>EXIF · 2048² Bicubic · -1..1]
    PRE --> SAM[SAM ViT-B<br/>窗口 + 全局注意力]
    SAM --> CLIP[DeepCLIP-L<br/>24 层 · 1024+1 Tokens]
    CLIP --> PROJ[Projector<br/>2048 → 1280 · 2D Tile Tag]
    PROJ --> LM[DeepSeek-V2 MoE<br/>12 层 · 64 专家取 6]
    LM --> SVG[流式 SVG<br/>WebKit 实时渲染 + DOM 树]
```

```text
Sources/
  Pic2SVGKit/     纯 Swift MLX 推理内核（SAM、DeepCLIP、DeepSeek-V2 MoE、Bicubic、SVGExtract）
  Pic2SVGApp/     SwiftUI + WebKit 原生 macOS 客户端（画布、图层、对比、代码编辑、模型下载）
  Pic2SVGCLI/     `pic2svg` 命令行工具
  Pic2SVGCheck/   逐层数值对齐校验工具（对拍 Python MLX 参考实现）
```

关键工程实现：

- **权重在线重映射**：直接读取官方 `baidu/Unlimited-SVG` safetensors，加载时自动堆叠 64 个 MoE 专家矩阵并将 4-D 卷积转为 NHWC，无需离线转换。
- **像素级预处理对齐**：复刻 Pillow `BICUBIC` 重采样核函数与 uint8 取整逻辑，与参考实现像素 MAE 达 `1.9e-5`。
- **流水线 MoE 解码**：prefill 阶段按专家排序执行 `gatherMM`，解码阶段通过 `asyncEval` 提前排队下一步 GPU 计算。
- **可控显存的 SAM 全局注意力**：对 16,384 token 的相对位置偏置按 1,024 查询分块计算，降低峰值内存占用。

## 性能基准

在 **Apple M2（16 GB）** 上使用 `examples/chart.png`（417 tokens）背靠背实测（完整测试方法见 [docs/BENCHMARK.md](docs/BENCHMARK.md)）：

| 实现方案 | 模型加载 | 视觉编码 | Prefill | 解码速度 | 总耗时 | 峰值内存 |
|---|---:|---:|---:|---:|---:|---:|
| 官方 PyTorch · MPS · BF16 | — | 14.3 s | 8.2 s | 27.7 tok/s | 37.6 s | ~8.8 GiB |
| 官方 PyTorch · CPU · BF16 † | — | 270.0 s | 25.0 s | 19.5 tok/s | 309.0 s | — |
| 参考 Python MLX · BF16 | — | 5.5 s | 1.6 s | 54.9 tok/s | 14.7 s | 7.3 GiB |
| 参考 Python MLX · INT8 | — | 5.6 s | 1.4 s | 92–104 tok/s | 11.5 s | 4.6 GiB |
| **Pic2SVGKit (Swift) · BF16** | 2.5–5.0 s | 5.2–5.8 s | 1.6 s | 46–60 tok/s | 13–15 s | ~8.2 GB |
| **Pic2SVGKit (Swift) · INT8** | **1.9 s**（缓存后） | 5.0–5.2 s | 1.7 s | **95–102 tok/s** | **~11 s** | **~5–6 GB** |
| **Pic2SVGKit (Swift) · INT4 专家** | **1.2–1.4 s** | **4.7–5.3 s** | 1.8–2.1 s | **106–118 tok/s** | **10.6–11.7 s** | **~3–4 GB** |

- **对比官方 PyTorch（Mac）**：相对 MPS，视觉编码提速 2.6×、Prefill 提速 5×、解码提速 2×；相对 CPU 端到端提速约 30×。
- **INT8 量化收益**：解码速度翻倍（`95–102 tok/s`），峰值内存降至约 `5–6 GB`，16 GB 内存 Mac 可稳定流畅运行；首次使用时会在模型目录生成 `pic2svg-int8/` 磁盘缓存（约 3.7 GB，耗时约 10 s）。
- **单图耗时构成（INT8）**：视觉编码约占 45%（4 个 16,384-token 全局注意力块，属算力受限，随 GPU 规模线性提升）、解码约 35%、Prefill 约 15%。

<sub>† 使用 `examples/testdata.png`（257 tokens）测试。上方展示的 15 节点云架构图（`Xylolabs/Unlimited-SVG-MLX-8bit`）在 M2 上实测：加载 2.0 s + 视觉编码 4.99 s + Prefill 1.77 s + 生成 4,296 tokens（74.6 tok/s）。</sub>

## 致谢与依赖

- **基础模型**：[baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)（MIT）—— 百度 ERNIE Multimodal Team（基于 DeepSeek-OCR 与 DeepSeek-V2 构建的 `3.34B` MoE 模型）
- **架构与数值对齐基准**：[cjyhjy/unlimited-svg-apple-silicon](https://github.com/cjyhjy/unlimited-svg-apple-silicon)（MIT）
- **核心依赖**：[ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift) · [huggingface/swift-transformers](https://github.com/huggingface/swift-transformers)
