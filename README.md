# TraceOn

**把图片重绘为结构化、可编辑 SVG 的 macOS 原生客户端** —— 基于 [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)（3.3B MoE，每 token 激活 0.5B），推理内核用 **纯 Swift + MLX（Metal）** 实现，不依赖 Python / PyTorch。

- 图表、流程图、界面截图、线稿、Logo → 分组的 `<g id="…">` + `<path>` / `<text>` SVG，带 OCR 文字
- 全程本地，Apple Silicon GPU 原生加速，流式预览边生成边渲染
- 官方 checkpoint 直接加载（无需离线转换），MIT 许可

![architecture](docs/architecture.svg)

## 性能（Apple M2 · 16 GB · Release）

| 精度 | 模型加载 | 视觉编码 | Prefill | 解码 | 峰值统一内存 |
|---|---|---|---|---|---|
| BF16 | 2.5–5 s | 5.5 s | 1.6 s | 45–58 tok/s | ~8.2 GB |
| **INT8（默认）** | 1.9 s（缓存后） | 5.5 s | 1.7 s | **93–102 tok/s** | ~5–6 GB |

INT8 首次使用时把语言模型 + LM 头量化并缓存到模型目录下的 `traceon-int8/`（约 3.7 GB，一次性约 10 s），之后直接加载；视觉编码器始终为 BF16。M1/M2 16 GB 可跑，24 GB 以上更从容。BF16 解码速度与参考 MLX 实现（Python）持平。

### 与参考实现的数值对齐

在逐层对拍（像素 → SAM 12 层 → CLIP 24 层 → 语言模型 12 层 → logits）中，视觉特征余弦 0.9991、首步 logits 余弦 0.998、top-1 token 一致（127993），两张测试图的生成 token 数（266 / 417）与参考完全相同。

## 安装

### 方式一：直接用 .app

```sh
git clone https://github.com/you/traceon && cd traceon
./build-app.sh            # 产物在 dist/TraceOn.app
open dist/TraceOn.app
```

首次启动会提示下载权重（约 6.7 GB，Hugging Face 或 ModelScope 镜像，支持断点续传）。也可以在「模型」菜单里指向一个已有的 checkpoint 目录（包含 `model-00001-of-000001.safetensors`、`tokenizer.json`、`tokenizer_config.json`、`config.json`）。需要 macOS 14+ 与 Apple Silicon。

命令行默认 BF16，加 `--int8` 启用 INT8（同样会生成并复用缓存）。

### 方式二：命令行

```sh
swift build -c release --product svgtrace
.build/release/svgtrace 图片.png --model /path/to/baidu-Unlimited-SVG --out out --stream
```

`--stream` 实时打印生成的 SVG 文本，`--max-tokens N` 限制生成长度。

## 使用

- 拖入 / 粘贴（⌘V）/ 打开（⌘O），或在 Finder 里用 TraceOn 打开图片（会自动开始转换）
- 右侧 WebKit 实时预览流式 SVG；完成后「复制」或「保存」
- 「停止」可随时中断；效果不理想时可重试（⌘⏎）

### 界面

原生 Liquid Glass（macOS 26+，低版本自动回退为毛玻璃材质）：

- 动态极光网格渐变背景，供玻璃表面折射
- 左右两张 `glassEffect` 卡片；编码时图片上有流光扫过，生成时预览卡边框有旋转色光
- 底部控制岛：状态 · token 计数 · 主按钮通过 `glassEffectUnion` 融为一体，token 数字滚动、状态符号呼吸/弹跳
- 原生玻璃工具栏：打开 · 精度切换 · 模型状态 · 设置

**效果最好的图片类型**：图表、示意图、流程图、UI 截图、架构图、线稿、Logo、带文字的标签。自然照片不是目标场景（模型本身的限制）。

## 架构

```mermaid
flowchart LR
    IMG[PNG / JPG] --> PRE[预处理<br/>EXIF · 白底合成 · Pillow-BICUBIC 2048² 灰底居中 · [-1,1]]
    PRE --> SAM[SAM ViT-B<br/>128×128 patch · 窗口/全局注意力 · 32×32×1024]
    SAM --> CLIP[DeepCLIP-L<br/>CLS + 1024 patch · 24 层]
    CLIP --> PROJ[Projector<br/>concat → Linear 2048→1280 · 2D tile tag]
    PROJ --> LM[DeepseekV2 MoE 解码器<br/>12 层 · 64 专家取 6 · 2 共享]
    LM --> SVG[流式 SVG<br/>EOS / &lt;/svg&gt; 停止]
```

```
Sources/
  TraceOnKit/        推理内核（Swift Package 库）
    Config.swift         模型结构常量
    ImagePreprocess.swift 官方预处理流水线的像素级复刻
    Bicubic.swift        Pillow 兼容的双三次重采样 + MLX 位置编码插值
    SAM.swift            DeepEncoder 的 SAM 分支（窗口注意力 + 分解相对位置）
    DeepCLIP.swift       DeepEncoder 的 CLIP 分支
    Language.swift       DeepseekV2 MoE 语言模型 + KV cache（gatherMM 专家路由）
    Model.swift          组装 + 官方 checkpoint 在线重映射
    Tokenizer.swift      HF tokenizer（swift-transformers）+ 增量解码
    Generate.swift       流式贪心解码（GPU/CPU 流水线）
    SVGExtract.swift     SVG 抽取与 XML 校验
  TraceOnApp/        SwiftUI macOS 客户端
  TraceOnCLI/        svgtrace 命令行
  TraceOnCheck/      校验工具（tokenizer / 权重重映射 / 对拍 dump）
```

### 实现要点

- **权重在线重映射**：官方 safetensors 的 64 个专家矩阵在加载时堆叠为 `(64, out, in)` 张量，4-D 卷积权重转为 NHWC，无需离线转换步骤
- **像素级预处理对齐**：Pillow BICUBIC 的核函数、uint8 裁剪取整、放大不加宽核；CoreGraphics 用图像自带色彩空间避免色彩匹配。与参考实现的像素 MAE 为 1.9e-5
- **MoE 路由**：prefill 时按专家 ID 排序后 `gatherMM`（访存合并），解码时走无序路径；首步 logits 与参考对齐
- **流水线解码**：下一步的 GPU 计算在消费当前 token 之前排队（`asyncEval`），GPU 不空转
- **INT8 量化**：语言模型线性层 / 嵌入 / 专家栈按 64 组仿射量化，专家逐个量化后再堆叠避免 BF16 全量物化；转换结果缓存为 safetensors，之后加载不持有 BF16 副本
- **参考实现对拍**：`TraceOnCheck` 工具可导出视觉特征与首步 logits（.npy），用于与 Python MLX 参考实现逐层比对
- **SAM 全局注意力**：16384 token 的相对位置偏置按 1024 查询分块，控制峰值显存

## 与上游的关系

- 模型：`baidu/Unlimited-SVG`（MIT），本仓库不包含权重
- 架构与预处理规格参考了 MIT 许可的参考实现 [cjyhjy/unlimited-svg-apple-silicon](https://github.com/cjyhjy/unlimited-svg-apple-silicon)，并以它作为数值对拍基准；全部 Swift 代码为独立实现
- 依赖：[ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift)、[huggingface/swift-transformers](https://github.com/huggingface/swift-transformers)

## 已知限制

- 仅 Apple Silicon（需要 Metal）；macOS 14+
- 自然照片效果差（SSIM 0.36），这是模型能力边界
- 长输出偶尔重复循环不闭合；客户端会提示未闭合并建议重试
- INT8 相比 BF16 偶有路径分叉（仍为合法 SVG），追求与官方完全一致时切回 BF16

## 路线图

- [x] INT8 量化（解码 ~2×，内存减半）
- [ ] 批量队列 / Finder 快速操作
- [ ] PNG / PDF 导出
- [ ] 按图片类型自动调节温度的重试策略

## 许可

MIT。模型权重为 baidu/Unlimited-SVG 的 MIT 许可。
