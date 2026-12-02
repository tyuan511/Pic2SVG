<div align="center">

<img src="docs/images/logo.png" alt="Pic2SVG Logo" width="128" />

# Pic2SVG

*Native macOS image vectorization client powered by Baidu Unlimited-SVG — pure Swift + MLX on Apple Silicon, no Python required.*

[![Platform](https://img.shields.io/badge/macOS-15%2B_Apple_Silicon-000000?style=flat-square&logo=apple&logoColor=white)](Package.swift)
[![Swift](https://img.shields.io/badge/Swift-5.10-F05138?style=flat-square&logo=swift&logoColor=white)](Package.swift)
[![Engine](https://img.shields.io/badge/Engine-MLX_Metal-2563eb?style=flat-square)](https://github.com/ml-explore/mlx-swift)
[![Model](https://img.shields.io/badge/Model-Unlimited--SVG_(MIT)-7c3aed?style=flat-square)](https://github.com/baidu/Unlimited-SVG)
[![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)

**English** · [简体中文 (图片矢量化指南)](README_ZH.md)

[Features](#features) • [Screenshots](#screenshots) • [Quick Start](#quick-start) • [Architecture](#architecture) • [Benchmarks](#benchmarks)

</div>

---

**Pic2SVG** turns diagrams, flowcharts, UI screenshots, line art, and logos into **structured, layered, editable SVG** completely locally on Apple Silicon. Built on [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) (3.3B MoE, 0.5B activated per token) with an independent **pure Swift + MLX (Metal)** inference kernel — zero Python or PyTorch runtime dependencies.

Instead of producing a flat soup of traced paths, Pic2SVG preserves semantic `<g id="…">` groups, crisp `<path>` geometry, and OCR-extracted `<text>` elements (`data-ocr`) that you can inspect, edit, and export directly.

<div align="center">
  <img src="docs/images/ui-vector-layers.png" alt="Pic2SVG macOS app showing a vectorized cloud architecture diagram with 162 interactive SVG layers and quick-edit bar" width="900" />
  <br><sub>Vectorized 15-node cloud architecture diagram (4,296 tokens, 162 DOM layers) with interactive bounding box, quick-edit bar, and layer tree.</sub>
</div>

## Features

- **100% Local Image-to-SVG Vectorization** — Runs natively on Apple Silicon GPUs via MLX (Metal). No cloud uploads, no Python environment, and no PyTorch dependencies.
- **Interactive Vector Canvas** — Live streaming WebKit preview while decoding, pan/zoom (`⌘+` / `⌘-` / `⌘0`), checkerboard/light/dark artboards, hover and selection bounding boxes, and direct drag-to-move elements.
- **Layer Tree & Quick-Edit Bar** — Browse and search the SVG DOM hierarchy in the right Layers drawer (`⌘⌥L`), toggle visibility, delete elements, or edit fill colors, `<text>` content, and font sizes inline with undo/redo (`⌘Z` / `⌘⇧Z`).
- **A/B Visual Comparison** — Switch to **Compare** mode for a draggable split-wipe slider or adjustable onion-skin overlay against the original raster image.
- **Live SVG XML Editor** — Built-in monospaced **Code** view with real-time XML validation and one-click apply back to the canvas.
- **Built-in Model Manager & Multi-Format Export** — Downloads pre-quantized `4-bit` (~2.71 GB) or `8-bit` (~3.92 GB) MLX weights with resume support (`hf-mirror.com` or `huggingface.co`), or loads an official `baidu/Unlimited-SVG` checkpoint (`INT4` / `INT8` / `BF16`). Export as `.svg`, clipboard XML, or `1×` / `2×` / `3×` PNG.
- **Bilingual UI (EN / 中文)** — Automatically follows macOS system language or switches instantly between English and Simplified Chinese in **Settings** or the toolbar menu without restarting.

> [!NOTE]
> Unlimited-SVG excels at **diagrams, flowcharts, system architectures, UI screenshots, line art, logos, and labeled graphics**. Natural photographs are outside the model's target domain.

## Screenshots

<div align="center">

| Split-Wipe A/B Comparison | Live SVG XML Code Editor |
| :---: | :---: |
| <img src="docs/images/ui-compare-split.png" alt="Split-wipe comparison between original raster PNG and vectorized SVG" /> | <img src="docs/images/ui-code-editor.png" alt="Built-in SVG XML code editor with live validation" /> |
| **Original PNG vs. Vectorized SVG** (split slider & overlay modes) | **Structured XML Editor** (`<g>`, `<path>`, and `data-ocr` `<text>`) |

</div>

<details>
<summary>More screenshots: Welcome & Drag-and-Drop view</summary>
<br>
<div align="center">
  <img src="docs/images/ui-welcome.png" alt="Pic2SVG welcome screen with drag-and-drop and recent history cards" width="840" />
</div>
</details>

## Quick Start

### Requirements

- **Apple Silicon Mac only** (M1 / M2 / M3 / M4 or newer, Metal GPU — Intel `x86_64` Macs are **not** supported because MLX requires Apple Silicon unified memory)
- **macOS 15.0+**
- **16 GB+ unified memory** recommended for `8-bit` / `INT8` (`4-bit` works on 8 GB Macs)

### Build the macOS App

```sh
git clone https://github.com/tyuan511/Pic2SVG && cd Pic2SVG
./build-app.sh            # Builds dist/Pic2SVG.app
open dist/Pic2SVG.app
```

On first launch, open the model menu in the top-right toolbar (or **Settings**) to download the recommended pre-quantized MLX model (`4-bit` on `< 16 GB` Macs, `8-bit` on `>= 16 GB` Macs), or point Pic2SVG to an existing local `baidu/Unlimited-SVG` checkpoint directory.

> [!TIP]
> You can drag & drop PNG, JPG, WebP, HEIC, or existing `.svg` files onto the window, paste from the clipboard (`⌘⇧V`), or open files directly from Finder with Pic2SVG.

### Use the CLI (`pic2svg`)

```sh
swift build -c release --product pic2svg
.build/release/pic2svg examples/chart.png --model /path/to/Unlimited-SVG --out output --int8 --stream
```

CLI flags:

- `--model <dir>` — Path to a local `baidu/Unlimited-SVG` or pre-quantized MLX directory (default: `DL`)
- `--out <dir>` — Output directory for `output.svg` and `raw.txt` (default: `output`)
- `--int8` / `--int4e` — Enable INT8 or 4-bit expert quantization (with automatic on-disk cache; defaults to `bf16`)
- `--max-tokens <N>` — Override maximum generated tokens
- `--no-stream` — Disable token-by-token stdout streaming

## Architecture

Pic2SVG implements the entire `baidu/Unlimited-SVG` multimodal pipeline in Swift (`Pic2SVGKit`) using `mlx-swift`:

```mermaid
flowchart LR
    IMG[PNG / JPG / WebP] --> PRE[Preprocess<br/>EXIF · 2048² Bicubic · -1..1]
    PRE --> SAM[SAM ViT-B<br/>Window + Global Attention]
    SAM --> CLIP[DeepCLIP-L<br/>24 Layers · 1024+1 Tokens]
    CLIP --> PROJ[Projector<br/>2048 → 1280 · 2D Tile Tag]
    PROJ --> LM[DeepSeek-V2 MoE<br/>12 Layers · 64 Experts Top-6]
    LM --> SVG[Streaming SVG<br/>WebKit Preview + DOM Tree]
```

```text
Sources/
  Pic2SVGKit/     Pure-Swift MLX inference kernel (SAM, DeepCLIP, DeepSeek-V2 MoE, Bicubic, SVGExtract)
  Pic2SVGApp/     Native SwiftUI + WebKit macOS desktop app (canvas, layers, compare, code editor, downloader)
  Pic2SVGCLI/     `pic2svg` command-line tool
  Pic2SVGCheck/   Numerical parity & layer-by-layer verification against Python MLX
```

Key implementation details:

- **On-the-fly checkpoint remapping**: Loads official `baidu/Unlimited-SVG` safetensors directly by stacking the 64 MoE expert matrices and converting 4-D convolutions to NHWC at load time, with optional one-time cached `INT8` quantization.
- **Pixel-exact preprocessing**: Matches Pillow's `BICUBIC` resampling kernel and uint8 rounding (`1.9e-5` pixel MAE vs. reference).
- **Pipelined MoE decoding**: Queues the next GPU step with `asyncEval` while consuming the current token and uses sorted `gatherMM` during prefill.
- **Memory-bounded SAM attention**: Chunks 16,384-token global attention relative position bias in 1,024-query blocks to keep peak unified memory low.

## Benchmarks

Measured back-to-back on **Apple M2 (16 GB)** using `examples/chart.png` (417 tokens; full methodology in [docs/BENCHMARK.md](docs/BENCHMARK.md)):

| Implementation | Model Load | Vision Encode | Prefill | Decode | Total Time | Peak Memory |
|---|---:|---:|---:|---:|---:|---:|
| Official PyTorch · MPS · BF16 | — | 14.3 s | 8.2 s | 27.7 tok/s | 37.6 s | ~8.8 GiB |
| Official PyTorch · CPU · BF16 † | — | 270.0 s | 25.0 s | 19.5 tok/s | 309.0 s | — |
| Reference Python MLX · BF16 | — | 5.5 s | 1.6 s | 54.9 tok/s | 14.7 s | 7.3 GiB |
| Reference Python MLX · INT8 | — | 5.6 s | 1.4 s | 92–104 tok/s | 11.5 s | 4.6 GiB |
| **Pic2SVGKit (Swift) · BF16** | 2.5–5.0 s | 5.2–5.8 s | 1.6 s | 46–60 tok/s | 13–15 s | ~8.2 GB |
| **Pic2SVGKit (Swift) · INT8** | **1.9 s** (cached) | 5.0–5.2 s | 1.7 s | **95–102 tok/s** | **~11 s** | **~5–6 GB** |
| **Pic2SVGKit (Swift) · INT4 Experts** | **1.2–1.4 s** | **4.7–5.3 s** | 1.8–2.1 s | **106–118 tok/s** | **10.6–11.7 s** | **~3–4 GB** |

- **vs. Official PyTorch on Mac**: 2.6× faster vision encoding, 5× faster prefill, and 2× faster decoding over MPS (~30× end-to-end over CPU).
- **INT8 Quantization**: ~2× decode throughput (`95–102 tok/s`) and lower peak memory (`~5–6 GB` vs. `~8.2 GB` in BF16), making 16 GB Macs comfortable. First-run on-disk INT8 cache creation takes ~10 s (~3.7 GB).
- **Per-image Time Breakdown (INT8)**: Vision encoding (~45%, compute-bound across four 16,384-token global attention blocks), decoding (~35%), and prefill (~15%).

<sub>† Measured on `examples/testdata.png` (257 tokens). On the 15-node cloud architecture diagram shown above (`Xylolabs/Unlimited-SVG-MLX-8bit`), `pic2svg` completed on M2 in 2.0 s load + 4.99 s vision encode + 1.77 s prefill + 4,296 tokens at 74.6 tok/s.</sub>

## Attribution & Dependencies

- **Model**: [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) (MIT) — Baidu ERNIE Multimodal Team (`3.34B` MoE built on DeepSeek-OCR & DeepSeek-V2)
- **Numerical & Architecture Reference**: [cjyhjy/unlimited-svg-apple-silicon](https://github.com/cjyhjy/unlimited-svg-apple-silicon) (MIT)
- **Core Libraries**: [ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift) · [huggingface/swift-transformers](https://github.com/huggingface/swift-transformers)
