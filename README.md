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
- **Pipelined MoE decoding**: Queues the next GPU step with `asyncEval` while consuming the current token, compiles the `N = 1` MoE router (`compiledDecodeMoEGate`), and omits `lhsIndices` on sorted prefill so MLX dispatches the tiled `gather_qmm_rhs` / `gather_mm_rhs` kernel (~3× faster prefill).
- **Fused SAM FlashAttention Metal kernel**: Computes 2D decomposed relative position bias on the fly inside a `simdgroup_matrix` online-softmax kernel (`sam_fused_relpos_fa_32x32`), eliminating the 192 MiB/chunk bias materialization (~48 GiB DRAM traffic across the 4 global blocks), chunking overhead, and post-attention transpose.

## Benchmarks

Measured back-to-back on **Apple M4 (16 GB)** using `examples/chart.png` (416–450 tokens; full methodology and optimization breakdown in [docs/BENCHMARK.md](docs/BENCHMARK.md)):

| Implementation | Model Load | Vision Encode | Prefill | Decode | Total Time | Peak Memory |
|---|---:|---:|---:|---:|---:|---:|
| Official PyTorch · MPS · BF16 | 17.4 s | 8.32 s | 7.49 s | 35.2 tok/s | 27.7 s | ~9.4 GB footprint |
| Official PyTorch · CPU · BF16 † | 2.3 s | 178.90 s | 18.22 s | 26.5 tok/s | 208.3 s | ~7.2 GB RSS |
| Reference Python MLX · BF16 | 2.3 s | 3.48 s | 0.65 s | 75.0 tok/s | 9.7 s | ~7.8 GB GPU / 8.9 GB |
| Reference Python MLX · INT8 + pipeline | 2.9 s | 2.98 s | 0.78 s | 134.7 tok/s | 6.9 s | ~5.1 GB GPU / 10.2 GB |
| **Pic2SVGKit (Swift) · BF16** | 2.5 s | **2.44–2.65 s** | **0.68–0.70 s** | **76.7–79.5 tok/s** | **8.4–8.8 s** | **~8.3 GB** footprint |
| **Pic2SVGKit (Swift) · INT8** | **0.8–1.3 s** (cached) | **2.38–2.49 s** | **0.35–0.39 s** | **134.3–136.6 tok/s** | **5.8–6.0 s** | **~5.6 GB** footprint |
| **Pic2SVGKit (Swift) · INT4 Experts** | **0.5–0.9 s** (cached) | **2.36–2.49 s** | **0.33–0.35 s** | **165.7–172.0 tok/s** | **5.3–5.4 s** | **~4.3 GB** footprint |

- **vs. Official PyTorch on Mac**: Over MPS, BF16 delivers ~3.2× faster vision encoding, ~10.8× faster prefill, 2.2× faster decoding, and ~3.2× faster end-to-end generation (**~27×–48×** end-to-end over CPU on `testdata.png`).
- **vs. Reference Python MLX**: Faster vision encoding (`2.38 s` vs. `2.98 s` in INT8; `2.44 s` vs. `3.48 s` in BF16), **~2× faster prefill** (`0.35 s` vs. `0.78 s`), faster cached cold start (`0.5–1.3 s` vs. `2.9 s`), and ~45% lower process peak memory footprint in INT8 (`~5.6 GB` vs. `~10.2 GB`).
- **Quantization Gains**: `INT8` speeds up decoding by 1.7× (`134–137 tok/s`) and cuts peak memory from `~8.3 GB` to `~5.6 GB`; `INT4 Experts` reaches `166–172 tok/s` at `~4.3 GB` peak memory.
- **Opt-in Fast / Long-Context Modes** (env vars, defaults unchanged): `LM_HEAD_BITS=4` reaches `177–186 tok/s` in INT4e (`5.1–5.3 s` total, `4.26 GB`); `LM_HEAD_BITS=4 MLP_BITS=4` reaches `194–197 tok/s` (`5.0 s` total, up to `201 tok/s` on `testdata.png`); `KV_BITS=4|8` cuts 8k–16k token attention time by **1.5×–2.8×** (e.g. `L=16,384`: `8.43 ms → 3.22 ms` at 4-bit).
- **Per-image Time Breakdown (INT8)**: Decoding (~52%), vision encoding (~41%, compute-bound across four 16,384-token global attention blocks), and prefill (~6%).

<sub>† Measured on `examples/testdata.png` (PyTorch CPU: 208.3 s / 295 tok; Swift BF16: 7.65 s / 298 tok, INT8: 5.09 s / 294 tok, INT4e: 4.34 s / 246 tok).</sub>

## Attribution & Dependencies

- **Model**: [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) (MIT) — Baidu ERNIE Multimodal Team (`3.34B` MoE built on DeepSeek-OCR & DeepSeek-V2)
- **Numerical & Architecture Reference**: [cjyhjy/unlimited-svg-apple-silicon](https://github.com/cjyhjy/unlimited-svg-apple-silicon) (MIT)
- **Core Libraries**: [ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift) · [huggingface/swift-transformers](https://github.com/huggingface/swift-transformers)
