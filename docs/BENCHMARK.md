# 性能对比（Apple M2 · 16 GB · macOS 27）

同一台机器、同一批图片、背靠背运行。图片 `examples/chart.png`（417 token）除特别注明外。

## 各实现对比

| 实现 | 视觉编码 | Prefill | 解码 | 生成总时长 | GPU 峰值内存 |
|---|---:|---:|---:|---:|---:|
| 官方 PyTorch 代码 · MPS · BF16 | 14.3 s | 8.2 s | 27.7 tok/s | 37.6 s | ~8.8 GiB |
| 官方 PyTorch 代码 · CPU · BF16 † | 270 s | 25 s | 19.5 tok/s | 309 s | — |
| 参考 Python MLX · BF16 | 5.5 s | 1.6 s | 54.9 tok/s | 14.7 s | 7.3 GiB |
| 参考 Python MLX · INT8 + pipeline | 5.6 s | 1.4 s | 92–104 tok/s | 11.5 s | 4.6 GiB |
| **Pic2SVGKit（Swift）· BF16** | 5.2–5.8 s | 1.6 s | 46–60 tok/s | 13–15 s | 8.2 GB 进程峰值 |
| **Pic2SVGKit（Swift）· INT8** | 5.0–5.2 s | 1.7 s | 95–102 tok/s | ~11 s | 5–6 GB 进程峰值 |
| **Pic2SVGKit（Swift）· INT4 专家 (`xylolabs-4bit`)** | 4.67–5.27 s | 1.84–2.17 s | **105.6–117.5 tok/s** | **10.55–11.71 s** | ~3–4 GB 进程峰值 |

† `examples/testdata.png`（257 token）。"参考 Python MLX" = cjyhjy/unlimited-svg-apple-silicon，
"官方 PyTorch 代码" 通过该仓库的 `--device mps/cpu` 路径运行百度发布的建模脚本。

BF16 解码速度在 46–60 tok/s 间波动，属 M2 在持续 GPU 负载下的热节流，三者同条件。

## 结论

- **对官方代码在 Mac 上的运行**：视觉编码 2.6×、prefill 5×、解码 2×（MPS）；相对 CPU 端到端约 30×。这来自 MLX 对 Metal 的直接利用，而非算法改动。
- **对现有最优的 Apple Silicon 实现（参考 Python MLX）**：BF16 持平（同一套 MLX 内核）；Swift 版本的价值在于无 Python 运行时的单二进制、更快的冷启动，以及原生 GUI。
- **INT8 量化**：解码 2×，峰值内存减半，两张测试图输出 token 数与 BF16 相同（chart 417）或仍为合法 SVG（testdata 307 vs 266）。
- **单张图时间构成**（INT8）：视觉编码 5.2 s（45%）、解码 4.4 s（35%）、prefill 1.7 s（15%）。视觉编码是 4 个 16384-token 全局注意力块，属算力受限，随 GPU 线性缩放（参考实现在 M5 Pro 上为 0.75 s）。
- **官方 CUDA / vLLM 路径**：官方未公布逐 token 性能，本机无法测量。

## 复现

```sh
# Pic2SVGKit
.build/release/pic2svg examples/chart.png --model DL --out out --no-stream [--int8]
# 参考 MLX
python -m unlimited_svg.run examples/chart.png --model DL --device mlx --precision {bf16,int8} --out out --cache-mib 512 [--pipeline]
# 官方 PyTorch
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m unlimited_svg.run examples/chart.png --model DL --device {mps,cpu} --precision bf16 --out out
```
