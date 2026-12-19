# 性能对比

同一台机器、同一批图片、背靠背运行。图片 `examples/chart.png` 除特别注明（† `examples/testdata.png`）外。

## Apple M4 · 16 GB · macOS 27

> 测试环境：Apple M4（10 核 GPU、16 GB、实测流式读取峰值带宽 `101.4 GB/s`）、macOS 27、Xcode 27.3、Swift 6.4.4、`mlx-swift 0.33.0`、`mlx 0.33.0`、`torch 2.15.0`。官方权重 `baidu/Unlimited-SVG`（`hf-mirror.com`）。

| 实现 | 模型加载 | 视觉编码 | Prefill | 解码 | 生成总时长 | 内存峰值 |
|---|---:|---:|---:|---:|---:|---:|
| 官方 PyTorch · MPS · BF16 | 17.4 s | 8.32 s | 7.49 s | 35.2 tok/s | 27.72 s | ~8.8 GB GPU / 9.4 GB footprint |
| 官方 PyTorch · CPU · BF16 † | 2.3 s | 178.90 s | 18.22 s | 26.5 tok/s | 208.27 s | ~7.2 GB RSS |
| 参考 Python MLX · BF16（热机） | 2.3 s | 3.48 s | 0.65 s | 75.0 tok/s | 9.74 s | ~7.8 GB GPU / 8.9 GB footprint |
| 参考 Python MLX · INT8 + pipeline（热机） | 2.9 s | 2.98 s | 0.78 s | 134.7 tok/s | 6.95 s | ~5.1 GB GPU / 10.2 GB footprint |
| **Pic2SVGKit（Swift）· BF16** | 2.5 s | **2.44–2.65 s** | **0.68–0.70 s** | **76.7–79.5 tok/s** | **8.37–8.75 s** | **8.28 GB** footprint |
| **Pic2SVGKit（Swift）· INT8** | **0.8–1.3 s**（缓存） | **2.38–2.49 s** | **0.35–0.39 s** | **134.3–136.6 tok/s** | **5.76–5.95 s** | **5.55 GB** footprint |
| **Pic2SVGKit（Swift）· INT4 专家** | **0.5–0.9 s**（缓存） | **2.36–2.49 s** | **0.33–0.35 s** | **165.7–172.0 tok/s** | **5.31–5.42 s** | **4.23–4.31 GB** footprint |

† `examples/testdata.png` 补充数据：
- 官方 PyTorch CPU · BF16：`208.27 s`（295 tokens，`26.5 tok/s`）
- **Pic2SVGKit（Swift）· BF16**：`7.65 s`（298 tokens，`73.2 tok/s`，相对 CPU **27.2×**）
- **Pic2SVGKit（Swift）· INT8**：`5.09 s`（294 tokens，`130.2 tok/s`，相对 CPU **40.9×**）
- **Pic2SVGKit（Swift）· INT4 专家**：`4.34 s`（246 tokens，`162.1 tok/s`，相对 CPU **48.0×**）

## 优化拆解（Apple M4，`examples/chart.png`）

相对上一版 M4 默认构建（BF16 `9.45 s` / INT8 `6.95 s` / INT4e `6.44 s`）：

1. **`SwitchGLU` Prefill 解锁 `gather_qmm_rhs` / `gather_mm_rhs`**：排序路径省略 `lhsIndices`（传 `nil`）并使用 1-D `rhsIndices`，让 MLX 满足 `right_sorted_ = true` 并走分块矩阵核。
   - INT8 Prefill **`1.11 s → 0.52 s`（2.1×）**；INT4e Prefill **`1.02 s → 0.49 s`（2.1×）**。
2. **`SAMAttention` 融合 2D 分解式相对位置偏置 FlashAttention Metal Kernel（`sam_fused_relpos_fa_32x32`）**：`BQ=32, BK=32, BD=64`、`uint4` 向量化加载、`fast::exp2` online softmax、直接输出 `(B, H, W, NH*D)` 布局消除转置，彻底取消 192 MiB/chunk bias 物化（4 个全局块共省 ~48 GiB DRAM 流量 + 8 个窗口块 ~1.5 GiB）。
   - INT8 视觉编码 **`2.78 s → 2.38–2.49 s`**，Prefill 进一步降至 **`0.35–0.39 s`（合计 3.0×–3.3×）**。
   - INT4e 视觉编码 **`2.77 s → 2.36–2.49 s`**，Prefill 降至 **`0.33–0.35 s`（合计 3.0×）**。
   - BF16 视觉编码热机 **`3.26 s → 2.44–2.65 s`**，峰值内存 **`8.75 GB → 8.28 GB`**。
3. **`compiledDecodeMoEGate`**：固定 shape 编译 `N=1` MoE 路由（`shapeless: false`），替代耗时偏高的手写 256 线程 Metal gate kernel（INT8 `132 → 136 tok/s`，INT4e `169.7 → 172.0 tok/s`，BF16 `77.6 → 79.5 tok/s`）。

### 可选极速 / 长上下文模式（默认关闭，不改变默认精度）

| 模式（环境变量） | 适用场景 | 实测表现 | 说明 |
|---|---|---|---|
| `LM_HEAD_BITS=4` | INT4e 提速 | `chart.png`: `177.0–186.1 tok/s`，`5.12–5.29 s`，`4.26 GB` | 将 6-bit LM head 降至 4-bit，减少约 41 MB/step 带宽 |
| `LM_HEAD_BITS=4 MLP_BITS=4` | INT4e 极限速度 | `chart.png`: `194.4–196.5 tok/s`（`testdata.png` 最高 `201.4 tok/s`） | 二次量化会改变部分输出，因此未设为默认 |
| `KV_BITS=8` / `KV_BITS=4` | 长上下文 SVG（4k–16k tok） | 12 层注意力微基准：`L=8192` `4.50 → 3.05 / 1.62 ms`；`L=16384` `8.43 → 6.15 / 3.22 ms` | 短图 `chart.png` 上 BF16 KV 最快（`172 tok/s` vs 8-bit `150` / 4-bit `170`），因此保持默认 BF16 |

### 实测已排除的优化方向（Apple M4）

- Vision `FP16` vs `BF16`：SAM 全局 `240.9 vs 241.4 ms`、CLIP MLP `187.2 vs 187.2 ms`（无收益，保持 BF16 防溢出）。
- Vision `SAM MLP` INT8 量化：`46.6 → 59.9 ms`（算力受限，慢 28%）。
- `gelu_approx` / `compiled gelu`：`46.6 → 50.0–54.8 ms`（慢 13–17%）。
- 手写 `fused_moe_gate_e64_k6` Metal kernel：INT8 解码反而降到 `128–132 tok/s`（已回退）。

---

## 复现

```sh
# Pic2SVGKit（swiftbuild）
.build/out/Products/Release/pic2svg examples/chart.png --model /path/to/DL --out out --no-stream [--int8 | --int4e]
# 可选极速 / 长上下文模式
LM_HEAD_BITS=4 .build/out/Products/Release/pic2svg examples/chart.png --model /path/to/DL --out out --no-stream --int4e
KV_BITS=4 .build/out/Products/Release/pic2svg examples/chart.png --model /path/to/DL --out out --no-stream --int4e
# 参考 MLX
python -m unlimited_svg.run examples/chart.png --model /path/to/DL --device mlx --precision {bf16,int8} --out out --cache-mib 512 [--pipeline]
# 官方 PyTorch（需 torch==2.15.0，2.16+ 已移除 torch.jit.script）
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m unlimited_svg.run examples/chart.png --model /path/to/DL --device {mps,cpu} --precision bf16 --out out
```
