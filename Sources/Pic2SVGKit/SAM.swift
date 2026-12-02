// SAM.swift — SAM ViT-B encoder ("sam_model") of the DeepEncoder.
//
// Input:  (1, 2048, 2048, 3) NHWC, normalized to [-1, 1]
// Output: (1, 32, 32, 1024)  NHWC — 1024 compressed visual tokens
//
// 128×128 patch grid (patch 16 over 2048); absolute pos embeds bicubically
// interpolated 64→128 (antialiased Keys cubic a = -0.5); 12 blocks with 14×14
// windowed attention except indexes {2, 5, 8, 11} which use global attention
// with decomposed relative position embeddings (tables linearly interpolated
// when the grid exceeds the pretraining size); neck convs; two stride-2 convs.

import Foundation
import MLX
import MLXNN

// MARK: - Relative position helpers

/// Linearly interpolate a relative-position table of shape (L, C) to the queried
/// size. Mirrors SAM's `get_rel_pos` including the q/k coordinate scaling.
func samRelPos(qSize: Int, kSize: Int, relPos: MLXArray) -> MLXArray {
    let maxRelDist = 2 * max(qSize, kSize) - 1
    let dtype = relPos.dtype
    var table = relPos
    if relPos.dim(0) != maxRelDist {
        // (L, C) -> (1, C, L); linear interpolation along the table axis.
        let src = relPos.asType(.float32).transposed(1, 0)[.newAxis, 0..., 0...]  // (1, C, L)
        let scale = Float(relPos.dim(0)) / Float(maxRelDist)
        let indices = MLX.maximum((MLX.arange(0, maxRelDist, dtype: .float32) + 0.5) * scale - 0.5, MLXArray(0))
        let idxFloor = MLX.floor(indices).asType(.int32)
        let idxCeil = MLX.minimum(idxFloor + 1, MLXArray(Int32(relPos.dim(0) - 1)))
        let weight = indices - idxFloor.asType(.float32)
        let lo = MLX.take(src, idxFloor, axis: 2)                    // (1, C, maxRelDist)
        let hi = MLX.take(src, idxCeil, axis: 2)
        let wLo = (1 - weight)[.newAxis, .newAxis, 0...]                 // (1, 1, maxRelDist)
        let wHi = weight[.newAxis, .newAxis, 0...]
        let resized = (lo * wLo + hi * wHi).asType(dtype)
        table = resized.reshaped(-1, maxRelDist).transposed(1, 0)    // (maxRelDist, C)
    }
    // Scale coords with the short-side ratio, then index the table.
    let ratioQK = max(Float(kSize) / Float(qSize), 1.0)
    let ratioKQ = max(Float(qSize) / Float(kSize), 1.0)
    let qCoords = MLX.arange(0, qSize, dtype: .float32)[0..., .newAxis] * ratioQK
    let kCoords = MLX.arange(0, kSize, dtype: .float32)[.newAxis, 0...] * ratioKQ
    let relCoords = (qCoords - kCoords) + (Float(kSize) - 1.0) * ratioKQ
    return MLX.take(table, relCoords.asType(.int32), axis: 0)        // (qSize, kSize, C)
}

/// Decomposed relative position bias. q: (B, qh*qw, C). Returns biases shaped
/// (B, qh*qw, kh, 1) and (B, qh*qw, 1, kw) whose broadcast sum is (B, q, k).
func samAddDecomposedRelPos(_ q: MLXArray, relPosH: MLXArray, relPosW: MLXArray,
                            qSize: (Int, Int), kSize: (Int, Int)) -> (MLXArray, MLXArray) {
    let (qh, qw) = qSize
    let (kh, kw) = kSize
    let rh = samRelPos(qSize: qh, kSize: kh, relPos: relPosH)        // (qh, kh, C)
    let rw = samRelPos(qSize: qw, kSize: kw, relPos: relPosW)        // (qw, kw, C)

    let B = q.dim(0), C = q.dim(2)
    let rq = q.reshaped(B, qh, qw, C)
    // rel[b,h,w,k] = Σc rq[b,h,w,c] · r[h,k,c]
    let relH = MLX.matmul(rq, rh.transposed(0, 2, 1))                // (B, qh, qw, kh)   einsum bhwc,hkc->bhwk
    // For the width axis the w dim must be the batch: einsum bhwc,wkc->bhwk
    let relW = MLX.matmul(rq.transposed(0, 2, 1, 3),                  // (B, qw, qh, C)
                          rw.transposed(0, 2, 1))                     // (qw, C, kw)
        .transposed(0, 2, 1, 3)                                        // (B, qh, qw, kw)
    let biasH = relH[0..., 0..., 0..., 0..., .newAxis].reshaped(B, qh * qw, kh, 1)
    let biasW = relW[0..., 0..., 0..., .newAxis, 0...].reshaped(B, qh * qw, 1, kw)
    return (biasH, biasW)
}

// MARK: - Attention

public final class SAMAttention {
    /// Query-chunk size for the windowed/global attention; tunable for profiling.
    public static var chunkSize = 1024
    var biasMs = 0.0, sdpaMs = 0.0
    let numHeads: Int
    let headDim: Int
    let scale: Float

    let qkv: Linear
    let proj: Linear
    let relPosH: MLXArray
    let relPosW: MLXArray
    private var relPosCache: (h: Int, w: Int, rhT: MLXArray, rwT: MLXArray)?

    /// Fused Metal kernel for decomposed 2D relative position bias:
    ///   out[bh, q, kh * W + kw] = relH[bh, start + q, kh] + relW[bh, start + q, kw]
    /// Avoids slicing/reshaping `relH`/`relW` and performs coalesced writes.
    private static let biasKernel = MLXFast.metalKernel(
        name: "sam_decomposed_bias",
        inputNames: ["rel_h", "rel_w", "params"],
        outputNames: ["out"],
        source: """
            uint kw = thread_position_in_grid.x;
            uint kh0 = thread_position_in_grid.y * 8;
            uint bq = thread_position_in_grid.z;
            uint start = params[0];
            uint n = params[1];
            uint total_bq = params[2];
            if (kw >= W || bq >= total_bq) return;
            uint bh = bq / n;
            uint q = bq - bh * n;
            uint row = bh * L + (start + q);
            float w_val = float(rel_w[row * W + kw]);
            uint h_base = row * H;
            uint out_base = bq * (H * W) + kw;
            for (uint i = 0; i < 8; ++i) {
                uint kh = kh0 + i;
                if (kh < H) {
                    out[out_base + kh * W] = T(float(rel_h[h_base + kh]) + w_val);
                }
            }
        """
    )

    init(bag: WeightBag, prefix: String, dim: Int, numHeads: Int) {
        self.numHeads = numHeads
        self.headDim = dim / numHeads
        self.scale = pow(Float(self.headDim), -0.5)

        let qkvL = Linear(weight: bag.get("\(prefix).attn.qkv.weight"), bias: bag.get("\(prefix).attn.qkv.bias"))
        qkv = qkvL
        let projL = Linear(weight: bag.get("\(prefix).attn.proj.weight"), bias: bag.get("\(prefix).attn.proj.bias"))
        proj = projL
        relPosH = bag.get("\(prefix).attn.rel_pos_h")
        relPosW = bag.get("\(prefix).attn.rel_pos_w")
    }

    /// Bias variant under test (0 = original, 1 = expandedDimensions, 2 = broadcast_to).
    public static var biasVariant = ProcessInfo.processInfo.environment["BIAS_VARIANT"].flatMap { Int($0) } ?? 1

    /// (B·heads, L, kh, 1) + (B·heads, L, 1, kw) → (B, heads, n, L) additive mask chunk.
    /// Slicing straight into a broadcast add is pathologically slow in MLX (~7×);
    /// expanding on fresh axes first hits the fast elementwise path.
    static func makeBias(biasH: MLXArray, biasW: MLXArray, start: Int, end: Int,
                         B: Int, numHeads: Int, L: Int) -> MLXArray {
        let n = end - start
        switch biasVariant {
        case 0:
            return (biasH[0..., start..<end, 0..., 0...] + biasW[0..., start..<end, 0..., 0...])
                .reshaped(B, numHeads, n, L)
        case 1:
            // Drop the singleton axes first so the add runs on plain 3-D strided views.
            let kh = biasH.dim(2), kw = biasW.dim(3)
            let h = biasH[0..., start..<end, 0..., 0...].reshaped(B * numHeads, n, kh)
            let w = biasW[0..., start..<end, 0..., 0...].reshaped(B * numHeads, n, kw)
            return (h[0..., 0..., 0..., .newAxis] + w[0..., 0..., .newAxis, 0...])
                .reshaped(B, numHeads, n, L)
        default:
            let kh = biasH.dim(2), kw = biasW.dim(3)
            let h = biasH[0..., start..<end, 0..., 0...].reshaped(B * numHeads, n, kh)
            let w = biasW[0..., start..<end, 0..., 0...].reshaped(B * numHeads, n, kw)
            let shape: [Int] = [B * numHeads, n, kh, kw]
            return (MLX.broadcast(h[0..., 0..., 0..., .newAxis], to: shape)
                    + MLX.broadcast(w[0..., 0..., .newAxis, 0...], to: shape))
                .reshaped(B, numHeads, n, L)
        }
    }

    /// Compute (B, numHeads, end-start, H*W) additive bias from contiguous
    /// relH (B*numHeads, L, H) and relW (B*numHeads, L, W).
    static func makeBiasMetal(relH: MLXArray, relW: MLXArray, start: Int, end: Int,
                              B: Int, numHeads: Int, H: Int, W: Int) -> MLXArray {
        let L = H * W
        let n = end - start
        let bh = B * numHeads
        let totalBQ = bh * n
        let params = MLXArray([UInt32(start), UInt32(n), UInt32(totalBQ)])
        let gridY = (H + 7) / 8
        let tgX = W <= 256 ? W : 128
        let tgY = (tgX * 2 <= 256 && gridY % 2 == 0) ? 2 : 1
        return biasKernel(
            [relH, relW, params],
            template: [("T", relH.dtype), ("L", L), ("H", H), ("W", W)],
            grid: (W, gridY, totalBQ),
            threadGroup: (tgX, tgY, 1),
            outputShapes: [[B, numHeads, n, L]],
            outputDTypes: [relH.dtype]
        )[0]
    }

    /// x: (B, H, W, C) — full grid (global blocks) or windowed batch. Returns same shape.
    func callAsFunction(_ x: MLXArray, applyProj: Bool = true) -> MLXArray {
        let B = x.dim(0), H = x.dim(1), W = x.dim(2), L = H * W

        let qkv = self.qkv(x)
            .reshaped(B, L, 3, numHeads, headDim)
            .transposed(2, 0, 3, 1, 4)                    // (3, B, heads, L, hd)
        let q = qkv[0], k = qkv[1], v = qkv[2]
        perfSink?("att.qkv", qkv)
        // Fold heads into batch for the rel-pos helper (python parity).
        let qFlat = q.reshaped(B * numHeads, L, headDim)
        let rhT: MLXArray
        let rwT: MLXArray
        if let cached = relPosCache, cached.h == H, cached.w == W {
            rhT = cached.rhT
            rwT = cached.rwT
        } else {
            let computedHT = samRelPos(qSize: H, kSize: H, relPos: relPosH).transposed(0, 2, 1)
            let computedWT = samRelPos(qSize: W, kSize: W, relPos: relPosW).transposed(0, 2, 1)
            MLX.eval(computedHT, computedWT)
            relPosCache = (H, W, computedHT, computedWT)
            rhT = computedHT
            rwT = computedWT
        }
        let rq = qFlat.reshaped(B * numHeads, H, W, headDim)
        let relH = MLX.matmul(rq, rhT).reshaped(B * numHeads, L, H)
        let relW = MLX.matmul(rq.transposed(0, 2, 1, 3), rwT)
            .transposed(0, 2, 1, 3)
            .reshaped(B * numHeads, L, W)
        perfSink?("att.relpos", relH)

        let chunk = Self.chunkSize
        let joined: MLXArray
        if L <= chunk {
            let bias = Self.makeBiasMetal(relH: relH, relW: relW, start: 0, end: L,
                                          B: B, numHeads: numHeads, H: H, W: W)
            joined = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, mask: bias)
        } else {
            // Chunked SDPA over query blocks; 1-deep eval keeps live bias (384 MiB)
            // within the 512 MiB MLX allocator cache so the buffer is reused without thrashing.
            var outs: [MLXArray] = []
            outs.reserveCapacity((L + chunk - 1) / chunk)
            var start = 0
            let loopStart = perfSink != nil ? CFAbsoluteTimeGetCurrent() : 0
            while start < L {
                let end = min(start + chunk, L)
                let tb = perfSink != nil ? CFAbsoluteTimeGetCurrent() : 0
                let bias = Self.makeBiasMetal(relH: relH, relW: relW, start: start, end: end,
                                              B: B, numHeads: numHeads, H: H, W: W)
                if perfSink != nil { MLX.eval(bias); biasMs += (CFAbsoluteTimeGetCurrent() - tb) * 1000 }
                let ts = perfSink != nil ? CFAbsoluteTimeGetCurrent() : 0
                let o = MLXFast.scaledDotProductAttention(
                    queries: q[0..., 0..., start..<end, 0...], keys: k, values: v,
                    scale: scale, mask: bias)
                MLX.eval(o)
                if perfSink != nil { sdpaMs += (CFAbsoluteTimeGetCurrent() - ts) * 1000 }
                outs.append(o)
                start = end
            }
            if perfSink != nil { print(String(format: "   [att.loop] L=\(L) B=\(B) chunks=\((L + chunk - 1) / chunk) took %.0f ms (bias %.0f ms, sdpa+mask %.0f ms)", (CFAbsoluteTimeGetCurrent() - loopStart) * 1000, biasMs, sdpaMs)) }
            biasMs = 0; sdpaMs = 0
            joined = MLX.concatenated(outs, axis: 2)                 // (B, heads, L, hd)
        }
        perfSink?("att.sdpa", joined)
        let out = joined                                               // (B, heads, L, hd)
            .reshaped(B, numHeads, H, W, headDim)
            .transposed(0, 2, 3, 1, 4)
            .reshaped(B, H, W, -1)
        perfSink?("att.reshape", out)
        if !applyProj { return out }
        let projected = proj(out)
        perfSink?("att.proj", projected)
        return projected
    }
}

// MARK: - Blocks

final class SAMBlock {
    let norm1: LN
    let norm2: LN
    let attn: SAMAttention
    let lin1: Linear
    let lin2: Linear
    let windowSize: Int

    init(bag: WeightBag, prefix: String, dim: Int, numHeads: Int,
         windowSize: Int) {
        norm1 = LN(weight: bag.get("\(prefix).norm1.weight"), bias: bag.get("\(prefix).norm1.bias"), eps: 1e-6)
        norm2 = LN(weight: bag.get("\(prefix).norm2.weight"), bias: bag.get("\(prefix).norm2.bias"), eps: 1e-6)
        attn = SAMAttention(bag: bag, prefix: prefix, dim: dim, numHeads: numHeads)
        lin1 = Linear(weight: bag.get("\(prefix).mlp.lin1.weight"), bias: bag.get("\(prefix).mlp.lin1.bias"))
        lin2 = Linear(weight: bag.get("\(prefix).mlp.lin2.weight"), bias: bag.get("\(prefix).mlp.lin2.bias"))
        self.windowSize = windowSize
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let shortcut = x
        let a = norm1(x)
        let attended: MLXArray
        if windowSize > 0 {
            let (windows, padHW) = windowPartition(a, windowSize: windowSize)
            perfSink?("blk.partition", windows)
            let w = attn(windows, applyProj: false)
            let unpartitioned = windowUnpartition(w, windowSize: windowSize, padHW: padHW, hw: (x.dim(1), x.dim(2)))
            attended = attn.proj(unpartitioned)
            perfSink?("att.proj", attended)
        } else {
            attended = attn(a)
        }
        let y = shortcut + attended
        let n2 = norm2(y)
        let g = geluExact(lin1(n2))
        perfSink?("blk.mlp1", g)
        let m = lin2(g)
        perfSink?("blk.mlp", m)
        return y + m
    }
}

/// Exact (erf-based) GELU matching `nn.GELU()` defaults (compiled/fused in MLXNN).
func geluExact(_ x: MLXArray) -> MLXArray {
    MLXNN.gelu(x)
}

// MARK: - Window partition

func windowPartition(_ x: MLXArray, windowSize: Int) -> (MLXArray, (Int, Int)) {
    let (B, H, W, C) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
    let padH = (windowSize - H % windowSize) % windowSize
    let padW = (windowSize - W % windowSize) % windowSize
    var padded = x
    if padH > 0 || padW > 0 {
        padded = MLX.padded(x, widths: [IntOrPair((0, 0)), IntOrPair((0, padH)),
                                IntOrPair((0, padW)), IntOrPair((0, 0))])
    }
    let (Hp, Wp) = (H + padH, W + padW)
    let windows = padded
        .reshaped(B, Hp / windowSize, windowSize, Wp / windowSize, windowSize, C)
        .transposed(0, 1, 3, 2, 4, 5)
        .reshaped(-1, windowSize, windowSize, C)
    return (windows, (Hp, Wp))
}

func windowUnpartition(_ windows: MLXArray, windowSize: Int,
                       padHW: (Int, Int), hw: (Int, Int)) -> MLXArray {
    let (Hp, Wp) = padHW
    let (H, W) = hw
    let total = windows.dim(0)
    let B = total / (Hp / windowSize * Wp / windowSize)
    var x = windows
        .reshaped(B, Hp / windowSize, Wp / windowSize, windowSize, windowSize, -1)
        .transposed(0, 1, 3, 2, 4, 5)
        .reshaped(B, Hp, Wp, -1)
    if Hp > H || Wp > W {
        x = x[0..., 0..<H, 0..<W, 0...]
    }
    return x
}

// MARK: - Encoder

final class SAMEncoder {
    let patchEmbed: Conv2
    let posEmbed: MLXArray                              // (1, 64, 64, 768)
    let blocks: [SAMBlock]
    let neckConv1: Conv2
    let neckLN1: LN
    let neckConv2: Conv2
    let neckLN2: LN
    let net2: Conv2
    let net3: Conv2
    private var posEmbedCache: (grid: Int, dtype: DType, pe: MLXArray)?

    init(bag: WeightBag) {
        patchEmbed = Conv2(bag: bag, key: "sam_model.patch_embed.proj.weight", stride: 16, padding: 0, bias: true)
        posEmbed = bag.get("sam_model.pos_embed")

        var bs: [SAMBlock] = []
        for i in 0..<SVGModelConfig.samDepth {
            let window = SVGModelConfig.samGlobalAttnIndexes.contains(i) ? 0 : SVGModelConfig.samWindowSize
            bs.append(SAMBlock(
                bag: bag, prefix: "sam_model.blocks.\(i)",
                dim: SVGModelConfig.samEmbedDim,
                numHeads: SVGModelConfig.samNumHeads,
                windowSize: window))
        }
        blocks = bs

        neckConv1 = Conv2(bag: bag, key: "sam_model.neck.0.weight", stride: 1, padding: 0, bias: false)
        neckLN1 = LN(weight: bag.get("sam_model.neck.1.weight"), bias: bag.get("sam_model.neck.1.bias"), eps: 1e-6)
        neckConv2 = Conv2(bag: bag, key: "sam_model.neck.2.weight", stride: 1, padding: 1, bias: false)
        neckLN2 = LN(weight: bag.get("sam_model.neck.3.weight"), bias: bag.get("sam_model.neck.3.bias"), eps: 1e-6)
        net2 = Conv2(bag: bag, key: "sam_model.net_2.weight", stride: 2, padding: 1, bias: false)
        net3 = Conv2(bag: bag, key: "sam_model.net_3.weight", stride: 2, padding: 1, bias: false)
    }

    /// x: (1, 2048, 2048, 3) → (1, 32, 32, 1024)
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = patchEmbed(x)                                        // (1, 128, 128, 768)
        perfSink?("sam.patch", h)
        // Absolute pos embed: NHWC → NCHW Float32 bicubic 64→128 → NHWC (cached).
        let grid = h.dim(1)
        let pe: MLXArray
        if let cached = posEmbedCache, cached.grid == grid, cached.dtype == h.dtype {
            pe = cached.pe
        } else {
            let computed = bicubicNCHW(posEmbed.transposed(0, 3, 1, 2).asType(.float32),
                                       outH: grid, outW: grid).asType(h.dtype)
                .transposed(0, 2, 3, 1)
            MLX.eval(computed)
            posEmbedCache = (grid, h.dtype, computed)
            pe = computed
        }
        h = h + pe
        perfSink?("sam.posembed", h)
        for (i, blk) in blocks.enumerated() {
            h = blk(h)
            perfSink?("sam.block\(i)", h)
        }
        h = neckLN1(neckConv1(h))
        perfSink?("sam.neckconv", h)
        h = neckLN2(neckConv2(h))
        h = net2(h)                                                  // (1, 64, 64, 512)
        h = net3(h)                                                  // (1, 32, 32, 1024)
        perfSink?("sam.neck", h)
        return h
    }
}
