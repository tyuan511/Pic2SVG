// Bicubic.swift — bicubic interpolation matching PyTorch/Pillow semantics.
//
// Two variants:
//  - `bicubicNCHW`: pure MLX graph interpolation used for positional-embedding
//    resizing (SAM 64→128, DeepCLIP 16→32). Matches the antialiased path of
//    `torch.nn.functional.interpolate(mode="bicubic", antialias=True)` which
//    uses Keys' cubic with a = -0.5 and no support widening on upscaling.
//  - `pilResizeRGB`: CPU Float32 separable bicubic resample with Pillow
//    "BICUBIC" semantics (a = -0.5, filter support widened by 1/scale when
//    downscaling) used for exact input preprocessing parity.

import Foundation
import MLX

/// Bicubic-interpolate an NCHW tensor with the Pillow antialiased cubic kernel (a = -0.5).
/// Input/output are Float32; other dtypes are converted and converted back.
func bicubicNCHW(_ x: MLXArray, outH: Int, outW: Int, stream: StreamOrDevice = .default) -> MLXArray {
    let inputDtype = x.dtype
    let f32 = x.asType(.float32)
    let (B, C, inH, inW) = (f32.dim(0), f32.dim(1), f32.dim(2), f32.dim(3))

    // Coordinate mapping (align_corners = false), PyTorch default:
    //   src = (dst + 0.5) / out * in - 0.5
    let yOut = ((MLX.arange(0, outH, dtype: .float32) + 0.5) / Float(outH) * Float(inH) - 0.5)
    let xOut = ((MLX.arange(0, outW, dtype: .float32) + 0.5) / Float(outW) * Float(inW) - 0.5)

    // Pillow antialiased cubic: a = -0.5; upscale keeps support 2 (no widening).
    let taps = 5  // conservative: 2 * support + 1 with support = 2
    func weightTable(_ coords: MLXArray, inSize: Int) -> (pix: MLXArray, w: MLXArray) {
        let support: Float = 2.0
        let start = MLX.floor(coords - support).asType(.int32) + 1          // (n,)
        let offsets = MLX.arange(0, taps, dtype: .int32)                     // (taps,)
        let pix = start[0..., .newAxis] + offsets[.newAxis, 0...]           // (n, taps)
        let dist = coords[0..., .newAxis] - pix.asType(.float32)            // (n, taps)
        let w = cubicWeight(dist, a: -0.5)
        let mask = MLX.logicalAnd(pix .>= 0, pix .< inSize)
        let wMasked = w * mask.asType(.float32)
        let pixClamped = MLX.clip(pix, min: 0, max: inSize - 1)
        let wNorm = wMasked / (MLX.sum(wMasked, axis: -1, keepDims: true) + 1e-8)
        return (pixClamped, wNorm)
    }

    let (pixY, wy) = weightTable(yOut, inSize: inH)   // (outH, taps)
    let (pixX, wx) = weightTable(xOut, inSize: inW)   // (outW, taps)

    // Height pass: gather rows (B, C, outH*taps, inW) → contract taps
    let flatY = pixY.flattened()
    var tmp = f32[0..., 0..., flatY, 0...]                          // (B, C, outH*taps, inW)
    tmp = tmp.reshaped(B, C, outH, taps, inW)
    tmp = MLX.sum(tmp * wy[.newAxis, .newAxis, 0..., 0..., .newAxis], axis: 3)  // (B, C, outH, inW)

    // Width pass
    let flatX = pixX.flattened()
    var out = tmp[0..., 0..., 0..., flatX]                          // (B, C, outH, outW*taps)
    out = out.reshaped(B, C, outH, outW, taps)
    out = MLX.sum(out * wx[.newAxis, .newAxis, .newAxis, 0..., 0...], axis: 4)  // (B, C, outH, outW)

    return out.asType(inputDtype)
}

/// Keys' cubic convolution kernel weight, `a` = -0.5 (Pillow) or -0.75 (PyTorch non-antialiased).
private func cubicWeight(_ t: MLXArray, a: Float) -> MLXArray {
    let at = MLX.abs(t)
    let at2 = at * at
    let at3 = at2 * at
    let w1 = (a + 2.0) * at3 - (a + 3.0) * at2 + 1.0
    let w2 = a * at3 - 5.0 * a * at2 + 8.0 * a * at - 4.0 * a
    return MLX.where(at .<= 1.0, w1, MLX.where(at .< 2.0, w2, MLX.zeros(like: t)))
}

// MARK: - Pillow-compatible CPU bicubic resize (Float32 RGB planes)

public enum PILResize {
    private struct FlatTable {
        let offsets: [Int]
        let counts: [Int]
        let indices: [Int32]
        let weights: [Float]
    }

    /// Resize an interleaved RGB Float32 image (values 0...255) with Pillow "BICUBIC" semantics.
    /// Pillow scales the filter support by 1/scale when downscaling (antialiased) and uses a = -0.5.
    public static func resize(_ src: [Float], width: Int, height: Int,
                              toWidth: Int, toHeight: Int) -> [Float] {
        precondition(src.count == width * height * 3)
        // Precompute flat per-axis tables to avoid per-pixel array ARC traffic.
        func table(inN: Int, outN: Int) -> FlatTable {
            var offsets: [Int] = []
            var counts: [Int] = []
            var indices: [Int32] = []
            var weights: [Float] = []
            offsets.reserveCapacity(outN)
            counts.reserveCapacity(outN)
            let scale = Float(outN) / Float(inN)
            let filterScale: Float = scale < 1.0 ? 1.0 / scale : 1.0
            let support: Float = 2.0 * filterScale
            let a: Float = -0.5
            let estTaps = max(5, Int(ceil(support * 2.0)) + 2)
            indices.reserveCapacity(outN * estTaps)
            weights.reserveCapacity(outN * estTaps)
            for o in 0..<outN {
                let center = (Float(o) + 0.5) / scale - 0.5
                let start = Int(floor(center - support)) + 1
                let end = Int(floor(center + support)) + 1   // exclusive
                let base = indices.count
                var sum: Float = 0
                for p in start..<end {
                    let d = Float(p) - center
                    let wt = cubic(d / filterScale, a: a)
                    let cp = min(max(p, 0), inN - 1)
                    indices.append(Int32(cp))
                    weights.append(wt)
                    sum += wt
                }
                let count = indices.count - base
                // Pillow accumulates in bounds and normalizes by the weight sum.
                if abs(sum) > 1e-8 {
                    let invSum = 1.0 / sum
                    for k in base..<(base + count) {
                        weights[k] *= invSum
                    }
                }
                offsets.append(base)
                counts.append(count)
            }
            return FlatTable(offsets: offsets, counts: counts, indices: indices, weights: weights)
        }

        let ty = table(inN: height, outN: toHeight)
        let tx = table(inN: width, outN: toWidth)

        // Horizontal pass: (h, w, 3) -> (h, outW, 3)
        var mid = [Float](repeating: 0, count: height * toWidth * 3)
        src.withUnsafeBufferPointer { sb in
            mid.withUnsafeMutableBufferPointer { mb in
                tx.offsets.withUnsafeBufferPointer { txOff in
                    tx.counts.withUnsafeBufferPointer { txCnt in
                        tx.indices.withUnsafeBufferPointer { txIdx in
                            tx.weights.withUnsafeBufferPointer { txW in
                                let srcPtr = sb.baseAddress!
                                let dstPtr = mb.baseAddress!
                                let offPtr = txOff.baseAddress!
                                let cntPtr = txCnt.baseAddress!
                                let idxPtr = txIdx.baseAddress!
                                let wPtr = txW.baseAddress!
                                DispatchQueue.concurrentPerform(iterations: height) { y in
                                    let rowSrc = y * width
                                    var d = y * toWidth * 3
                                    for ox in 0..<toWidth {
                                        let base = offPtr[ox]
                                        let cnt = cntPtr[ox]
                                        var r: Float = 0, g: Float = 0, b: Float = 0
                                        for k in base..<(base + cnt) {
                                            let s = (rowSrc + Int(idxPtr[k])) * 3
                                            let wt = wPtr[k]
                                            r += srcPtr[s] * wt
                                            g += srcPtr[s + 1] * wt
                                            b += srcPtr[s + 2] * wt
                                        }
                                        dstPtr[d] = r; dstPtr[d + 1] = g; dstPtr[d + 2] = b
                                        d += 3
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Vertical pass: (h, outW, 3) -> (outH, outW, 3)
        var dst = [Float](repeating: 0, count: toHeight * toWidth * 3)
        mid.withUnsafeBufferPointer { mb in
            dst.withUnsafeMutableBufferPointer { db in
                ty.offsets.withUnsafeBufferPointer { tyOff in
                    ty.counts.withUnsafeBufferPointer { tyCnt in
                        ty.indices.withUnsafeBufferPointer { tyIdx in
                            ty.weights.withUnsafeBufferPointer { tyW in
                                let midPtr = mb.baseAddress!
                                let dstPtr = db.baseAddress!
                                let offPtr = tyOff.baseAddress!
                                let cntPtr = tyCnt.baseAddress!
                                let idxPtr = tyIdx.baseAddress!
                                let wPtr = tyW.baseAddress!
                                DispatchQueue.concurrentPerform(iterations: toHeight) { oy in
                                    let base = offPtr[oy]
                                    let cnt = cntPtr[oy]
                                    let rowDst = oy * toWidth
                                    for x in 0..<toWidth {
                                        var r: Float = 0, g: Float = 0, b: Float = 0
                                        for k in base..<(base + cnt) {
                                            let s = (Int(idxPtr[k]) * toWidth + x) * 3
                                            let wt = wPtr[k]
                                            r += midPtr[s] * wt
                                            g += midPtr[s + 1] * wt
                                            b += midPtr[s + 2] * wt
                                        }
                                        let o = (rowDst + x) * 3
                                        // Pillow stores uint8: clip overshoot/undershoot, round half up.
                                        dstPtr[o] = clip8(r); dstPtr[o + 1] = clip8(g); dstPtr[o + 2] = clip8(b)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return dst
    }

    private static func clip8(_ v: Float) -> Float {
        let c = min(max(v, 0), 255)
        return (c + 0.5).rounded(.down)
    }

    private static func cubic(_ x: Float, a: Float) -> Float {
        let ax = abs(x)
        let ax2 = ax * ax
        let ax3 = ax2 * ax
        if ax <= 1 {
            return (a + 2) * ax3 - (a + 3) * ax2 + 1
        } else if ax < 2 {
            return a * ax3 - 5 * a * ax2 + 8 * a * ax - 4 * a
        }
        return 0
    }
}
