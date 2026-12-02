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
    /// Resize an interleaved RGB Float32 image (values 0...255) with Pillow "BICUBIC" semantics.
    /// Pillow scales the filter support by 1/scale when downscaling (antialiased) and uses a = -0.5.
    public static func resize(_ src: [Float], width: Int, height: Int,
                              toWidth: Int, toHeight: Int) -> [Float] {
        precondition(src.count == width * height * 3)
        // Precompute per-axis tables: for each output coord, the list of (input index, weight).
        func table(inN: Int, outN: Int) -> [(idx: [Int], w: [Float])] {
            var tables: [(idx: [Int], w: [Float])] = []
            tables.reserveCapacity(outN)
            let scale = Float(outN) / Float(inN)
            let filterScale: Float = scale < 1.0 ? 1.0 / scale : 1.0
            let support: Float = 2.0 * filterScale
            let a: Float = -0.5
            for o in 0..<outN {
                let center = (Float(o) + 0.5) / scale - 0.5
                let start = Int(floor(center - support)) + 1
                let end = Int(floor(center + support)) + 1   // exclusive
                var idx: [Int] = []
                var w: [Float] = []
                for p in start..<end {
                    let d = Float(p) - center
                    let wt = cubic(d / filterScale, a: a)
                    let cp = min(max(p, 0), inN - 1)
                    idx.append(cp)
                    w.append(wt)
                }
                // Pillow accumulates in bounds and normalizes by the weight sum.
                let sum = w.reduce(0, +)
                if abs(sum) > 1e-8 {
                    w = w.map { $0 / sum }
                }
                tables.append((idx, w))
            }
            return tables
        }

        let ty = table(inN: height, outN: toHeight)
        let tx = table(inN: width, outN: toWidth)

        // Horizontal pass: (h, w, 3) -> (h, outW, 3)
        var mid = [Float](repeating: 0, count: height * toWidth * 3)
        src.withUnsafeBufferPointer { sb in
            mid.withUnsafeMutableBufferPointer { mb in
                let srcPtr = sb.baseAddress!
                let dstPtr = mb.baseAddress!
                DispatchQueue.concurrentPerform(iterations: height) { y in
                    let rowSrc = y * width
                    let rowDst = y * toWidth
                    for ox in 0..<toWidth {
                        let (idx, w) = tx[ox]
                        var r: Float = 0, g: Float = 0, b: Float = 0
                        for k in 0..<idx.count {
                            let s = (rowSrc + idx[k]) * 3
                            let wt = w[k]
                            r += srcPtr[s] * wt
                            g += srcPtr[s + 1] * wt
                            b += srcPtr[s + 2] * wt
                        }
                        let d = (rowDst + ox) * 3
                        dstPtr[d] = r; dstPtr[d + 1] = g; dstPtr[d + 2] = b
                    }
                }
            }
        }

        // Vertical pass: (h, outW, 3) -> (outH, outW, 3)
        var dst = [Float](repeating: 0, count: toHeight * toWidth * 3)
        mid.withUnsafeBufferPointer { mb in
            dst.withUnsafeMutableBufferPointer { db in
                let midPtr = mb.baseAddress!
                let dstPtr = db.baseAddress!
                DispatchQueue.concurrentPerform(iterations: toHeight) { oy in
                    let (idx, w) = ty[oy]
                    let rowDst = oy * toWidth
                    for x in 0..<toWidth {
                        var r: Float = 0, g: Float = 0, b: Float = 0
                        for k in 0..<idx.count {
                            let s = (idx[k] * toWidth + x) * 3
                            let wt = w[k]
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
