// Ops.swift — thin wrappers over raw MLX ops for layers loaded from checkpoints.
// (MLXNN module weights are `let` constants; a checkpoint-driven loader assigns
// them at construction, so plain structs over raw ops are the cleanest fit.)

import Foundation
import MLX
import MLXFast
import MLXNN

struct LN {
    let weight: MLXArray?
    let bias: MLXArray?
    let eps: Float

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.layerNorm(x, weight: weight, bias: bias, eps: eps)
    }
}

struct RMN {
    let weight: MLXArray
    let eps: Float

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight, eps: eps)
    }
}

/// NHWC convolution via MLX.conv2d; remapOfficial already stores (O, KH, KW, I).
struct Conv2 {
    let weight: MLXArray
    let bias: MLXArray?
    let stride: Int
    let padding: Int

    init(bag: WeightBag, key: String, stride: Int = 1, padding: Int = 0, bias: Bool) {
        self.weight = bag.get(key)
        self.bias = bias ? bag.get(key.replacingOccurrences(of: ".weight", with: ".bias")) : nil
        self.stride = stride
        self.padding = padding
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = MLX.conv2d(x, weight, stride: [stride, stride], padding: [padding, padding])
        if let bias { return y + bias }
        return y
    }
}

/// RoPE application helper.
func applyRoPE(_ x: MLXArray, dims: Int, base: Float, offset: Int) -> MLXArray {
    MLXFast.RoPE(x, dimensions: dims, traditional: false, base: base, scale: 1, offset: offset)
}

/// Embedding lookup (weight (V, D), ids (…,)).
func embedLookup(_ weight: MLXArray, _ ids: MLXArray) -> MLXArray {
    MLX.take(weight, ids, axis: 0)
}

// MARK: - Quantized linear layers (INT8, group size 64, affine)

/// Linear layer with optional per-group affine quantization. Used for the
/// language model and LM head (the vision tower stays BF16).
struct QLinear {
    let dense: Linear?
    let wq: MLXArray?
    let scales: MLXArray?
    let biases: MLXArray?
    let bias: MLXArray?
    let groupSize = 64
    let bits = 8

    /// Dense (BF16) layer.
    init(weight: MLXArray, bias: MLXArray?) {
        dense = Linear(weight: weight, bias: bias)
        wq = nil; scales = nil; biases = nil
        self.bias = nil
    }

    /// Reads `key.weight` (+ bias) from the bag; quantizes when the bag says so.
    /// Reads `base.weight` (+ `.bias`) from the bag; quantizes when the bag says so,
    /// unless the bag already holds a quantized tensor (`base.scales` present: INT8 cache).
    init(bag: WeightBag, key: String, quantize: Bool) {
        let base = key.hasSuffix(".weight") ? String(key.dropLast(7)) : key
        let w = bag.get(base + ".weight")
        let b = bag.optional(base + ".bias")
        if let sc = bag.optional(base + ".scales") {
            dense = nil; wq = w; scales = sc; biases = bag.optional(base + ".biases") ?? MLXArray(0); bias = b
        } else if quantize {
            let (q, sc, bi) = MLX.quantized(w, groupSize: groupSize, bits: bits, mode: .affine)
            dense = nil; wq = q; scales = sc; biases = bi ?? MLXArray(0); bias = b
        } else {
            dense = Linear(weight: w, bias: b); wq = nil; scales = nil; biases = nil; self.bias = nil
        }
    }

    var weight: MLXArray { dense?.weight ?? wq! }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let dense { return dense(x) }
        let y = MLX.quantizedMM(x, wq!, scales: scales!, biases: biases, transpose: true,
                                groupSize: groupSize, bits: bits, mode: .affine)
        if let bias { return y + bias }
        return y
    }
}

/// Embedding table with optional quantization (gather + dequantize rows).
struct QEmbedding {
    let dense: MLXArray?
    let wq: MLXArray?
    let scales: MLXArray?
    let biases: MLXArray?
    let groupSize = 64
    let bits = 8

    init(bag: WeightBag, key: String, quantize: Bool) {
        let base = key.hasSuffix(".weight") ? String(key.dropLast(7)) : key
        let weight = bag.get(base + ".weight")
        if let sc = bag.optional(base + ".scales") {
            dense = nil; wq = weight; scales = sc; biases = bag.optional(base + ".biases") ?? MLXArray(0)
        } else if quantize {
            let (q, sc, bi) = MLX.quantized(weight, groupSize: groupSize, bits: bits, mode: .affine)
            dense = nil; wq = q; scales = sc; biases = bi ?? MLXArray(0)
        } else {
            dense = weight; wq = nil; scales = nil; biases = nil
        }
    }

    var weight: MLXArray { dense ?? wq! }

    func callAsFunction(_ ids: MLXArray) -> MLXArray {
        if let dense { return MLX.take(dense, ids, axis: 0) }
        let rows = MLX.take(wq!, ids, axis: 0)
        let s = MLX.take(scales!, ids, axis: 0)
        let b = biases.map { MLX.take($0, ids, axis: 0) }
        return MLX.dequantized(rows, scales: s, biases: b, groupSize: groupSize, bits: bits, mode: .affine)
    }
}
