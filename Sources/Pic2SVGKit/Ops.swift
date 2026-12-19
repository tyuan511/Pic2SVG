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

    init(bag: WeightBag, key: String, stride: Int = 1, padding: Int = 0, bias: Bool) throws {
        self.weight = try bag.get(key)
        self.bias = bias ? try bag.get(key.replacingOccurrences(of: ".weight", with: ".bias")) : nil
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
    let groupSize: Int
    let bits: Int

    /// Dense (BF16) layer.
    init(weight: MLXArray, bias: MLXArray?) {
        dense = Linear(weight: weight, bias: bias)
        wq = nil; scales = nil; biases = nil
        self.bias = nil
        groupSize = 64
        bits = 16
    }

    private init(dense: Linear?, wq: MLXArray?, scales: MLXArray?, biases: MLXArray?, bias: MLXArray?,
                 groupSize: Int = 64, bits: Int = 8) {
        self.dense = dense
        self.wq = wq
        self.scales = scales
        self.biases = biases
        self.bias = bias
        self.groupSize = groupSize
        self.bits = bits
    }

    /// Concatenate multiple QLinear layers along the output dimension (axis 0).
    /// Group-64 affine quantization groups along the input axis, so concatenating
    /// weights, scales, and biases along axis 0 is mathematically exact.
    static func fused(_ layers: [QLinear]) -> QLinear {
        precondition(!layers.isEmpty)
        if layers[0].dense != nil {
            let w = MLX.concatenated(layers.map { $0.dense!.weight }, axis: 0)
            let b: MLXArray? = layers[0].dense!.bias != nil
                ? MLX.concatenated(layers.map { $0.dense!.bias! }, axis: 0)
                : nil
            return QLinear(weight: w, bias: b)
        }
        let gs = layers[0].groupSize
        let bt = layers[0].bits
        precondition(layers.allSatisfy { $0.groupSize == gs && $0.bits == bt })
        let wq = MLX.concatenated(layers.map { $0.wq! }, axis: 0)
        let sc = MLX.concatenated(layers.map { $0.scales! }, axis: 0)
        let bi = MLX.concatenated(layers.map { $0.biases! }, axis: 0)
        let b: MLXArray? = layers[0].bias != nil
            ? MLX.concatenated(layers.map { $0.bias! }, axis: 0)
            : nil
        return QLinear(dense: nil, wq: wq, scales: sc, biases: bi, bias: b, groupSize: gs, bits: bt)
    }

    /// Slice a range of output rows from a fused QLinear (used when exporting cache).
    func sliceOutputs(_ range: Range<Int>) -> QLinear {
        if let dense {
            return QLinear(weight: dense.weight[range, 0...], bias: dense.bias.map { $0[range] })
        }
        return QLinear(dense: nil,
                       wq: wq![range, 0...],
                       scales: scales![range, 0...],
                       biases: biases.map { $0[range, 0...] },
                       bias: bias.map { $0[range] },
                       groupSize: groupSize,
                       bits: bits)
    }

    /// Reads `base.weight` (+ `.bias`) from the bag; quantizes when the bag says so,
    /// unless the bag already holds a quantized tensor (`base.scales` present).
    /// When `targetBits` is provided and lower than a pre-quantized tensor's bit width,
    /// dequantizes and re-quantizes once at load time.
    init(bag: WeightBag, key: String, quantize: Bool, targetBits: Int = 8) throws {
        let base = key.hasSuffix(".weight") ? String(key.dropLast(7)) : key
        let w = try bag.get(base + ".weight")
        let b = bag.optional(base + ".bias")
        let gs = 64
        if let sc = bag.optional(base + ".scales") {
            let bi = bag.optional(base + ".biases") ?? MLXArray(0)
            let inferredBits = (w.dim(-1) * 32) / (sc.dim(-1) * gs)
            if quantize && targetBits < inferredBits {
                let deq = MLX.dequantized(w, scales: sc, biases: bi, groupSize: gs, bits: inferredBits, mode: .affine)
                let (q, newSc, newBi) = MLX.quantized(deq, groupSize: gs, bits: targetBits, mode: .affine)
                dense = nil; wq = q; scales = newSc; biases = newBi ?? MLXArray(0); bias = b
                groupSize = gs; bits = targetBits
            } else {
                dense = nil; wq = w; scales = sc; biases = bi; bias = b
                groupSize = gs; bits = inferredBits
            }
        } else if quantize {
            let (q, sc, bi) = MLX.quantized(w, groupSize: gs, bits: targetBits, mode: .affine)
            dense = nil; wq = q; scales = sc; biases = bi ?? MLXArray(0); bias = b
            groupSize = gs; bits = targetBits
        } else {
            dense = Linear(weight: w, bias: b); wq = nil; scales = nil; biases = nil; self.bias = nil
            groupSize = gs; bits = 16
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

    init(bag: WeightBag, key: String, quantize: Bool) throws {
        let base = key.hasSuffix(".weight") ? String(key.dropLast(7)) : key
        let weight = try bag.get(base + ".weight")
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
