// Ops.swift — thin wrappers over raw MLX ops for layers loaded from checkpoints.
// (MLXNN module weights are `let` constants; a checkpoint-driven loader assigns
// them at construction, so plain structs over raw ops are the cleanest fit.)

import Foundation
import MLX
import MLXFast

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
