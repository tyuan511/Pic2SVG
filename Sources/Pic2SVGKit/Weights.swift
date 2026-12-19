// Weights.swift — strict weight-bag helper used when constructing modules.

import Foundation
import MLX

/// Wraps a flat [String: MLXArray] dictionary and hands out tensors while
/// tracking consumption so loading can fail loudly on missing/unused keys.
public final class WeightBag {
    public private(set) var weights: [String: MLXArray]
    private(set) var consumed: Set<String> = []
    /// When true, language-model linears / experts / embeddings are quantized to
    /// INT8 (group 64) as they are read.
    public var quantizeLanguage = false
    /// Bit width for the routed-expert stacks (8 or 4).
    public var expertBits = 8

    public init(_ weights: [String: MLXArray]) {
        self.weights = weights
    }

    /// Fetch a required tensor.
    public func get(_ key: String) throws -> MLXArray {
        guard let w = weights[key] else {
            throw Pic2SVGError.badCheckpoint("缺少权重张量: \(key)")
        }
        consumed.insert(key)
        return w
    }

    /// Fetch a linear weight and its optional bias. Reports both as consumed.
    public func linear(_ key: String) throws -> (weight: MLXArray, bias: MLXArray?) {
        let w = try get(key)
        let biasKey = key.components(separatedBy: ".").dropLast().joined(separator: ".") + ".bias"
        let b = optional(biasKey)
        return (w, b)
    }

    /// Fetch an optional tensor (nil if absent).
    public func optional(_ key: String) -> MLXArray? {
        guard let w = weights[key] else { return nil }
        consumed.insert(key)
        return w
    }

    /// Drops all held tensors (after the model has been constructed).
    public func release() { weights.removeAll() }

    /// Keys not yet consumed — non-empty means checkpoint/layout mismatch.
    public var remaining: [String] { weights.keys.sorted().filter { !consumed.contains($0) } }
}
