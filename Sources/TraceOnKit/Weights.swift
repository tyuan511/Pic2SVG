// Weights.swift — strict weight-bag helper used when constructing modules.

import Foundation
import MLX

/// Wraps a flat [String: MLXArray] dictionary and hands out tensors while
/// tracking consumption so loading can fail loudly on missing/unused keys.
public final class WeightBag {
    public let weights: [String: MLXArray]
    private(set) var consumed: Set<String> = []

    public init(_ weights: [String: MLXArray]) {
        self.weights = weights
    }

    /// Fetch a required tensor.
    public func get(_ key: String) -> MLXArray {
        guard let w = weights[key] else {
            fatalError("WeightBag: missing weight \(key)")
        }
        consumed.insert(key)
        return w
    }

    /// Fetch a linear weight and its optional bias. Reports both as consumed.
    public func linear(_ key: String) -> (weight: MLXArray, bias: MLXArray?) {
        let w = get(key)
        let biasKey = key.components(separatedBy: ".").dropLast().joined(separator: ".") + ".bias"
        let b = optional(biasKey)
        return (w, b)
    }

    /// Fetch an optional tensor (nil if absent).
    public func optional(_ key: String) -> MLXArray? {
        guard weights[key] != nil else { return nil }
        return get(key)
    }

    /// Keys not yet consumed — non-empty means checkpoint/layout mismatch.
    public var remaining: [String] { weights.keys.sorted().filter { !consumed.contains($0) } }
}
