// Language.swift — DeepseekV2 language model: MHA attention (no MLA),
// RoPE, one dense layer + 11 MoE layers (64 routed experts, top-6, 2 shared),
// growing KV cache. All constants from SVGModelConfig.

import Foundation
import MLX
import MLXNN

// MARK: - KV cache

public final class KVCache {
    private var keys: MLXArray?
    private var values: MLXArray?
    public private(set) var offset = 0
    private let step: Int

    public init(step: Int = 256) {
        self.step = step
    }

    public func update(keys newK: MLXArray, values newV: MLXArray) -> (MLXArray, MLXArray) {
        let prev = offset
        let numNew = newK.dim(2)
        if keys == nil || (prev + numNew) > keys!.dim(2) {
            let b = newK.dim(0), heads = newK.dim(1), hd = newK.dim(3)
            let nSteps = (step + numNew - 1) / step
            let alloc = nSteps * step
            let nk = MLX.zeros([b, heads, alloc, hd], dtype: newK.dtype)
            let nv = MLX.zeros([b, heads, alloc, hd], dtype: newV.dtype)
            if let oldK = keys, let oldV = values {
                let trimmedK = prev % step != 0 ? oldK[0..., 0..., 0..<prev, 0...] : oldK
                let trimmedV = prev % step != 0 ? oldV[0..., 0..., 0..<prev, 0...] : oldV
                keys = MLX.concatenated([trimmedK, nk], axis: 2)
                values = MLX.concatenated([trimmedV, nv], axis: 2)
            } else {
                keys = nk
                values = nv
            }
        }
        offset += numNew
        keys![.ellipsis, prev..<offset, 0...] = newK
        values![.ellipsis, prev..<offset, 0...] = newV
        return (keys![.ellipsis, 0..<offset, 0...], values![.ellipsis, 0..<offset, 0...])
    }

    public func reset() {
        keys = nil
        values = nil
        offset = 0
    }
}

// MARK: - Additive causal mask

/// Additive causal mask (L, L): position offset+r may attend keys ≤ offset+r.
/// Built in float32; callers convert to the active dtype.
func causalMask(length: Int, offset: Int) -> MLXArray {
    let rows = MLX.arange(0, length, dtype: .int32)[0..., .newAxis] + Int32(offset)
    let cols = MLX.arange(0, length, dtype: .int32)[.newAxis, 0...] + Int32(offset)
    let keep = rows .>= cols
    return MLX.where(keep, MLXArray(0.0), MLXArray(Float32(-Double.infinity)))
}

// MARK: - Attention

final class DeepseekAttention {
    let qProj: QLinear
    let kProj: QLinear
    let vProj: QLinear
    let oProj: QLinear
    let scale: Float

    init(bag: WeightBag, prefix: String) {
        func lin(_ key: String) -> QLinear {
            QLinear(bag: bag, key: "\(prefix).\(key).weight", quantize: bag.quantizeLanguage)
        }
        qProj = lin("q_proj")
        kProj = lin("k_proj")
        vProj = lin("v_proj")
        oProj = lin("o_proj")
        scale = pow(Float(SVGModelConfig.headDim), -0.5)
    }

    /// x: (B, L, D)
    func callAsFunction(_ x: MLXArray, mask: MLXArray? = nil, cache: KVCache? = nil) -> MLXArray {
        let b = x.dim(0), l = x.dim(1)
        var q = qProj(x).reshaped(b, l, SVGModelConfig.numAttentionHeads, SVGModelConfig.headDim).transposed(0, 2, 1, 3)
        var k = kProj(x).reshaped(b, l, SVGModelConfig.numKeyValueHeads, SVGModelConfig.headDim).transposed(0, 2, 1, 3)
        var v = vProj(x).reshaped(b, l, SVGModelConfig.numKeyValueHeads, SVGModelConfig.headDim).transposed(0, 2, 1, 3)

        let off = cache?.offset ?? 0
        q = applyRoPE(q, dims: SVGModelConfig.headDim, base: SVGModelConfig.ropeTheta, offset: off)
        k = applyRoPE(k, dims: SVGModelConfig.headDim, base: SVGModelConfig.ropeTheta, offset: off)

        if let cache {
            (k, v) = cache.update(keys: k, values: v)
        }

        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mask)
        let result = oProj(out.transposed(0, 2, 1, 3).reshaped(b, l, -1))
        return result
    }
}

// MARK: - MLPs

final class DeepseekMLP {
    let gateProj: QLinear
    let upProj: QLinear
    let downProj: QLinear

    init(bag: WeightBag, prefix: String, hidden: Int, intermediate: Int) {
        let q = bag.quantizeLanguage
        gateProj = QLinear(bag: bag, key: "\(prefix).gate_proj.weight", quantize: q)
        upProj = QLinear(bag: bag, key: "\(prefix).up_proj.weight", quantize: q)
        downProj = QLinear(bag: bag, key: "\(prefix).down_proj.weight", quantize: q)
    }

    convenience init(bag: WeightBag, prefix: String) {
        self.init(bag: bag, prefix: prefix,
                  hidden: SVGModelConfig.hiddenSize,
                  intermediate: SVGModelConfig.intermediateSize)
    }


    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let g = gateProj(x), u = upProj(x)

        let h = silu(g) * u

        let out = downProj(h)
        return out
    }
}

// MARK: - Switch MoE (routed experts via gatherMM)

/// Stacked expert weights (E, out, in) executed via gatherMM.
final class SwitchLinear {
    let weight: MLXArray          // (E, out, in) BF16, or (E, out, in/4) uint32 when quantized
    let scales: MLXArray?
    let biases: MLXArray?

    /// Reads a stacked expert tensor; quantizes here unless the remap already
    /// produced a quantized stack (scales/biases present in the bag).
    init(bag: WeightBag, key: String) {
        let weight = bag.get("\(key).weight")
        if bag.quantizeLanguage {
            if let s = bag.optional("\(key).scales") {
                self.weight = weight; scales = s; biases = bag.optional("\(key).biases")
            } else {
                let (q, s, b) = MLX.quantized(weight, groupSize: 64, bits: 8, mode: .affine)
                self.weight = q; scales = s; biases = b ?? MLXArray(0)
            }
        } else {
            self.weight = weight; scales = nil; biases = nil
        }
    }

    var isQuantized: Bool { scales != nil }

    /// Explicit gather: `lhs` indexes x's flattened batch dims, `rhs` picks experts.
    func raw(_ x: MLXArray, rhs: MLXArray, lhs: MLXArray, sorted: Bool) -> MLXArray {
        if let scales {
            return gatherQuantizedMM(x, weight, scales: scales, biases: biases,
                                     lhsIndices: lhs.asType(.uint32), rhsIndices: rhs.asType(.uint32),
                                     transpose: true, groupSize: 64, bits: 8, mode: .affine,
                                     sortedIndices: sorted)
        }
        return gatherMM(x, weight.transposed(0, 2, 1), lhsIndices: lhs.asType(.uint32),
                        rhsIndices: rhs.asType(.uint32), sortedIndices: sorted)
    }
}

final class SwitchGLU {
    let gateProj: SwitchLinear
    let upProj: SwitchLinear
    let downProj: SwitchLinear

    init(bag: WeightBag, prefix: String) {
        gateProj = SwitchLinear(bag: bag, key: "\(prefix).switch_mlp.gate_proj")
        upProj = SwitchLinear(bag: bag, key: "\(prefix).switch_mlp.up_proj")
        downProj = SwitchLinear(bag: bag, key: "\(prefix).switch_mlp.down_proj")
    }

    /// x: (N, D); indices: (N, K). Returns (N, K, D).
    /// For prefill-sized batches the (token, expert) pairs are sorted by expert
    /// id so gatherMM reads coalesced; results are scattered back afterwards.
    func callAsFunction(_ x: MLXArray, indices: MLXArray) -> MLXArray {
        let n = indices.dim(0), k = indices.dim(1)
        let useSorted = n >= 64
        let flat = indices.reshaped(n * k)
        var xa = x.expandedDimensions(axis: 1)                       // (N, 1, D)
        var idx2 = indices
        var lhs = MLX.broadcast(MLX.arange(0, n, dtype: .uint32)[0..., .newAxis], to: [n, k])
        var order: MLXArray?
        if useSorted {
            let o = argSort(flat)
            order = o
            idx2 = MLX.take(flat, o).reshaped(n * k, 1)
            let rows = (o.asType(.int32) / MLX.arange(k, k + 1, dtype: .int32)).asType(.int32).reshaped(n * k)
            xa = MLX.take(x, rows, axis: 0).expandedDimensions(axis: 1)   // (N*K, 1, D)
            lhs = MLX.arange(0, n * k, dtype: .uint32).reshaped(n * k, 1)
        }
        let g = gateProj.raw(xa, rhs: idx2, lhs: lhs, sorted: useSorted)
        let u = upProj.raw(xa, rhs: idx2, lhs: lhs, sorted: useSorted)
        let hidden = MLXNN.silu(g) * u
        let rhsDown = useSorted ? idx2 : indices
        let lhsDown = useSorted ? lhs : MLX.arange(0, n * k, dtype: .uint32).reshaped(n, k)
        let d = downProj.raw(hidden, rhs: rhsDown, lhs: lhsDown, sorted: useSorted)
        var out = d.reshaped(n * k, -1)
        if let order {
            out = MLX.take(out, argSort(order), axis: 0)              // inverse permutation
        }
        return out.reshaped(n, k, -1)
    }
}

final class MoEGate {
    let weight: MLXArray                        // (64, 1280)
    let topK: Int

    init(bag: WeightBag, prefix: String) {
        weight = bag.get("\(prefix).gate.weight")
        topK = SVGModelConfig.numExpertsPerTok
    }

    /// x: (N, D). Returns (indices (N, K) int32, weights (N, K)).
    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        // Upstream computes gate logits + softmax in float32.
        let logits = MLX.matmul(x.asType(.float32), weight.transposed(-1, -2).asType(.float32))
        let scores = softmax(logits, axis: -1)
        let sortedIdx = argSort(-scores, axis: -1)                      // descending by score
        let topIdx = sortedIdx[0..., 0..<topK]
        let topWeights = MLX.takeAlong(scores, topIdx, axis: -1)
        // norm_topk_prob = false, routed_scaling_factor = 1.0 → weights pass through.
        return (topIdx, topWeights)
    }
}

final class DeepseekMoE {
    let gate: MoEGate
    let switchMLP: SwitchGLU
    let sharedExperts: DeepseekMLP

    init(bag: WeightBag, prefix: String) {
        let mlp = prefix + ".mlp"
        gate = MoEGate(bag: bag, prefix: mlp)
        switchMLP = SwitchGLU(bag: bag, prefix: mlp)
        sharedExperts = DeepseekMLP(
            bag: bag, prefix: "\(mlp).shared_experts",
            hidden: SVGModelConfig.hiddenSize,
            intermediate: SVGModelConfig.moeIntermediateSize * SVGModelConfig.nSharedExperts)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), l = x.dim(1), d = x.dim(2)
        let flat = x.reshaped(b * l, d)
        let (idx, wt) = gate(flat)

        let expertOut = switchMLP(flat, indices: idx)                    // (N, K, D)
        let summed = MLX.sum(expertOut.asType(.float32) * wt.asType(.float32)[0..., 0..., .newAxis],
                             axis: 1)
            .asType(x.dtype)
            .reshaped(b, l, d)
        let shared = sharedExperts(x)
        return summed + shared
    }
}

// MARK: - Decoder layer

final class DeepseekDecoderLayer {
    let selfAttn: DeepseekAttention
    let mlp: DeepseekMLP?          // layer 0 only
    let moe: DeepseekMoE?          // layers 1..11
    let inputLayerNorm: RMN
    let postAttentionLayerNorm: RMN

    init(bag: WeightBag, layerIdx: Int) {
        let prefix = "language.layers.\(layerIdx)"
        selfAttn = DeepseekAttention(bag: bag, prefix: "\(prefix).self_attn")
        if layerIdx < SVGModelConfig.firstKDenseReplace {
            mlp = DeepseekMLP(bag: bag, prefix: "\(prefix).mlp")
            moe = nil
        } else {
            mlp = nil
            moe = DeepseekMoE(bag: bag, prefix: prefix)
        }
        inputLayerNorm = RMN(weight: bag.get("\(prefix).input_layernorm.weight"), eps: SVGModelConfig.rmsNormEps)
        postAttentionLayerNorm = RMN(weight: bag.get("\(prefix).post_attention_layernorm.weight"), eps: SVGModelConfig.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: KVCache?) -> MLXArray {
        let n = inputLayerNorm(x)
        let a = selfAttn(n, mask: mask, cache: cache)
        let h = x + a
        let pn = postAttentionLayerNorm(h)
        let f: MLXArray
        if let moe {
            f = moe(pn)
        } else {
            f = mlp!(pn)
        }
        return h + f
    }
}

// MARK: - Language model

public final class DeepseekLanguageModel {
    let embed: QEmbedding
    let layers: [DeepseekDecoderLayer]
    let norm: RMN

    init(bag: WeightBag) {
        embed = QEmbedding(bag: bag, key: "language.embed_tokens.weight", quantize: bag.quantizeLanguage)
        var ls: [DeepseekDecoderLayer] = []
        for i in 0..<SVGModelConfig.numHiddenLayers {
            ls.append(DeepseekDecoderLayer(bag: bag, layerIdx: i))
        }
        layers = ls
        norm = RMN(weight: bag.get("language.norm.weight"), eps: SVGModelConfig.rmsNormEps)
    }

    public func makeCaches() -> [KVCache] {
        (0..<layers.count).map { _ in KVCache() }
    }

    /// Returns normalized hidden states (B, L, D).
    func forward(inputIds: MLXArray? = nil, inputsEmbeds: MLXArray? = nil,
                 caches: [KVCache]? = nil, causal: Bool) -> MLXArray {
        let h: MLXArray
        if let e = inputsEmbeds {
            h = e
        } else {
            h = embed(inputIds!)
        }

        let mask: MLXArray?
        if causal && h.dim(1) > 1 {
            let length = h.dim(1)
            let offset = caches?.first?.offset ?? 0
            let m = causalMask(length: length, offset: offset)
                .reshaped(1, 1, length, length)
                .asType(h.dtype)
            mask = m
        } else {
            mask = nil
        }

        var out = h
        for (i, layer) in layers.enumerated() {
            out = layer(out, mask: mask, cache: caches?[i])
        }
        return norm(out)
    }
}
