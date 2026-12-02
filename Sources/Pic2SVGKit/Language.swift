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

    public init(step: Int = 1024) {
        self.step = step
    }

    public func update(keys newK: MLXArray, values newV: MLXArray) -> (MLXArray, MLXArray) {
        let prev = offset
        let numNew = newK.dim(2)
        if keys == nil || (prev + numNew) > keys!.dim(2) {
            let b = newK.dim(0), heads = newK.dim(1), hd = newK.dim(3)
            let needed = keys == nil ? max(2048, numNew + step) : numNew
            let nSteps = (step + needed - 1) / step
            let alloc = nSteps * step
            let nk = MLX.zeros([b, heads, alloc, hd], dtype: newK.dtype)
            let nv = MLX.zeros([b, heads, alloc, hd], dtype: newV.dtype)
            if let oldK = keys, let oldV = values {
                let trimmedK = prev != oldK.dim(2) ? oldK[0..., 0..., 0..<prev, 0...] : oldK
                let trimmedV = prev != oldV.dim(2) ? oldV[0..., 0..., 0..<prev, 0...] : oldV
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

    /// Rewind the logical write cursor without reallocating backing buffers.
    public func rollback(to newOffset: Int) {
        precondition(newOffset >= 0 && newOffset <= offset)
        offset = newOffset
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

// MARK: - Compiled elementwise kernels

private let compiledSwiGLU: ([MLXArray]) -> [MLXArray] = MLX.compile(shapeless: true) { args in
    let g = args[0], u = args[1]
    return [g * sigmoid(g) * u]
}

private let compiledMoECombine: ([MLXArray]) -> [MLXArray] = MLX.compile(shapeless: true) { args in
    let expertOut = args[0], wt = args[1], sharedFlat = args[2]
    let summed = MLX.sum(expertOut.asType(.float32) * wt, axis: 1)
        .asType(sharedFlat.dtype)
    return [summed + sharedFlat]
}

// MARK: - Attention

final class DeepseekAttention {
    let qkvProj: QLinear
    let oProj: QLinear
    let scale: Float

    init(bag: WeightBag, prefix: String) {
        func lin(_ key: String) -> QLinear {
            QLinear(bag: bag, key: "\(prefix).\(key).weight", quantize: bag.quantizeLanguage)
        }
        qkvProj = QLinear.fused([lin("q_proj"), lin("k_proj"), lin("v_proj")])
        oProj = lin("o_proj")
        scale = pow(Float(SVGModelConfig.headDim), -0.5)
    }

    /// x: (B, L, D)
    func callAsFunction(_ x: MLXArray, maskMode: MLXFast.ScaledDotProductAttentionMaskMode = .none, cache: KVCache? = nil) -> MLXArray {
        let b = x.dim(0), l = x.dim(1)
        let qkv = qkvProj(x)
        let parts = MLX.split(qkv, parts: 3, axis: -1)
        var q = parts[0].reshaped(b, l, SVGModelConfig.numAttentionHeads, SVGModelConfig.headDim).transposed(0, 2, 1, 3)
        var k = parts[1].reshaped(b, l, SVGModelConfig.numKeyValueHeads, SVGModelConfig.headDim).transposed(0, 2, 1, 3)
        var v = parts[2].reshaped(b, l, SVGModelConfig.numKeyValueHeads, SVGModelConfig.headDim).transposed(0, 2, 1, 3)

        let off = cache?.offset ?? 0
        q = applyRoPE(q, dims: SVGModelConfig.headDim, base: SVGModelConfig.ropeTheta, offset: off)
        k = applyRoPE(k, dims: SVGModelConfig.headDim, base: SVGModelConfig.ropeTheta, offset: off)

        if let cache {
            (k, v) = cache.update(keys: k, values: v)
        }

        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: maskMode)
        let result = oProj(out.transposed(0, 2, 1, 3).reshaped(b, l, -1))
        return result
    }
}

// MARK: - MLPs

final class DeepseekMLP {
    let gateUpProj: QLinear
    let downProj: QLinear
    let intermediate: Int

    init(bag: WeightBag, prefix: String, hidden: Int, intermediate: Int) {
        let q = bag.quantizeLanguage
        self.intermediate = intermediate
        let gate = QLinear(bag: bag, key: "\(prefix).gate_proj.weight", quantize: q)
        let up = QLinear(bag: bag, key: "\(prefix).up_proj.weight", quantize: q)
        gateUpProj = QLinear.fused([gate, up])
        downProj = QLinear(bag: bag, key: "\(prefix).down_proj.weight", quantize: q)
    }

    convenience init(bag: WeightBag, prefix: String) {
        self.init(bag: bag, prefix: prefix,
                  hidden: SVGModelConfig.hiddenSize,
                  intermediate: SVGModelConfig.intermediateSize)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gu = gateUpProj(x)
        let parts = MLX.split(gu, parts: 2, axis: -1)
        let h = compiledSwiGLU([parts[0], parts[1]])[0]
        return downProj(h)
    }
}

// MARK: - Switch MoE (routed experts via gatherMM)

/// Stacked expert weights (E, out, in) executed via gatherMM.
final class SwitchLinear {
    let weight: MLXArray          // (E, out, in) BF16, or (E, out, in·bits/32) uint32 when quantized
    let scales: MLXArray?
    let biases: MLXArray?
    let bits: Int

    /// Reads a stacked expert tensor; quantizes here unless the remap already
    /// produced a quantized stack (scales/biases present in the bag).
    init(bag: WeightBag, key: String) {
        let weight = bag.get("\(key).weight")
        bits = bag.expertBits
        if bag.quantizeLanguage {
            if let s = bag.optional("\(key).scales") {
                self.weight = weight; scales = s; biases = bag.optional("\(key).biases") ?? MLXArray(0)
            } else {
                let (q, s, b) = MLX.quantized(weight, groupSize: 64, bits: bag.expertBits, mode: .affine)
                self.weight = q; scales = s; biases = b ?? MLXArray(0)
            }
        } else {
            self.weight = weight; scales = nil; biases = nil
        }
    }

    private init(weight: MLXArray, scales: MLXArray?, biases: MLXArray?, bits: Int) {
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.bits = bits
    }

    static func fused(_ a: SwitchLinear, _ b: SwitchLinear) -> SwitchLinear {
        precondition(a.bits == b.bits)
        let w = MLX.concatenated([a.weight, b.weight], axis: 1)
        let s = (a.scales != nil && b.scales != nil) ? MLX.concatenated([a.scales!, b.scales!], axis: 1) : nil
        let bi = (a.biases != nil && b.biases != nil) ? MLX.concatenated([a.biases!, b.biases!], axis: 1) : nil
        return SwitchLinear(weight: w, scales: s, biases: bi, bits: a.bits)
    }

    func sliceOutputs(_ range: Range<Int>) -> SwitchLinear {
        SwitchLinear(weight: weight[0..., range, 0...],
                     scales: scales.map { $0[0..., range, 0...] },
                     biases: biases.map { $0[0..., range, 0...] },
                     bits: bits)
    }

    var isQuantized: Bool { scales != nil }

    /// Explicit gather: `lhs` indexes x's flattened batch dims, `rhs` picks experts.
    func raw(_ x: MLXArray, rhs: MLXArray, lhs: MLXArray, sorted: Bool) -> MLXArray {
        let lhsU = lhs.dtype == .uint32 ? lhs : lhs.asType(.uint32)
        let rhsU = rhs.dtype == .uint32 ? rhs : rhs.asType(.uint32)
        if let scales {
            return gatherQuantizedMM(x, weight, scales: scales, biases: biases,
                                     lhsIndices: lhsU, rhsIndices: rhsU,
                                     transpose: true, groupSize: 64, bits: bits, mode: .affine,
                                     sortedIndices: sorted)
        }
        return gatherMM(x, weight.transposed(0, 2, 1), lhsIndices: lhsU,
                        rhsIndices: rhsU, sortedIndices: sorted)
    }
}

final class SwitchGLU {
    let gateUpProj: SwitchLinear
    let downProj: SwitchLinear
    let intermediate: Int
    private static let decodeLhs = MLX.zeros([1, SVGModelConfig.numExpertsPerTok], dtype: .uint32)
    private static let decodeLhsDown = MLX.arange(0, SVGModelConfig.numExpertsPerTok, dtype: .uint32)
        .reshaped(1, SVGModelConfig.numExpertsPerTok)

    init(bag: WeightBag, prefix: String) {
        let gate = SwitchLinear(bag: bag, key: "\(prefix).switch_mlp.gate_proj")
        let up = SwitchLinear(bag: bag, key: "\(prefix).switch_mlp.up_proj")
        intermediate = gate.weight.dim(1)
        gateUpProj = SwitchLinear.fused(gate, up)
        downProj = SwitchLinear(bag: bag, key: "\(prefix).switch_mlp.down_proj")
    }

    /// x: (N, D); indices: (N, K). Returns (N, K, D).
    /// For prefill-sized batches the (token, expert) pairs are sorted by expert
    /// id so gatherMM reads coalesced; results are scattered back afterwards.
    func callAsFunction(_ x: MLXArray, indices: MLXArray) -> MLXArray {
        let n = indices.dim(0), k = indices.dim(1)
        let useSorted = n >= 64
        var xa = x.expandedDimensions(axis: 1)                       // (N, 1, D)
        var idx2 = indices
        var lhs: MLXArray
        var order: MLXArray?
        if n == 1 && k == SVGModelConfig.numExpertsPerTok {
            lhs = Self.decodeLhs
        } else {
            lhs = MLX.broadcast(MLX.arange(0, n, dtype: .uint32)[0..., .newAxis], to: [n, k])
        }
        if useSorted {
            let flat = indices.reshaped(n * k)
            let o = argSort(flat)
            order = o
            idx2 = MLX.take(flat, o).reshaped(n * k, 1)
            let rows = (o.asType(.int32) / MLX.arange(k, k + 1, dtype: .int32)).asType(.int32).reshaped(n * k)
            xa = MLX.take(x, rows, axis: 0).expandedDimensions(axis: 1)   // (N*K, 1, D)
            lhs = MLX.arange(0, n * k, dtype: .uint32).reshaped(n * k, 1)
        }
        let gu = gateUpProj.raw(xa, rhs: idx2, lhs: lhs, sorted: useSorted)
        let parts = MLX.split(gu, parts: 2, axis: -1)
        let hidden = compiledSwiGLU([parts[0], parts[1]])[0]
        let rhsDown = useSorted ? idx2 : indices
        let lhsDown: MLXArray
        if useSorted {
            lhsDown = lhs
        } else if n == 1 && k == SVGModelConfig.numExpertsPerTok {
            lhsDown = Self.decodeLhsDown
        } else {
            lhsDown = MLX.arange(0, n * k, dtype: .uint32).reshaped(n, k)
        }
        let d = downProj.raw(hidden, rhs: rhsDown, lhs: lhsDown, sorted: useSorted)
        var out = d.reshaped(n * k, -1)
        if let order {
            out = MLX.take(out, argSort(order), axis: 0)              // inverse permutation
        }
        return out.reshaped(n, k, -1)
    }
}

final class MoEGate {
    let weight: MLXArray                        // (64, 1280) original dtype (for cache export)
    let weightT: MLXArray                       // (1280, 64) float32 pre-transposed for runtime
    let topK: Int

    init(bag: WeightBag, prefix: String) {
        let w = bag.get("\(prefix).gate.weight")
        weight = w
        weightT = w.transposed(-1, -2).asType(.float32)
        topK = SVGModelConfig.numExpertsPerTok
    }

    /// x: (N, D). Returns (indices (N, K) int32, weights (N, K)).
    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        // Upstream computes gate logits + softmax in float32.
        let logits = MLX.matmul(x.asType(.float32), weightT)
        let scores = softmax(logits, axis: -1)
        let topIdx = MLX.argPartition(-scores, kth: topK - 1, axis: -1)[0..., 0..<topK]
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
        let sharedFlat = sharedExperts(flat)                             // (N, D)
        return compiledMoECombine([expertOut, wt[0..., 0..., .newAxis], sharedFlat])[0].reshaped(b, l, d)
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

    func callAsFunction(_ x: MLXArray, maskMode: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?) -> MLXArray {
        let n = inputLayerNorm(x)
        let a = selfAttn(n, maskMode: maskMode, cache: cache)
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

        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = (causal && h.dim(1) > 1) ? .causal : .none

        var out = h
        for (i, layer) in layers.enumerated() {
            out = layer(out, maskMode: maskMode, cache: caches?[i])
        }
        return norm(out)
    }
}
