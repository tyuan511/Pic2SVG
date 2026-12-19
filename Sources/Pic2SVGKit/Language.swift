// Language.swift — DeepseekV2 language model: MHA attention (no MLA),
// RoPE, one dense layer + 11 MoE layers (64 routed experts, top-6, 2 shared),
// growing KV cache. All constants from SVGModelConfig.

import Foundation
import MLX
import MLXNN

// MARK: - KV cache

public struct QuantizedTensor {
    public let weight: MLXArray
    public let scales: MLXArray
    public let biases: MLXArray
}

public final class KVCache {
    /// Global KV cache quantization bit width (`0` = BF16, `8` = INT8 group-64, `4` = INT4 group-64).
    /// Read from `KV_BITS` env var by default so long SVG generations can trade negligible
    /// precision for 1.5–2.8× faster attention and 47–72% less KV memory.
    public static var defaultBits: Int = {
        guard let raw = ProcessInfo.processInfo.environment["KV_BITS"],
              let v = Int(raw), v == 4 || v == 8 else { return 0 }
        return v
    }()
    public static let groupSize = 64

    private var keys: MLXArray?
    private var values: MLXArray?
    private var qKeys: QuantizedTensor?
    private var qValues: QuantizedTensor?
    public let bits: Int
    public private(set) var offset = 0
    private let step: Int

    public init(step: Int = 1024, bits: Int = KVCache.defaultBits) {
        self.step = step
        self.bits = (bits == 4 || bits == 8) ? bits : 0
    }

    private func computeNewCapacity(currentCap: Int, required: Int) -> Int {
        // Grow geometrically (2048 → 4096 → 8192 → …) to avoid repeated full copies
        // on long SVG generations, capped at contextLength.
        var newCap = max(2048, currentCap == 0 ? required + step : currentCap * 2)
        while newCap < required { newCap *= 2 }
        if newCap > SVGModelConfig.contextLength && required <= SVGModelConfig.contextLength {
            newCap = SVGModelConfig.contextLength
        }
        return newCap
    }

    public func update(keys newK: MLXArray, values newV: MLXArray) -> (MLXArray, MLXArray) {
        let prev = offset
        let numNew = newK.dim(2)
        if keys == nil || (prev + numNew) > keys!.dim(2) {
            let b = newK.dim(0), heads = newK.dim(1), hd = newK.dim(3)
            let required = prev + numNew
            let newCap = computeNewCapacity(currentCap: keys?.dim(2) ?? 0, required: required)
            let addLen = newCap - prev
            let nk = MLX.zeros([b, heads, addLen, hd], dtype: newK.dtype)
            let nv = MLX.zeros([b, heads, addLen, hd], dtype: newV.dtype)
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

    /// Append BF16 K/V into group-64 affine quantized backing buffers and return
    /// sliced `(qKeys, qValues)` covering `0..<offset`.
    public func updateQuantized(keys newK: MLXArray, values newV: MLXArray) -> (QuantizedTensor, QuantizedTensor) {
        let prev = offset
        let numNew = newK.dim(2)
        let (kq, ks, kbRaw) = MLX.quantized(newK, groupSize: Self.groupSize, bits: bits, mode: .affine)
        let (vq, vs, vbRaw) = MLX.quantized(newV, groupSize: Self.groupSize, bits: bits, mode: .affine)
        let kb = kbRaw ?? MLX.zeros(ks.shape, dtype: ks.dtype)
        let vb = vbRaw ?? MLX.zeros(vs.shape, dtype: vs.dtype)

        if qKeys == nil || (prev + numNew) > qKeys!.weight.dim(2) {
            let b = kq.dim(0), heads = kq.dim(1), qw = kq.dim(3), sw = ks.dim(3)
            let required = prev + numNew
            let newCap = computeNewCapacity(currentCap: qKeys?.weight.dim(2) ?? 0, required: required)
            let addLen = newCap - prev
            func grow(_ old: MLXArray?, width: Int, dtype: DType) -> MLXArray {
                let pad = MLX.zeros([b, heads, addLen, width], dtype: dtype)
                guard let old else { return pad }
                let trimmed = prev != old.dim(2) ? old[0..., 0..., 0..<prev, 0...] : old
                return MLX.concatenated([trimmed, pad], axis: 2)
            }
            qKeys = QuantizedTensor(
                weight: grow(qKeys?.weight, width: qw, dtype: kq.dtype),
                scales: grow(qKeys?.scales, width: sw, dtype: ks.dtype),
                biases: grow(qKeys?.biases, width: sw, dtype: kb.dtype)
            )
            qValues = QuantizedTensor(
                weight: grow(qValues?.weight, width: qw, dtype: vq.dtype),
                scales: grow(qValues?.scales, width: sw, dtype: vs.dtype),
                biases: grow(qValues?.biases, width: sw, dtype: vb.dtype)
            )
        }
        offset += numNew
        let kw = qKeys!.weight, ksc = qKeys!.scales, kbi = qKeys!.biases
        let vw = qValues!.weight, vsc = qValues!.scales, vbi = qValues!.biases
        qKeys = nil; qValues = nil
        kw[.ellipsis, prev..<offset, 0...] = kq
        ksc[.ellipsis, prev..<offset, 0...] = ks
        kbi[.ellipsis, prev..<offset, 0...] = kb
        vw[.ellipsis, prev..<offset, 0...] = vq
        vsc[.ellipsis, prev..<offset, 0...] = vs
        vbi[.ellipsis, prev..<offset, 0...] = vb
        qKeys = QuantizedTensor(weight: kw, scales: ksc, biases: kbi)
        qValues = QuantizedTensor(weight: vw, scales: vsc, biases: vbi)
        return (
            QuantizedTensor(
                weight: kw[.ellipsis, 0..<offset, 0...],
                scales: ksc[.ellipsis, 0..<offset, 0...],
                biases: kbi[.ellipsis, 0..<offset, 0...]
            ),
            QuantizedTensor(
                weight: vw[.ellipsis, 0..<offset, 0...],
                scales: vsc[.ellipsis, 0..<offset, 0...],
                biases: vbi[.ellipsis, 0..<offset, 0...]
            )
        )
    }

    /// Rewind the logical write cursor without reallocating backing buffers.
    public func rollback(to newOffset: Int) {
        precondition(newOffset >= 0 && newOffset <= offset)
        offset = newOffset
    }

    public func reset() {
        keys = nil
        values = nil
        qKeys = nil
        qValues = nil
        offset = 0
    }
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

    init(bag: WeightBag, prefix: String) throws {
        func lin(_ key: String) throws -> QLinear {
            try QLinear(bag: bag, key: "\(prefix).\(key).weight", quantize: bag.quantizeLanguage)
        }
        qkvProj = QLinear.fused([try lin("q_proj"), try lin("k_proj"), try lin("v_proj")])
        oProj = try lin("o_proj")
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

        let out: MLXArray
        if let cache, cache.bits > 0 {
            let (qk, qv) = cache.updateQuantized(keys: k, values: v)
            if l == 1 {
                let scores = MLX.quantizedMM(
                    q, qk.weight, scales: qk.scales, biases: qk.biases,
                    transpose: true, groupSize: KVCache.groupSize, bits: cache.bits, mode: .affine
                ) * scale
                let probs = softmax(scores, axis: -1, precise: true)
                out = MLX.quantizedMM(
                    probs, qv.weight, scales: qv.scales, biases: qv.biases,
                    transpose: false, groupSize: KVCache.groupSize, bits: cache.bits, mode: .affine
                )
            } else {
                out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: maskMode)
            }
        } else {
            if let cache {
                (k, v) = cache.update(keys: k, values: v)
            }
            out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: maskMode)
        }
        let result = oProj(out.transposed(0, 2, 1, 3).reshaped(b, l, -1))
        return result
    }
}

// MARK: - MLPs

final class DeepseekMLP {
    let gateUpProj: QLinear
    let downProj: QLinear
    let intermediate: Int

    init(bag: WeightBag, prefix: String, hidden: Int, intermediate: Int) throws {
        let q = bag.quantizeLanguage
        let defaultBits = 8
        let targetBits = ProcessInfo.processInfo.environment["MLP_BITS"].flatMap { Int($0) } ?? defaultBits
        self.intermediate = intermediate
        let gate = try QLinear(bag: bag, key: "\(prefix).gate_proj.weight", quantize: q, targetBits: targetBits)
        let up = try QLinear(bag: bag, key: "\(prefix).up_proj.weight", quantize: q, targetBits: targetBits)
        gateUpProj = QLinear.fused([gate, up])
        downProj = try QLinear(bag: bag, key: "\(prefix).down_proj.weight", quantize: q, targetBits: targetBits)
    }

    convenience init(bag: WeightBag, prefix: String) throws {
        try self.init(bag: bag, prefix: prefix,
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
    init(bag: WeightBag, key: String) throws {
        let weight = try bag.get("\(key).weight")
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

    /// Explicit gather: `lhs` indexes x's flattened batch dims (pass `nil` with
    /// sorted 1-D `rhs` so MLX enables `right_sorted_` and dispatches `gather_qmm_rhs`),
    /// and `rhs` picks experts.
    func raw(_ x: MLXArray, rhs: MLXArray, lhs: MLXArray?, sorted: Bool) -> MLXArray {
        let lhsU = lhs.map { $0.dtype == .uint32 ? $0 : $0.asType(.uint32) }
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

    init(bag: WeightBag, prefix: String) throws {
        let gate = try SwitchLinear(bag: bag, key: "\(prefix).switch_mlp.gate_proj")
        let up = try SwitchLinear(bag: bag, key: "\(prefix).switch_mlp.up_proj")
        intermediate = gate.weight.dim(1)
        gateUpProj = SwitchLinear.fused(gate, up)
        downProj = try SwitchLinear(bag: bag, key: "\(prefix).switch_mlp.down_proj")
    }

    /// x: (N, D); indices: (N, K). Returns (N, K, D).
    /// For prefill-sized batches the (token, expert) pairs are sorted by expert
    /// id so gatherMM reads coalesced; results are scattered back afterwards.
    func callAsFunction(_ x: MLXArray, indices: MLXArray) -> MLXArray {
        let n = indices.dim(0), k = indices.dim(1)
        let useSorted = n >= 64
        var xa = x.expandedDimensions(axis: 1)                       // (N, 1, D)
        var idx2 = indices
        var lhs: MLXArray?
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
            // Leave lhsIndices nil and rhsIndices 1-D so MLX sets right_sorted_ = true
            // and dispatches the tiled gather_qmm_rhs / gather_mm_rhs Metal kernel.
            idx2 = MLX.take(flat, o)
            let rows = MLX.floorDivide(o.asType(.int32), Int32(k)).reshaped(n * k)
            xa = MLX.take(x, rows, axis: 0).expandedDimensions(axis: 1)   // (N*K, 1, D)
            lhs = nil
        }
        let gu = gateUpProj.raw(xa, rhs: idx2, lhs: lhs, sorted: useSorted)
        let parts = MLX.split(gu, parts: 2, axis: -1)
        let hidden = compiledSwiGLU([parts[0], parts[1]])[0]
        let rhsDown = useSorted ? idx2 : indices
        let lhsDown: MLXArray?
        if useSorted {
            lhsDown = nil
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

private let compiledDecodeMoEGate: ([MLXArray]) -> [MLXArray] = MLX.compile(shapeless: false) { args in
    let x = args[0], weightT = args[1]
    let logits = MLX.matmul(x.asType(.float32), weightT)
    let scores = softmax(logits, axis: -1)
    let topIdx = MLX.argPartition(-scores, kth: SVGModelConfig.numExpertsPerTok - 1, axis: -1)[0..., 0..<SVGModelConfig.numExpertsPerTok]
    let topWeights = MLX.takeAlong(scores, topIdx, axis: -1)
    return [topIdx, topWeights]
}

final class MoEGate {
    let weight: MLXArray                        // (64, 1280) original dtype (for cache export)
    let weightT: MLXArray                       // (1280, 64) float32 pre-transposed for runtime
    let topK: Int

    init(bag: WeightBag, prefix: String) throws {
        let w = try bag.get("\(prefix).gate.weight")
        weight = w
        weightT = w.transposed(-1, -2).asType(.float32)
        topK = SVGModelConfig.numExpertsPerTok
    }

    /// x: (N, D). Returns (indices (N, K) int32, weights (N, K)).
    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        if x.dim(0) == 1 && topK == SVGModelConfig.numExpertsPerTok {
            let out = compiledDecodeMoEGate([x, weightT])
            return (out[0], out[1])
        }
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

    init(bag: WeightBag, prefix: String) throws {
        let mlp = prefix + ".mlp"
        gate = try MoEGate(bag: bag, prefix: mlp)
        switchMLP = try SwitchGLU(bag: bag, prefix: mlp)
        sharedExperts = try DeepseekMLP(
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

    init(bag: WeightBag, layerIdx: Int) throws {
        let prefix = "language.layers.\(layerIdx)"
        selfAttn = try DeepseekAttention(bag: bag, prefix: "\(prefix).self_attn")
        if layerIdx < SVGModelConfig.firstKDenseReplace {
            mlp = try DeepseekMLP(bag: bag, prefix: "\(prefix).mlp")
            moe = nil
        } else {
            mlp = nil
            moe = try DeepseekMoE(bag: bag, prefix: prefix)
        }
        inputLayerNorm = RMN(weight: try bag.get("\(prefix).input_layernorm.weight"), eps: SVGModelConfig.rmsNormEps)
        postAttentionLayerNorm = RMN(weight: try bag.get("\(prefix).post_attention_layernorm.weight"), eps: SVGModelConfig.rmsNormEps)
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

    init(bag: WeightBag) throws {
        embed = try QEmbedding(bag: bag, key: "language.embed_tokens.weight", quantize: bag.quantizeLanguage)
        var ls: [DeepseekDecoderLayer] = []
        ls.reserveCapacity(SVGModelConfig.numHiddenLayers)
        for i in 0..<SVGModelConfig.numHiddenLayers {
            ls.append(try DeepseekDecoderLayer(bag: bag, layerIdx: i))
        }
        layers = ls
        norm = RMN(weight: try bag.get("language.norm.weight"), eps: SVGModelConfig.rmsNormEps)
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
