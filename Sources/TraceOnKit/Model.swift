// Model.swift — UnlimitedSVG model: DeepEncoder (SAM + DeepCLIP) + projector +
// DeepseekV2 MoE decoder + LM head. Loads the official Hugging Face checkpoint
// (model-00001-of-000001.safetensors, BF16) with in-memory key remapping, so no
// offline conversion step is required.

import Foundation
import MLX
import MLXNN

public enum Precision: String, CaseIterable, Sendable {
    /// All weights BF16 (~8 GB peak unified memory).
    case bf16
    /// Language model + LM head INT8 (group 64); vision tower stays BF16 (~5 GB).
    case int8
}

public enum TraceOnError: Error, CustomStringConvertible {
    case missingFile(String)
    case badCheckpoint(String)
    case invalidOutput(String)

    public var description: String {
        switch self {
        case .missingFile(let f): return "缺少文件: \(f)"
        case .badCheckpoint(let why): return "checkpoint 校验失败: \(why)"
        case .invalidOutput(let why): return "输出无效: \(why)"
        }
    }
}

public final class UnlimitedSVGModel {
    let language: DeepseekLanguageModel
    let sam: SAMEncoder
    let clip: DeepCLIPModel
    let projector: Linear
    let lmHead: QLinear
    let imageNewline: MLXArray
    let viewSeparator: MLXArray
    let dtype: DType

    init(bag: WeightBag, dtype: DType) {
        language = DeepseekLanguageModel(bag: bag)
        sam = SAMEncoder(bag: bag)
        clip = DeepCLIPModel(bag: bag)
        projector = Linear(weight: bag.get("projector.weight"), bias: bag.get("projector.bias"))
        lmHead = QLinear(bag: bag, key: "lm_head.weight", quantize: bag.quantizeLanguage)
        imageNewline = bag.get("image_newline")
        viewSeparator = bag.get("view_seperator")
        self.dtype = dtype

        // The CLIP patch-embedding conv is present in the checkpoint but unused
        // (SAM supplies the patch tokens) — the reference leaves it out as well.
        var leftover = bag.remaining.filter { $0 != "vision_model.embeddings.patch_embedding.weight" }
        if !leftover.isEmpty {
            print("[TraceOn] 警告: \(leftover.count) 个未使用的权重键, 例如 \(leftover.prefix(5).joined(separator: ", "))")
        }
    }

    // MARK: - Loading

    public static func load(modelDir: URL, dtype: DType = .bfloat16, precision: Precision = .bf16,
                            progress: ((String) -> Void)? = nil) throws -> UnlimitedSVGModel {
        let primary = modelDir.appendingPathComponent("model-00001-of-000001.safetensors")
        let fallback = modelDir.appendingPathComponent("model.safetensors")
        let shard = FileManager.default.fileExists(atPath: primary.path) ? primary : fallback
        guard FileManager.default.fileExists(atPath: shard.path) else {
            throw TraceOnError.missingFile(primary.path)
        }
        let cfgURL = modelDir.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: cfgURL.path) else {
            throw TraceOnError.missingFile(cfgURL.path)
        }

        if precision == .int8 {
            return try loadINT8WithCache(shard: shard, dtype: dtype, progress: progress)
        }
        progress?("读取权重 (约 6.7 GB, 需要一点时间)…")
        var raw = try MLX.loadArrays(url: shard)
        progress?("重映射专家权重…")
        var converted = try Self.remapOfficial(raw)
        raw.removeAll()
        let bag = WeightBag(converted)
        progress?("构建模型…")
        let model = UnlimitedSVGModel(bag: bag, dtype: dtype)
        converted.removeAll()
        bag.release()
        progress?("预分配显存…")
        MLX.eval(model.allEval())
        MLX.GPU.clearCache()
        return model
    }

    /// Cache location for the converted INT8 checkpoint (next to the official one).
    public static func int8CacheDirectory(for modelDir: URL) -> URL {
        modelDir.appendingPathComponent("traceon-int8", isDirectory: true)
    }

    public static func int8CacheState(for modelDir: URL) -> (exists: Bool, bytes: Int64) {
        let f = int8CacheDirectory(for: modelDir).appendingPathComponent("model.safetensors")
        let size = (try? FileManager.default.attributesOfItem(atPath: f.path)[.size] as? Int64) ?? 0
        return (size > 3_500_000_000, size)
    }

    /// INT8 path: the language model + LM head are quantized once and cached as a
    /// safetensors file (~4.6 GB), so subsequent loads never hold BF16 and INT8
    /// weights at the same time. Peak memory ≈ the INT8 model size.
    private static func loadINT8WithCache(shard: URL, dtype: DType,
                                          progress: ((String) -> Void)?) throws -> UnlimitedSVGModel {
        let modelDir = shard.deletingLastPathComponent()
        let dir = int8CacheDirectory(for: modelDir).standardizedFileURL
        let cacheFile = dir.appendingPathComponent("model.safetensors")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let (ready, _) = int8CacheState(for: modelDir)
        if !ready {
            progress?("首次使用 INT8：读取 BF16 权重并量化（一次性，约 1 分钟）…")
            var raw = try MLX.loadArrays(url: shard)
            var converted = try Self.remapOfficial(raw, quantizeExperts: true)
            raw.removeAll()
            let bag = WeightBag(converted)
            bag.quantizeLanguage = true
            let model = UnlimitedSVGModel(bag: bag, dtype: dtype)
            converted.removeAll()
            bag.release()
            MLX.eval(model.allEval())
            progress?("写入 INT8 缓存（约 4.6 GB）…")
            let arrays = model.parametersByName()
            MLX.eval(Array(arrays.values))
            let tmp = dir.appendingPathComponent("model.part.safetensors")
            try? FileManager.default.removeItem(at: tmp)
            try MLX.save(arrays: arrays, url: tmp)
            _ = try? FileManager.default.replaceItemAt(cacheFile, withItemAt: tmp)
            MLX.GPU.clearCache()
            return model
        }
        progress?("读取 INT8 缓存 (约 4.6 GB)…")
        var arrays = try MLX.loadArrays(url: cacheFile)
        let bag = WeightBag(arrays)
        bag.quantizeLanguage = true
        progress?("构建模型…")
        let model = UnlimitedSVGModel(bag: bag, dtype: dtype)
        arrays.removeAll()
        bag.release()
        progress?("预分配显存…")
        MLX.eval(model.allEval())
        MLX.GPU.clearCache()
        return model
    }

    /// Flat map of every parameter (BF16 vision + INT8 language) for caching.
    func parametersByName() -> [String: MLXArray] {
        var out: [String: MLXArray?] = [:]
        out["image_newline"] = imageNewline
        out["view_seperator"] = viewSeparator
        out["projector.weight"] = projector.weight
        out["projector.bias"] = projector.bias
        func q(_ key: String, _ l: QLinear) {
            out[key + ".weight"] = l.wq ?? l.weight; out[key + ".scales"] = l.scales; out[key + ".biases"] = l.biases
        }
        q("lm_head", lmHead)
        out["language.embed_tokens.weight"] = language.embed.wq ?? language.embed.weight
        out["language.embed_tokens.scales"] = language.embed.scales
        out["language.embed_tokens.biases"] = language.embed.biases
        out["language.norm.weight"] = language.norm.weight
        for (i, l) in language.layers.enumerated() {
            let p = "language.layers.\(i)"
            out["\(p).input_layernorm.weight"] = l.inputLayerNorm.weight
            out["\(p).post_attention_layernorm.weight"] = l.postAttentionLayerNorm.weight
            q("\(p).self_attn.q_proj", l.selfAttn.qProj)
            q("\(p).self_attn.k_proj", l.selfAttn.kProj)
            q("\(p).self_attn.v_proj", l.selfAttn.vProj)
            q("\(p).self_attn.o_proj", l.selfAttn.oProj)
            if let m = l.mlp {
                q("\(p).mlp.gate_proj", m.gateProj); q("\(p).mlp.up_proj", m.upProj); q("\(p).mlp.down_proj", m.downProj)
            }
            if let moe = l.moe {
                out["\(p).mlp.gate.weight"] = moe.gate.weight
                for (n, sl) in [("gate_proj", moe.switchMLP.gateProj), ("up_proj", moe.switchMLP.upProj), ("down_proj", moe.switchMLP.downProj)] {
                    out["\(p).mlp.switch_mlp.\(n).weight"] = sl.weight
                    out["\(p).mlp.switch_mlp.\(n).scales"] = sl.scales
                    out["\(p).mlp.switch_mlp.\(n).biases"] = sl.biases
                }
                q("\(p).mlp.shared_experts.gate_proj", moe.sharedExperts.gateProj)
                q("\(p).mlp.shared_experts.up_proj", moe.sharedExperts.upProj)
                q("\(p).mlp.shared_experts.down_proj", moe.sharedExperts.downProj)
            }
        }
        out["sam_model.pos_embed"] = sam.posEmbed
        out["sam_model.patch_embed.proj.weight"] = sam.patchEmbed.weight
        out["sam_model.patch_embed.proj.bias"] = sam.patchEmbed.bias
        func conv(_ key: String, _ c: Conv2) { out[key] = c.weight }
        func ln(_ key: String, _ n: LN) { out[key + ".weight"] = n.weight; out[key + ".bias"] = n.bias }
        conv("sam_model.neck.0.weight", sam.neckConv1); ln("sam_model.neck.1", sam.neckLN1)
        conv("sam_model.neck.2.weight", sam.neckConv2); ln("sam_model.neck.3", sam.neckLN2)
        conv("sam_model.net_2.weight", sam.net2); conv("sam_model.net_3.weight", sam.net3)
        for (i, b) in sam.blocks.enumerated() {
            let p = "sam_model.blocks.\(i)"
            ln("\(p).norm1", b.norm1); ln("\(p).norm2", b.norm2)
            out["\(p).attn.qkv.weight"] = b.attn.qkv.weight; out["\(p).attn.qkv.bias"] = b.attn.qkv.bias
            out["\(p).attn.proj.weight"] = b.attn.proj.weight; out["\(p).attn.proj.bias"] = b.attn.proj.bias
            out["\(p).attn.rel_pos_h"] = b.attn.relPosH; out["\(p).attn.rel_pos_w"] = b.attn.relPosW
            out["\(p).mlp.lin1.weight"] = b.lin1.weight; out["\(p).mlp.lin1.bias"] = b.lin1.bias
            out["\(p).mlp.lin2.weight"] = b.lin2.weight; out["\(p).mlp.lin2.bias"] = b.lin2.bias
        }
        out["vision_model.embeddings.class_embedding"] = clip.classEmbedding
        out["vision_model.embeddings.position_embedding.weight"] = clip.positionEmbedding
        ln("vision_model.pre_layrnorm", clip.preLayerNorm)
        for (i, l) in clip.layers.enumerated() {
            let p = "vision_model.transformer.layers.\(i)"
            ln("\(p).layer_norm1", l.layerNorm1); ln("\(p).layer_norm2", l.layerNorm2)
            out["\(p).self_attn.qkv_proj.weight"] = l.selfAttn.qkvProj.weight; out["\(p).self_attn.qkv_proj.bias"] = l.selfAttn.qkvProj.bias
            out["\(p).self_attn.out_proj.weight"] = l.selfAttn.outProj.weight; out["\(p).self_attn.out_proj.bias"] = l.selfAttn.outProj.bias
            out["\(p).mlp.fc1.weight"] = l.mlp.fc1.weight; out["\(p).mlp.fc1.bias"] = l.mlp.fc1.bias
            out["\(p).mlp.fc2.weight"] = l.mlp.fc2.weight; out["\(p).mlp.fc2.bias"] = l.mlp.fc2.bias
        }
        return out.filter { $0.value != nil }.mapValues { $0! }
    }

    /// Everything that must be materialized on the GPU once.
    func allEval() -> [MLXArray] {
        var arrays: [MLXArray] = []
        arrays.append(imageNewline)
        arrays.append(viewSeparator)
        arrays.append(lmHead.weight)
        arrays.append(projector.weight)
        if let b = projector.bias { arrays.append(b) }
        arrays.append(language.embed.weight)
        if let s = language.embed.scales { arrays.append(s) }
        arrays.append(language.norm.weight)
        for l in language.layers {
            arrays.append(l.inputLayerNorm.weight)
            arrays.append(l.postAttentionLayerNorm.weight)
            arrays.append(l.selfAttn.qProj.weight)
            arrays.append(l.selfAttn.kProj.weight)
            arrays.append(l.selfAttn.vProj.weight)
            arrays.append(l.selfAttn.oProj.weight)
            if let m = l.mlp {
                arrays.append(contentsOf: [m.gateProj.weight, m.upProj.weight, m.downProj.weight])
            }
            if let moe = l.moe {
                arrays.append(moe.gate.weight)
                for sl in [moe.switchMLP.gateProj, moe.switchMLP.upProj, moe.switchMLP.downProj] {
                    arrays.append(sl.weight)
                    if let sc = sl.scales { arrays.append(sc) }
                    if let b = sl.biases { arrays.append(b) }
                }
                arrays.append(contentsOf: [moe.sharedExperts.gateProj.weight,
                                           moe.sharedExperts.upProj.weight,
                                           moe.sharedExperts.downProj.weight])
            }
        }
        return arrays
    }

    /// Official checkpoint keys → native model keys (mirrors the reference `from_official`):
    ///  - "model." prefix stripped
    ///  - layers.*/embed_tokens.*/norm.* → language.*
    ///  - projector.layers.* → projector.*
    ///  - routed experts stacked into (64, out, in) switch_mlp tensors
    ///  - 4-D conv weights transposed (O I KH KW) → (O KH KW I) for NHWC MLX convs
    public static func remapOfficial(_ weights: [String: MLXArray], quantizeExperts: Bool = false) throws -> [String: MLXArray] {
        var converted: [String: MLXArray] = [:]

        // Stack routed experts for layers 1..11. With `quantizeExperts` each expert is
        // quantized to INT8 before stacking so the full BF16 stack never materializes.
        for layer in 1..<SVGModelConfig.numHiddenLayers {
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                var tensors: [MLXArray] = []
                var scales: [MLXArray] = []
                var biases: [MLXArray] = []
                tensors.reserveCapacity(SVGModelConfig.nRoutedExperts)
                for i in 0..<SVGModelConfig.nRoutedExperts {
                    let key = "model.layers.\(layer).mlp.experts.\(i).\(projection).weight"
                    guard let t = weights[key] else {
                        throw TraceOnError.badCheckpoint("缺少专家权重 \(key)")
                    }
                    if quantizeExperts {
                        let (qv, sv, bv) = MLX.quantized(t, groupSize: 64, bits: 8, mode: .affine)
                        tensors.append(qv); scales.append(sv)
                        if let bv { biases.append(bv) }
                    } else {
                        tensors.append(t)
                    }
                }
                let base = "language.layers.\(layer).mlp.switch_mlp.\(projection)"
                converted["\(base).weight"] = MLX.stacked(tensors)     // (64, out, in)
                if quantizeExperts {
                    converted["\(base).scales"] = MLX.stacked(scales)
                    converted["\(base).biases"] = MLX.stacked(biases)
                }
            }
        }

        for (key, value) in weights {
            if key.contains(".mlp.experts.") { continue }   // consumed above
            var target = key
            if target.hasPrefix("model.") {
                target.removeFirst("model.".count)
            }
            let languagePrefixes = ["layers.", "embed_tokens.", "norm."]
            if languagePrefixes.contains(where: { target.hasPrefix($0) }) {
                target = "language." + target
            }
            if target.hasPrefix("projector.layers.") {
                target = target.replacingOccurrences(of: "projector.layers.", with: "projector.")
            }
            var v = value
            if v.ndim == 4 && key.hasSuffix(".weight") {
                v = v.transposed(0, 2, 3, 1)   // conv (O, I, KH, KW) → NHWC filter (O, KH, KW, I)
            }
            if converted[target] != nil {
                throw TraceOnError.badCheckpoint("重复权重键 \(target)")
            }
            converted[target] = v
        }
        return converted
    }

    // MARK: - Forward

    /// Encode the prepared image into (1057, hidden) visual features with 2-D tile tagging.
    public func encode(_ image: MLXArray) -> MLXArray {
        let x = image.asType(dtype)
        let sam = self.sam(x)                                        // (1, 32, 32, 1024)
        let clip = self.clip(x, sam: sam)[0..., 1..., 0...]           // (1, 1024, 1024)
        let samFlat = sam.reshaped(1, 1024, 1024)
        let fused = projector(MLX.concatenated([clip, samFlat], axis: -1))   // (1, 1024, 1280)
        // 2-D tile tag: newline token after each row of 32, then one view separator.
        let rows = fused.reshaped(SVGModelConfig.tileRows, SVGModelConfig.tileCols, -1)
        let newline = MLX.zeros([SVGModelConfig.tileRows, 1, SVGModelConfig.hiddenSize], dtype: dtype)
            + imageNewline.asType(dtype)
        let tagged = MLX.concatenated([rows, newline], axis: 1)      // (32, 33, 1280)
        let flat = tagged.reshaped(-1, SVGModelConfig.hiddenSize)    // (1056, 1280)
        let feats = MLX.concatenated([flat, viewSeparator.asType(dtype)[.newAxis, 0...]], axis: 0)  // (1057, 1280)
        return feats
    }

    public func makeCaches() -> [KVCache] { language.makeCaches() }

    /// Prefill: splice visual features between BOS and the " SVG:" suffix. Returns logits (vocab,).
    public func prefill(ids: [Int], features: MLXArray, caches: [KVCache]) -> MLXArray {
        let idsArray = MLXArray(ids.map { Int32($0) }, [1, ids.count])
        let emb = language.embed(idsArray)                     // (1, L, D)
        precondition(features.dim(0) == SVGModelConfig.visionTokens)
        let head = emb[0..., 0..<1, 0...]
        let tail = emb[0..., (1 + SVGModelConfig.visionTokens)..<emb.dim(1), 0...]
        let spliced = MLX.concatenated([head, features[.newAxis, 0..., 0...], tail], axis: 1)
        let hidden = language.forward(inputsEmbeds: spliced, caches: caches, causal: true)
        return lmHead(hidden[0..., (hidden.dim(1) - 1)..<hidden.dim(1), 0...])[0, 0]   // (vocab,)
    }

    /// One decode step. `token`: (1, 1) int array (may be a pending async result).
    /// Returns logits (vocab,).
    public func step(_ token: MLXArray, caches: [KVCache]) -> MLXArray {
        let hidden = language.forward(inputIds: token.reshaped(1, 1), caches: caches, causal: false)
        return lmHead(hidden[0..., 0..<1, 0...])[0, 0]
    }

    public func step(_ token: Int32, caches: [KVCache]) -> MLXArray {
        step(MLXArray([token], [1, 1]), caches: caches)
    }
}
