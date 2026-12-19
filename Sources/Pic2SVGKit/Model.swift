// Model.swift — UnlimitedSVG model: DeepEncoder (SAM + DeepCLIP) + projector +
// DeepseekV2 MoE decoder + LM head. Accepts Baidu's original BF16 checkpoint
// and the pre-quantized Xylolabs MLX 4-bit and 8-bit checkpoints.

import Foundation
import MLX
import MLXNN

public enum Precision: String, CaseIterable, Sendable {
    /// All weights BF16 (~8 GB peak unified memory).
    case bf16
    /// Language model + LM head INT8 (group 64); vision tower stays BF16 (~5 GB).
    case int8
    /// Like int8 but the 64 routed experts are INT4: halves the per-token expert
    /// weight traffic (the decode bottleneck) with negligible quality loss.
    case int4experts = "int4e"

    var quantizesLanguage: Bool { self != .bf16 }
    var expertBits: Int { self == .int4experts ? 4 : 8 }
    var cacheDirectoryName: String { self == .int4experts ? "pic2svg-int4e" : "pic2svg-int8" }
}

public enum Pic2SVGError: Error, CustomStringConvertible {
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
    let visionDType: DType

    init(bag: WeightBag, dtype: DType, visionDType: DType = .bfloat16) throws {
        language = try DeepseekLanguageModel(bag: bag)
        sam = try SAMEncoder(bag: bag)
        clip = try DeepCLIPModel(bag: bag)
        projector = Linear(weight: try bag.get("projector.weight"), bias: try bag.get("projector.bias"))
        let defaultLMHeadBits = bag.expertBits == 4 ? 6 : 8
        let lmHeadBits = ProcessInfo.processInfo.environment["LM_HEAD_BITS"].flatMap { Int($0) } ?? defaultLMHeadBits
        lmHead = try QLinear(bag: bag, key: "lm_head.weight", quantize: bag.quantizeLanguage, targetBits: lmHeadBits)
        imageNewline = try bag.get("image_newline")
        viewSeparator = try bag.get("view_seperator")
        self.dtype = dtype
        self.visionDType = visionDType

        // The CLIP patch-embedding conv is present in the checkpoint but unused
        // (SAM supplies the patch tokens) — the reference leaves it out as well.
        let leftover = bag.remaining.filter { $0 != "vision_model.embeddings.patch_embedding.weight" }
        if !leftover.isEmpty {
            print("[Pic2SVG] 警告: \(leftover.count) 个未使用的权重键, 例如 \(leftover.prefix(5).joined(separator: ", "))")
        }
    }

    // MARK: - Loading

    /// Returns the fixed precision of a supported mlx-vlm checkpoint, or nil
    /// for the original Baidu layout.
    public static func prequantizedPrecision(modelDir: URL) throws -> Precision? {
        let configURL = modelDir.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw Pic2SVGError.missingFile(configURL.path)
        }
        let data = try Data(contentsOf: configURL)
        guard let config = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Pic2SVGError.badCheckpoint("config.json 必须是 JSON 对象")
        }
        guard config["model_type"] as? String == "deepseekocr" else { return nil }
        guard let rawQuantization = config["quantization"] else {
            return .bf16
        }
        guard let quantization = rawQuantization as? [String: Any],
              quantization["group_size"] as? Int == 64,
              quantization["mode"] as? String == "affine" else {
            throw Pic2SVGError.badCheckpoint("预量化模型需要使用 group 64 仿射量化")
        }
        switch quantization["bits"] as? Int {
        case 4: return .int4experts
        case 8: return .int8
        default: throw Pic2SVGError.badCheckpoint("目前支持 Xylolabs MLX 4-bit 和 8-bit 预量化模型")
        }
    }

    private static func isVisionKey(_ key: String) -> Bool {
        key.hasPrefix("sam_model.") || key.hasPrefix("vision_model.")
            || key.hasPrefix("projector.") || key == "image_newline" || key == "view_seperator"
    }

    private static func castVisionWeights(_ weights: [String: MLXArray], to target: DType) -> [String: MLXArray] {
        guard target != .bfloat16 else { return weights }
        var out: [String: MLXArray] = Dictionary(minimumCapacity: weights.count)
        for (k, v) in weights {
            if isVisionKey(k) && v.dtype == .bfloat16 {
                out[k] = v.asType(target)
            } else {
                out[k] = v
            }
        }
        return out
    }

    /// Keep vision weights in BF16 to match the official checkpoint and avoid
    /// FP16 dynamic-range overflow in SAM/CLIP attention and normalization.
    public static var defaultVisionDType: DType { .bfloat16 }

    public static func load(modelDir: URL, dtype: DType = .bfloat16,
                            visionDType: DType = UnlimitedSVGModel.defaultVisionDType,
                            precision: Precision = .bf16,
                            progress: ((String) -> Void)? = nil) throws -> UnlimitedSVGModel {
        let primary = modelDir.appendingPathComponent("model-00001-of-000001.safetensors")
        let fallback = modelDir.appendingPathComponent("model.safetensors")
        if let mlxPrecision = try prequantizedPrecision(modelDir: modelDir) {
            let rawArrays = try loadMLXWeightFiles(modelDir: modelDir, fallback: fallback,
                                                   precision: mlxPrecision, progress: progress)
            let arrays = try remapMLXWeights(rawArrays, quantizedExpertBits: mlxPrecision == .bf16 ? nil : mlxPrecision.expertBits)
            return try modelFromWeights(arrays, dtype: dtype, visionDType: visionDType,
                                        precision: mlxPrecision, progress: progress)
        }

        let shard = FileManager.default.fileExists(atPath: primary.path) ? primary : fallback
        guard FileManager.default.fileExists(atPath: shard.path) else {
            throw Pic2SVGError.missingFile(primary.path)
        }

        if precision.quantizesLanguage {
            return try loadQuantizedWithCache(shard: shard, dtype: dtype, visionDType: visionDType,
                                              precision: precision, progress: progress)
        }
        progress?("读取权重 (约 6.7 GB, 需要一点时间)…")
        var raw = try MLX.loadArrays(url: shard)
        progress?("重映射专家权重…")
        var converted = try Self.remapOfficial(raw)
        raw.removeAll()
        converted = castVisionWeights(converted, to: visionDType)
        let bag = WeightBag(converted)
        progress?("构建模型…")
        let model = try UnlimitedSVGModel(bag: bag, dtype: dtype, visionDType: visionDType)
        converted.removeAll()
        bag.release()
        progress?("预分配显存…")
        MLX.eval(model.visionEval())
        MLX.eval(model.allEval())
        MLX.Memory.clearCache()
        return model
    }

    /// Cache location for the converted INT8 checkpoint (next to the official one).
    public static func int8CacheDirectory(for modelDir: URL) -> URL {
        modelDir.appendingPathComponent("pic2svg-int8", isDirectory: true)
    }

    public static func cacheDirectory(for modelDir: URL, precision: Precision) -> URL {
        modelDir.appendingPathComponent(precision.cacheDirectoryName, isDirectory: true)
    }

    public static func cacheState(for modelDir: URL, precision: Precision) -> (exists: Bool, bytes: Int64) {
        guard precision.quantizesLanguage else { return (false, 0) }
        let f = cacheDirectory(for: modelDir, precision: precision).appendingPathComponent("model.safetensors")
        let size = (try? FileManager.default.attributesOfItem(atPath: f.path)[.size] as? Int64) ?? 0
        let minimumSize: Int64 = precision == .int4experts ? 2_500_000_000 : 3_500_000_000
        return (size >= minimumSize, size)
    }

    public static func int8CacheState(for modelDir: URL) -> (exists: Bool, bytes: Int64) {
        let f = int8CacheDirectory(for: modelDir).appendingPathComponent("model.safetensors")
        let size = (try? FileManager.default.attributesOfItem(atPath: f.path)[.size] as? Int64) ?? 0
        return (size > 3_500_000_000, size)
    }

    /// INT8 path: the language model + LM head are quantized once and cached as a
    /// safetensors file (~4.6 GB), so subsequent loads never hold BF16 and INT8
    /// weights at the same time. Peak memory ≈ the INT8 model size.
    private static func loadQuantizedWithCache(shard: URL, dtype: DType, visionDType: DType,
                                               precision: Precision,
                                               progress: ((String) -> Void)?) throws -> UnlimitedSVGModel {
        let modelDir = shard.deletingLastPathComponent()
        let dir = cacheDirectory(for: modelDir, precision: precision).standardizedFileURL
        let cacheFile = dir.appendingPathComponent("model.safetensors")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let (ready, _) = cacheState(for: modelDir, precision: precision)
        if !ready {
            progress?("首次使用 \(precision == .int4experts ? "INT4 专家" : "INT8")：读取 BF16 权重并量化（一次性，约 1 分钟）…")
            var raw = try MLX.loadArrays(url: shard)
            var converted = try Self.remapOfficial(raw, quantizeExperts: precision.quantizesLanguage,
                                                    expertBits: precision.expertBits)
            raw.removeAll()
            let bag = WeightBag(converted)
            bag.quantizeLanguage = true
            bag.expertBits = precision.expertBits
            let model = try UnlimitedSVGModel(bag: bag, dtype: dtype, visionDType: .bfloat16)
            converted.removeAll()
            bag.release()
            MLX.eval(model.allEval())
            progress?("写入量化缓存…")
            let arrays = model.parametersByName()
            MLX.eval(Array(arrays.values))
            let tmp = dir.appendingPathComponent("model.part.safetensors")
            try? FileManager.default.removeItem(at: tmp)
            try MLX.save(arrays: arrays, url: tmp)
            _ = try? FileManager.default.replaceItemAt(cacheFile, withItemAt: tmp)
            MLX.Memory.clearCache()
            if visionDType != .bfloat16 {
                return try modelFromWeights(try MLX.loadArrays(url: cacheFile), dtype: dtype,
                                            visionDType: visionDType, precision: precision, progress: progress)
            }
            return model
        }
        progress?("读取量化缓存 (\(precision == .int4experts ? "约 3 GB" : "约 4.6 GB"))…")
        let arrays = try MLX.loadArrays(url: cacheFile)
        return try modelFromWeights(arrays, dtype: dtype, visionDType: visionDType,
                                    precision: precision, progress: progress)
    }

    private static func modelFromWeights(_ arrays: [String: MLXArray], dtype: DType,
                                         visionDType: DType,
                                         precision: Precision,
                                         progress: ((String) -> Void)?) throws -> UnlimitedSVGModel {
        var typed = castVisionWeights(arrays, to: visionDType)
        let bag = WeightBag(typed)
        bag.quantizeLanguage = precision.quantizesLanguage
        bag.expertBits = precision.expertBits
        progress?("构建模型…")
        let model = try UnlimitedSVGModel(bag: bag, dtype: dtype, visionDType: visionDType)
        typed.removeAll()
        bag.release()
        progress?("预分配显存…")
        if visionDType != .bfloat16 {
            MLX.eval(model.visionEval())
        }
        MLX.eval(model.allEval())
        MLX.Memory.clearCache()
        return model
    }

    private static func loadMLXWeightFiles(modelDir: URL, fallback: URL,
                                           precision: Precision, progress: ((String) -> Void)?) throws -> [String: MLXArray] {
        let label = precision == .bf16 ? "BF16" : "\(precision.expertBits)-bit 预量化"
        progress?("读取 Xylolabs MLX \(label) 权重…")
        if FileManager.default.fileExists(atPath: fallback.path) {
            return try MLX.loadArrays(url: fallback)
        }
        let entries = try FileManager.default.contentsOfDirectory(at: modelDir, includingPropertiesForKeys: nil)
        let shards = entries
            .filter { $0.lastPathComponent.hasPrefix("model-") && $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !shards.isEmpty else {
            throw Pic2SVGError.missingFile(fallback.path)
        }
        var merged: [String: MLXArray] = [:]
        for shard in shards {
            for (k, v) in try MLX.loadArrays(url: shard) {
                merged[k] = v
            }
        }
        return merged
    }

    /// mlx-vlm has already stacked the experts and put convolution filters in
    /// MLX layout. Keep the tensors intact and translate only the keys.
    private static func remapMLXWeights(_ weights: [String: MLXArray], quantizedExpertBits: Int?) throws -> [String: MLXArray] {
        let languagePrefix = "language_model.model."
        let headPrefix = "language_model.lm_head."
        let projectorPrefix = "projector.layers."
        var converted: [String: MLXArray] = [:]
        converted.reserveCapacity(weights.count)
        for (key, array) in weights {
            let target: String
            if key.hasPrefix(languagePrefix) {
                target = "language." + key.dropFirst(languagePrefix.count)
            } else if key.hasPrefix(headPrefix) {
                target = "lm_head." + key.dropFirst(headPrefix.count)
            } else if key.hasPrefix(projectorPrefix) {
                target = "projector." + key.dropFirst(projectorPrefix.count)
            } else if key == "view_separator" {
                target = "view_seperator"
            } else {
                target = key
            }
            guard converted.updateValue(array, forKey: target) == nil else {
                throw Pic2SVGError.badCheckpoint("重复权重键 \(target)")
            }
        }

        guard quantizedExpertBits != nil else {
            return converted
        }

        var quantizedModules = ["language.embed_tokens", "lm_head"]
        for layer in 0..<SVGModelConfig.numHiddenLayers {
            let prefix = "language.layers.\(layer)"
            quantizedModules += ["q_proj", "k_proj", "v_proj", "o_proj"].map { "\(prefix).self_attn.\($0)" }
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                if layer == 0 {
                    quantizedModules.append("\(prefix).mlp.\(projection)")
                } else {
                    quantizedModules.append("\(prefix).mlp.shared_experts.\(projection)")
                    quantizedModules.append("\(prefix).mlp.switch_mlp.\(projection)")
                }
            }
        }
        for key in quantizedModules {
            guard let weight = converted[key + ".weight"], weight.dtype == .uint32,
                  let scales = converted[key + ".scales"],
                  let biases = converted[key + ".biases"],
                  !scales.shape.isEmpty, scales.shape == biases.shape,
                  let lastScale = scales.shape.last, lastScale > 0 else {
                throw Pic2SVGError.badCheckpoint("\(key) 缺少有效的 group 64 量化权重")
            }
            let inferredBits = (weight.dim(-1) * 32) / (lastScale * 64)
            let validBits = (inferredBits == 4 || inferredBits == 6 || inferredBits == 8)
            guard validBits,
                  weight.shape == Array(scales.shape.dropLast()) + [lastScale * 64 * inferredBits / 32] else {
                throw Pic2SVGError.badCheckpoint("\(key) 不是有效的 4/6/8-bit、group 64 权重")
            }
        }
        return converted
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
            let d = SVGModelConfig.hiddenSize
            q("\(p).self_attn.q_proj", l.selfAttn.qkvProj.sliceOutputs(0..<d))
            q("\(p).self_attn.k_proj", l.selfAttn.qkvProj.sliceOutputs(d..<(2 * d)))
            q("\(p).self_attn.v_proj", l.selfAttn.qkvProj.sliceOutputs((2 * d)..<(3 * d)))
            q("\(p).self_attn.o_proj", l.selfAttn.oProj)
            if let m = l.mlp {
                let inter = m.intermediate
                q("\(p).mlp.gate_proj", m.gateUpProj.sliceOutputs(0..<inter))
                q("\(p).mlp.up_proj", m.gateUpProj.sliceOutputs(inter..<(2 * inter)))
                q("\(p).mlp.down_proj", m.downProj)
            }
            if let moe = l.moe {
                out["\(p).mlp.gate.weight"] = moe.gate.weight
                let sInter = moe.switchMLP.intermediate
                let switchEntries: [(String, SwitchLinear)] = [
                    ("gate_proj", moe.switchMLP.gateUpProj.sliceOutputs(0..<sInter)),
                    ("up_proj", moe.switchMLP.gateUpProj.sliceOutputs(sInter..<(2 * sInter))),
                    ("down_proj", moe.switchMLP.downProj),
                ]
                for (n, sl) in switchEntries {
                    out["\(p).mlp.switch_mlp.\(n).weight"] = sl.weight
                    out["\(p).mlp.switch_mlp.\(n).scales"] = sl.scales
                    out["\(p).mlp.switch_mlp.\(n).biases"] = sl.biases
                }
                let shInter = moe.sharedExperts.intermediate
                q("\(p).mlp.shared_experts.gate_proj", moe.sharedExperts.gateUpProj.sliceOutputs(0..<shInter))
                q("\(p).mlp.shared_experts.up_proj", moe.sharedExperts.gateUpProj.sliceOutputs(shInter..<(2 * shInter)))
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

    /// Vision weights materialized separately so BF16->FP16 casts finish during load
    /// without forcing extra copies of the language model weights.
    func visionEval() -> [MLXArray] {
        var arrays: [MLXArray] = []
        func appendLN(_ n: LN) {
            if let w = n.weight { arrays.append(w) }
            if let b = n.bias { arrays.append(b) }
        }
        arrays.append(imageNewline)
        arrays.append(viewSeparator)
        arrays.append(projector.weight)
        if let b = projector.bias { arrays.append(b) }
        arrays.append(sam.posEmbed)
        arrays.append(sam.patchEmbed.weight)
        if let b = sam.patchEmbed.bias { arrays.append(b) }
        arrays.append(contentsOf: [sam.neckConv1.weight, sam.neckConv2.weight, sam.net2.weight, sam.net3.weight])
        appendLN(sam.neckLN1); appendLN(sam.neckLN2)
        for b in sam.blocks {
            appendLN(b.norm1); appendLN(b.norm2)
            arrays.append(b.attn.qkv.weight); if let bi = b.attn.qkv.bias { arrays.append(bi) }
            arrays.append(b.attn.proj.weight); if let bi = b.attn.proj.bias { arrays.append(bi) }
            arrays.append(contentsOf: [b.attn.relPosH, b.attn.relPosW])
            arrays.append(b.lin1.weight); if let bi = b.lin1.bias { arrays.append(bi) }
            arrays.append(b.lin2.weight); if let bi = b.lin2.bias { arrays.append(bi) }
        }
        arrays.append(contentsOf: [clip.classEmbedding, clip.positionEmbedding])
        appendLN(clip.preLayerNorm)
        for l in clip.layers {
            appendLN(l.layerNorm1); appendLN(l.layerNorm2)
            arrays.append(l.selfAttn.qkvProj.weight); if let bi = l.selfAttn.qkvProj.bias { arrays.append(bi) }
            arrays.append(l.selfAttn.outProj.weight); if let bi = l.selfAttn.outProj.bias { arrays.append(bi) }
            arrays.append(l.mlp.fc1.weight); if let bi = l.mlp.fc1.bias { arrays.append(bi) }
            arrays.append(l.mlp.fc2.weight); if let bi = l.mlp.fc2.bias { arrays.append(bi) }
        }
        return arrays
    }

    /// Everything that must be materialized on the GPU once.
    func allEval() -> [MLXArray] {
        var arrays: [MLXArray] = []
        arrays.append(imageNewline)
        arrays.append(viewSeparator)
        func appendQ(_ l: QLinear) {
            arrays.append(l.weight)
            if let sc = l.scales { arrays.append(sc) }
            if let bi = l.biases { arrays.append(bi) }
        }
        appendQ(lmHead)
        arrays.append(projector.weight)
        if let b = projector.bias { arrays.append(b) }
        arrays.append(language.embed.weight)
        if let s = language.embed.scales { arrays.append(s) }
        arrays.append(language.norm.weight)
        for l in language.layers {
            arrays.append(l.inputLayerNorm.weight)
            arrays.append(l.postAttentionLayerNorm.weight)
            appendQ(l.selfAttn.qkvProj)
            appendQ(l.selfAttn.oProj)
            if let m = l.mlp {
                appendQ(m.gateUpProj)
                appendQ(m.downProj)
            }
            if let moe = l.moe {
                arrays.append(moe.gate.weightT)
                for sl in [moe.switchMLP.gateUpProj, moe.switchMLP.downProj] {
                    arrays.append(sl.weight)
                    if let sc = sl.scales { arrays.append(sc) }
                    if let b = sl.biases { arrays.append(b) }
                }
                appendQ(moe.sharedExperts.gateUpProj)
                appendQ(moe.sharedExperts.downProj)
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
    public static func remapOfficial(_ weights: [String: MLXArray], quantizeExperts: Bool = false,
                                     expertBits: Int = 8) throws -> [String: MLXArray] {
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
                        throw Pic2SVGError.badCheckpoint("缺少专家权重 \(key)")
                    }
                    if quantizeExperts {
                        let (qv, sv, bv) = MLX.quantized(t, groupSize: 64, bits: expertBits, mode: .affine)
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
                throw Pic2SVGError.badCheckpoint("重复权重键 \(target)")
            }
            converted[target] = v
        }
        return converted
    }

    // MARK: - Forward

    /// Encode the prepared image into (1057, hidden) visual features with 2-D tile tagging.
    public func encode(_ image: MLXArray) -> MLXArray {
        let x = image.asType(visionDType)
        let sam = self.sam(x)                                        // (1, 32, 32, 1024)
        let clip = self.clip(x, sam: sam)[0..., 1..., 0...]           // (1, 1024, 1024)
        let samFlat = sam.reshaped(1, 1024, 1024)
        let fused = projector(MLX.concatenated([clip, samFlat], axis: -1))   // (1, 1024, 1280)
        // 2-D tile tag: newline token after each row of 32, then one view separator.
        let rows = fused.reshaped(SVGModelConfig.tileRows, SVGModelConfig.tileCols, -1)
        let newline = MLX.zeros([SVGModelConfig.tileRows, 1, SVGModelConfig.hiddenSize], dtype: visionDType)
            + imageNewline.asType(visionDType)
        let tagged = MLX.concatenated([rows, newline], axis: 1)      // (32, 33, 1280)
        let flat = tagged.reshaped(-1, SVGModelConfig.hiddenSize)    // (1056, 1280)
        let feats = MLX.concatenated([flat, viewSeparator.asType(visionDType)[.newAxis, 0...]], axis: 0)  // (1057, 1280)
        return visionDType == dtype ? feats : feats.asType(dtype)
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
