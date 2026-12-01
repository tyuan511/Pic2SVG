// Model.swift — UnlimitedSVG model: DeepEncoder (SAM + DeepCLIP) + projector +
// DeepseekV2 MoE decoder + LM head. Loads the official Hugging Face checkpoint
// (model-00001-of-000001.safetensors, BF16) with in-memory key remapping, so no
// offline conversion step is required.

import Foundation
import MLX
import MLXNN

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
    let lmHead: Linear
    let imageNewline: MLXArray
    let viewSeparator: MLXArray
    let dtype: DType

    init(bag: WeightBag, dtype: DType) {
        language = DeepseekLanguageModel(bag: bag)
        sam = SAMEncoder(bag: bag)
        clip = DeepCLIPModel(bag: bag)
        projector = Linear(weight: bag.get("projector.weight"), bias: bag.get("projector.bias"))
        lmHead = Linear(weight: bag.get("lm_head.weight"), bias: nil)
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

    public static func load(modelDir: URL, dtype: DType = .bfloat16,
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

        progress?("读取权重 (约 6.7 GB, 需要一点时间)…")
        let raw = try MLX.loadArrays(url: shard)
        progress?("重映射专家权重…")
        let converted = try Self.remapOfficial(raw)
        let bag = WeightBag(converted)
        progress?("构建模型…")
        let model = UnlimitedSVGModel(bag: bag, dtype: dtype)
        progress?("预分配显存…")
        MLX.eval(model.allEval())
        return model
    }

    /// Everything that must be materialized on the GPU once.
    func allEval() -> [MLXArray] {
        var arrays: [MLXArray] = []
        arrays.append(imageNewline)
        arrays.append(viewSeparator)
        arrays.append(lmHead.weight)
        arrays.append(projector.weight)
        if let b = projector.bias { arrays.append(b) }
        arrays.append(language.embedWeight)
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
                arrays.append(moe.switchMLP.gateProj.weight)
                arrays.append(moe.switchMLP.upProj.weight)
                arrays.append(moe.switchMLP.downProj.weight)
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
    public static func remapOfficial(_ weights: [String: MLXArray]) throws -> [String: MLXArray] {
        var converted: [String: MLXArray] = [:]

        // Stack routed experts for layers 1..11.
        for layer in 1..<SVGModelConfig.numHiddenLayers {
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                var tensors: [MLXArray] = []
                tensors.reserveCapacity(SVGModelConfig.nRoutedExperts)
                for i in 0..<SVGModelConfig.nRoutedExperts {
                    let key = "model.layers.\(layer).mlp.experts.\(i).\(projection).weight"
                    guard let t = weights[key] else {
                        throw TraceOnError.badCheckpoint("缺少专家权重 \(key)")
                    }
                    tensors.append(t)
                }
                let stacked = MLX.stacked(tensors)     // (64, out, in)
                converted["language.layers.\(layer).mlp.switch_mlp.\(projection).weight"] = stacked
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
        let emb = embedLookup(language.embedWeight, idsArray)                     // (1, L, D)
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
