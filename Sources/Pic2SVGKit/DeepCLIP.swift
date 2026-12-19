// DeepCLIP.swift — the CLIP-L stage ("vision_model") of the DeepEncoder.
//
// Consumes the SAM output (32×32×1024) as patch embeddings, prepends a class
// token, adds position embeddings interpolated 16→32, runs 24 transformer
// layers with QuickGELU and full (unmasked) attention, drops the class token.
//
// Input:  (1, 2048, 2048, 3) image + SAM output (1, 32, 32, 1024)
// Output: (1, 1025, 1024)  [class token first]

import Foundation
import MLX
import MLXNN

private let compiledQuickGELU: (MLXArray) -> MLXArray = MLX.compile(shapeless: true) { x in
    x * sigmoid(1.702 * x)
}

func quickGELU(_ x: MLXArray) -> MLXArray {
    compiledQuickGELU(x)
}

final class CLIPAttention {
    let numHeads: Int
    let headDim: Int
    let scale: Float
    let qkvProj: Linear
    let outProj: Linear

    init(bag: WeightBag, prefix: String, dims: Int, numHeads: Int) throws {
        self.numHeads = numHeads
        self.headDim = dims / numHeads
        self.scale = pow(Float(self.headDim), -0.5)
        qkvProj = Linear(weight: try bag.get("\(prefix).qkv_proj.weight"), bias: try bag.get("\(prefix).qkv_proj.bias"))
        outProj = Linear(weight: try bag.get("\(prefix).out_proj.weight"), bias: try bag.get("\(prefix).out_proj.bias"))
    }

    /// x: (B, L, D); full bidirectional attention (no mask).
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let B = x.dim(0), L = x.dim(1)
        let qkv = qkvProj(x)                                          // (B, L, 3D)
        let parts = MLX.split(qkv, parts: 3, axis: 2)
        let queries = parts[0].reshaped(B, L, numHeads, headDim).transposed(0, 2, 1, 3)
        let keys = parts[1].reshaped(B, L, numHeads, headDim).transposed(0, 2, 1, 3)
        let values = parts[2].reshaped(B, L, numHeads, headDim).transposed(0, 2, 1, 3)
        let out = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: nil)
        return outProj(out.transposed(0, 2, 1, 3).reshaped(B, L, -1))
    }
}

final class CLIPMLP {
    let fc1: Linear
    let fc2: Linear

    init(bag: WeightBag, prefix: String, hidden: Int, intermediate: Int) throws {
        fc1 = Linear(weight: try bag.get("\(prefix).fc1.weight"), bias: try bag.get("\(prefix).fc1.bias"))
        fc2 = Linear(weight: try bag.get("\(prefix).fc2.weight"), bias: try bag.get("\(prefix).fc2.bias"))
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(quickGELU(fc1(x)))
    }
}

final class CLIPEncoderLayer {
    let selfAttn: CLIPAttention
    let layerNorm1: LN
    let layerNorm2: LN
    let mlp: CLIPMLP

    init(bag: WeightBag, prefix: String, dims: Int, heads: Int, eps: Float) throws {
        layerNorm1 = LN(weight: try bag.get("\(prefix).layer_norm1.weight"), bias: try bag.get("\(prefix).layer_norm1.bias"), eps: eps)
        layerNorm2 = LN(weight: try bag.get("\(prefix).layer_norm2.weight"), bias: try bag.get("\(prefix).layer_norm2.bias"), eps: eps)
        selfAttn = try CLIPAttention(bag: bag, prefix: "\(prefix).self_attn", dims: dims, numHeads: heads)
        mlp = try CLIPMLP(bag: bag, prefix: prefix + ".mlp", hidden: dims, intermediate: SVGModelConfig.clipIntermediate)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = selfAttn(layerNorm1(x))
        let h = x + y
        let m = mlp(layerNorm2(h))
        return h + m
    }
}

final class DeepCLIPModel {
    let classEmbedding: MLXArray                       // (1024,)
    let positionEmbedding: MLXArray                    // (257, 1024)
    let preLayerNorm: LN                        // checkpoint key: pre_layrnorm (sic)
    let layers: [CLIPEncoderLayer]
    private var posCache: (tgtTokens: Int, dtype: DType, table: MLXArray)?

    init(bag: WeightBag) throws {
        classEmbedding = try bag.get("vision_model.embeddings.class_embedding")
        positionEmbedding = try bag.get("vision_model.embeddings.position_embedding.weight")
        preLayerNorm = LN(weight: try bag.get("vision_model.pre_layrnorm.weight"), bias: try bag.get("vision_model.pre_layrnorm.bias"), eps: 1e-5)

        var ls: [CLIPEncoderLayer] = []
        ls.reserveCapacity(SVGModelConfig.clipLayers)
        for i in 0..<SVGModelConfig.clipLayers {
            ls.append(try CLIPEncoderLayer(
                bag: bag, prefix: "vision_model.transformer.layers.\(i)",
                dims: SVGModelConfig.clipHidden,
                heads: SVGModelConfig.clipHeads,
                eps: SVGModelConfig.clipLayerNormEps))
        }
        layers = ls
    }

    /// Interpolate (257, 1024) pos table (16×16 grid + CLS) to tgtTokens (1025 = 32²+1).
    func absolutePositions(tgtTokens: Int, dtype: DType) -> MLXArray {
        if let cached = posCache, cached.tgtTokens == tgtTokens, cached.dtype == dtype {
            return cached.table
        }
        let all = positionEmbedding.reshaped(-1, positionEmbedding.dim(1))   // (257, 1024)
        let cls = all[0..<1]
        let grid = all[1...]
        let srcSize = 16                                    // sqrt(256), pretraining 224/14
        let tgtSize = Int(Double(tgtTokens - 1).squareRoot().rounded(.down))
        let resized: MLXArray
        if srcSize != tgtSize {
            let g = grid.reshaped(1, srcSize, srcSize, -1).transposed(0, 3, 1, 2).asType(.float32)
            resized = bicubicNCHW(g, outH: tgtSize, outW: tgtSize)
                .asType(dtype)
                .transposed(0, 2, 3, 1)
                .reshaped(tgtSize * tgtSize, -1)
        } else {
            resized = grid
        }
        let table = concatenated([cls, resized], axis: 0).reshaped(1, tgtSize * tgtSize + 1, -1)
        MLX.eval(table)
        posCache = (tgtTokens, dtype, table)
        return table
    }

    /// x: image (unused at runtime, patch embeddings come from SAM); sam: (1, 32, 32, 1024)
    /// Returns (1, 1025, 1024).
    func callAsFunction(_ x: MLXArray, sam: MLXArray) -> MLXArray {
        let patchTokens = sam.flattened(start: 1, end: 2)             // (1, 1024, 1024)
        let cls = classEmbedding[.newAxis, .newAxis, 0...]            // (1, 1, 1024)
        var emb = concatenated([cls, patchTokens], axis: 1)           // (1, 1025, 1024)
        emb = emb + absolutePositions(tgtTokens: emb.dim(1), dtype: emb.dtype)
        var h = preLayerNorm(emb)
        for (i, layer) in layers.enumerated() {
            h = layer(h)
            if i % 6 == 5 || i == 0 { perfSink?("clip.layers", h) }
        }
        return h
    }
}
