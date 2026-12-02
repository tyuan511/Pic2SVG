// Config.swift — Architecture constants of baidu/Unlimited-SVG (DeepSeek-OCR lineage).
// Verified against the official checkpoint config.json and the MIT reference
// implementations (cjyhjy/unlimited-svg-apple-silicon vendor files).

import Foundation

public enum SVGModelConfig {
    // Language model (DeepseekV2, MHA without MLA)
    public static let vocabSize = 129_280
    public static let hiddenSize = 1_280
    public static let intermediateSize = 6_848        // dense layer 0
    public static let moeIntermediateSize = 896       // per routed expert
    public static let numHiddenLayers = 12
    public static let numAttentionHeads = 10
    public static let numKeyValueHeads = 10
    public static let headDim = hiddenSize / numAttentionHeads   // 128
    public static let nRoutedExperts = 64
    public static let nSharedExperts = 2
    public static let numExpertsPerTok = 6
    public static let firstKDenseReplace = 1          // layer 0 dense, layers 1..11 MoE
    public static let routedScalingFactor: Float = 1.0
    public static let normTopkProb = false
    public static let rmsNormEps: Float = 1e-6
    public static let ropeTheta: Float = 10_000
    public static let bosTokenId = 0
    public static let eosTokenId = 1

    // DeepEncoder
    public static let samImageSize = 1024             // pos-embed reference grid (interpolated to 128)
    public static let samPatchSize = 16
    public static let samEmbedDim = 768
    public static let samDepth = 12
    public static let samNumHeads = 12
    public static let samWindowSize = 14
    public static let samGlobalAttnIndexes: Set<Int> = [2, 5, 8, 11]
    public static let samNeckOut = 256

    public static let clipHidden = 1024
    public static let clipIntermediate = 4096
    public static let clipLayers = 24
    public static let clipHeads = 16
    public static let clipPatch = 14
    public static let clipLayerNormEps: Float = 1e-5

    // Projector / tiling
    public static let projectorIn = 2048
    public static let projectorOut = hiddenSize                  // 1280
    public static let tileRows = 32
    public static let tileCols = 32
    public static var visionTokens: Int { tileRows * (tileCols + 1) + 1 }   // 1057

    // Runtime
    public static let inputResolution = 2048          // global view, no tiling
    public static let contextLength = 32_768
    public static let defaultMaxTokens = 30_000

    // Special ids (" SVG:" suffix validated against the released tokenizer)
    public static let imageTokenId = 128_815
    public static let expectedSuffix: [Int] = [125_430, 28]
    public static let svgCloseTag = "</svg>"
}
