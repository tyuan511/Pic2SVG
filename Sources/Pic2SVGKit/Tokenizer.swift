// Tokenizer.swift — HF fast tokenizer wrapper + prompt construction +
// incremental detokenization, validated against the released checkpoint.

import Foundation
import Tokenizers
import Hub

public final class Pic2SVGTokenizer {
    public let tokenizer: Tokenizer

    public init(modelDir: URL) throws {
        let tokURL = modelDir.appendingPathComponent("tokenizer.json")
        let cfgURL = modelDir.appendingPathComponent("tokenizer_config.json")
        guard FileManager.default.fileExists(atPath: tokURL.path) else {
            throw Pic2SVGError.missingFile(tokURL.path)
        }
        let tokData = try Data(contentsOf: tokURL)
        var cfgData: Data
        if FileManager.default.fileExists(atPath: cfgURL.path) {
            cfgData = try Data(contentsOf: cfgURL)
        } else {
            cfgData = Data("{}".utf8)
        }
        let cfgJSON = try JSONSerialization.jsonObject(with: cfgData, options: [.fragmentsAllowed])
        let tokJSON = try JSONSerialization.jsonObject(with: tokData, options: [.fragmentsAllowed])
        let tokenizerConfig = Config(cfgJSON as! [NSString: Any])
        let tokenizerData = Config(tokJSON as! [NSString: Any])
        self.tokenizer = try AutoTokenizer.from(tokenizerConfig: tokenizerConfig,
                                                tokenizerData: tokenizerData,
                                                strict: false)
        try self.validate()
    }

    private func validate() throws {
        let suffix = tokenizer.encode(text: " SVG:", addSpecialTokens: false)
        guard suffix == SVGModelConfig.expectedSuffix else {
            throw Pic2SVGError.badCheckpoint(
                "tokenizer 与已审校 checkpoint 不一致: \" SVG:\" → \(suffix), 期望 \(SVGModelConfig.expectedSuffix)")
        }
        let imageId = tokenizer.convertTokenToId("<image>")
        guard imageId == SVGModelConfig.imageTokenId else {
            throw Pic2SVGError.badCheckpoint("<image> id = \(String(describing: imageId)), 期望 \(SVGModelConfig.imageTokenId)")
        }
    }

    /// Prompt token ids: [BOS] + <image> placeholders + " SVG:".
    /// (Image placeholders are spliced out in favor of visual embeddings at prefill.)
    public func promptIds() -> [Int] {
        [SVGModelConfig.bosTokenId]
            + [Int](repeating: SVGModelConfig.imageTokenId, count: SVGModelConfig.visionTokens)
            + SVGModelConfig.expectedSuffix
    }

    /// Incremental detokenizer that holds back incomplete UTF-8 sequences.
    public final class Detokenizer {
        let tokenizer: Pic2SVGTokenizer
        var pending: [Int] = []
        public private(set) var text = ""
        public private(set) var tail = ""

        init(_ tokenizer: Pic2SVGTokenizer) {
            self.tokenizer = tokenizer
        }

        /// Append a token; returns the newly completed text fragment ("" if a
        /// multibyte sequence is still incomplete).
        func append(token: Int) -> String {
            pending.append(token)
            let delta = tokenizer.tokenizer.decode(tokens: pending, skipSpecialTokens: false)
            if delta.hasSuffix("\u{FFFD}") {
                return ""                       // incomplete UTF-8; keep buffering
            }
            pending.removeAll(keepingCapacity: true)
            text += delta
            if !delta.isEmpty {
                tail += delta
                if tail.utf8.count > 256 {
                    tail = String(tail.suffix(128))
                }
            }
            return delta
        }

        /// Flush any buffered tokens at the end of generation.
        func flush() -> String {
            guard !pending.isEmpty else { return "" }
            let delta = tokenizer.tokenizer.decode(tokens: pending, skipSpecialTokens: false)
            pending.removeAll()
            text += delta
            if !delta.isEmpty {
                tail += delta
                if tail.utf8.count > 256 {
                    tail = String(tail.suffix(128))
                }
            }
            return delta
        }
    }

    public func detokenizer() -> Detokenizer {
        Detokenizer(self)
    }

    /// Decode a full token sequence to text.
    public func decode(_ tokens: [Int]) -> String {
        tokenizer.decode(tokens: tokens, skipSpecialTokens: false)
    }
}
