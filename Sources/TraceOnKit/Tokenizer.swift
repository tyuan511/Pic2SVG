// Tokenizer.swift — HF fast tokenizer wrapper + prompt construction +
// incremental detokenization, validated against the released checkpoint.

import Foundation
import Tokenizers
import Hub

public final class TraceOnTokenizer {
    public let tokenizer: Tokenizer

    public init(modelDir: URL) throws {
        let tokURL = modelDir.appendingPathComponent("tokenizer.json")
        let cfgURL = modelDir.appendingPathComponent("tokenizer_config.json")
        guard FileManager.default.fileExists(atPath: tokURL.path) else {
            throw TraceOnError.missingFile(tokURL.path)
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
            throw TraceOnError.badCheckpoint(
                "tokenizer 与已审校 checkpoint 不一致: \" SVG:\" → \(suffix), 期望 \(SVGModelConfig.expectedSuffix)")
        }
        let imageId = tokenizer.convertTokenToId("<image>")
        guard imageId == SVGModelConfig.imageTokenId else {
            throw TraceOnError.badCheckpoint("<image> id = \(String(describing: imageId)), 期望 \(SVGModelConfig.imageTokenId)")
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
        let tokenizer: TraceOnTokenizer
        var pending: [Int] = []
        public private(set) var text = ""

        init(_ tokenizer: TraceOnTokenizer) {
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
            pending.removeAll()
            text += delta
            return delta
        }

        /// Flush any buffered tokens at the end of generation.
        func flush() -> String {
            guard !pending.isEmpty else { return "" }
            let delta = tokenizer.tokenizer.decode(tokens: pending, skipSpecialTokens: false)
            pending.removeAll()
            text += delta
            return delta
        }

        public var tail: String {
            String(text.suffix(256))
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
