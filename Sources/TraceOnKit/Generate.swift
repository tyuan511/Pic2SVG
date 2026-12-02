// Generate.swift — streaming greedy generation loop.
//
// Pipeline per request:
//   preprocess → SAM+CLIP encode → prefill → greedy decode with stop on
//   EOS / "</svg>" / token budget, emitting incremental text events.

import Foundation
import MLX

public enum GenerationStopReason: String, Sendable {
    case eos
    case svgClose = "svg_close"
    case limit
}

public struct GenerationStats: Sendable, Equatable {
    public var tokens: Int = 0
    public var encodeSeconds: Double = 0
    public var prefillSeconds: Double = 0
    public var firstTokenSeconds: Double = 0
    public var decodeSeconds: Double = 0
    public var stopReason: GenerationStopReason = .limit
    public var tokensPerSecond: Double { decodeSeconds > 0 ? Double(max(tokens - 1, 0)) / decodeSeconds : 0 }

    public init(tokens: Int = 0, encodeSeconds: Double = 0, prefillSeconds: Double = 0,
                firstTokenSeconds: Double = 0, decodeSeconds: Double = 0,
                stopReason: GenerationStopReason = .limit) {
        self.tokens = tokens
        self.encodeSeconds = encodeSeconds
        self.prefillSeconds = prefillSeconds
        self.firstTokenSeconds = firstTokenSeconds
        self.decodeSeconds = decodeSeconds
        self.stopReason = stopReason
    }
}

public enum GenerationEvent: Sendable {
    case started
    case encoded(seconds: Double)
    case delta(text: String, tokens: Int, tokensPerSecond: Double)
    case finished(raw: String, stats: GenerationStats)
}

public final class SVGGenerator {
    let model: UnlimitedSVGModel
    let tokenizer: TraceOnTokenizer
    let caches: [KVCache]
    public var maxTokens: Int = SVGModelConfig.defaultMaxTokens
    public var stopRequested = false
    /// Overlap the next GPU step with host-side token consumption.
    public var pipeline = true

    public init(model: UnlimitedSVGModel, tokenizer: TraceOnTokenizer) {
        self.model = model
        self.tokenizer = tokenizer
        self.caches = model.language.makeCaches()
    }

    public func reset() {
        for c in caches { c.reset() }
        stopRequested = false
    }

    /// Run generation for one image, delivering events through `onEvent` (called
    /// on the caller's thread; MLX work happens here synchronously).
    public func run(imageURL: URL,
                    onEvent: @escaping (GenerationEvent) -> Void) throws -> (String, GenerationStats) {
        reset()
        onEvent(.started)

        var stats = GenerationStats()
        let t0 = Date()

        // 1. Preprocess + encode
        let prepared = try ImagePreprocess.prepare(at: imageURL)
        let feats = model.encode(prepared.mlxArray())
        MLX.eval(feats)
        MLX.Memory.clearCache()
        stats.encodeSeconds = Date().timeIntervalSince(t0)
        onEvent(.encoded(seconds: stats.encodeSeconds))

        // 2. Prefill

        let t1 = Date()
        let ids = tokenizer.promptIds()
        let logits = model.prefill(ids: ids, features: feats, caches: caches)
        var token = Int32(logits.argMax().item(Int32.self))
        MLX.eval(token)
        stats.firstTokenSeconds = Date().timeIntervalSince(t0)
        stats.prefillSeconds = Date().timeIntervalSince(t1)

        // 3. Decode. Greedy, with optional pipelining: the next step is queued on
        //    the GPU (chained on the pending token) before the current token is
        //    consumed on the host, so the GPU never idles between steps.
        let detok = tokenizer.detokenizer()
        let decodeStart = Date()
        var raw = ""
        var reason: GenerationStopReason = .limit
        let budget = min(maxTokens, SVGModelConfig.contextLength - ids.count)
        var pending: MLXArray?            // async token queued by the previous iteration

        for count in 1...max(budget, 1) {
            if stopRequested { reason = .limit; break }

            // Queue the step after the current token (chained on `pending` if any).
            var queued: MLXArray? = nil
            if pipeline && count < budget {
                let input: MLXArray = pending ?? MLXArray(token)
                let next = model.step(input, caches: caches).argMax()
                MLX.asyncEval(next)
                queued = next
            }
            if let p = pending {                 // wait for the current token
                token = Int32(p.item(Int32.self))
                pending = nil
            }

            if token == Int32(SVGModelConfig.eosTokenId) {
                stats.tokens = count
                reason = .eos
                break
            }
            let delta = detok.append(token: Int(token))
            stats.tokens = count
            if !delta.isEmpty {
                raw += delta
                let now = Date()
                let tps = Double(max(count - 1, 0)) / max(now.timeIntervalSince(decodeStart), 1e-9)
                onEvent(.delta(text: delta, tokens: count, tokensPerSecond: tps))
                if detok.tail.contains(SVGModelConfig.svgCloseTag) {
                    reason = .svgClose
                    break
                }
            }
            if count >= budget {
                reason = .limit
                break
            }
            pending = queued
            if !pipeline, let q = queued {
                token = Int32(q.item(Int32.self))
                pending = nil
            }
        }
        if pipeline { MLX.eval(token) }

        raw += detok.flush()
        stats.decodeSeconds = Date().timeIntervalSince(decodeStart)
        stats.stopReason = reason
        onEvent(.finished(raw: raw, stats: stats))
        return (raw, stats)
    }
}
