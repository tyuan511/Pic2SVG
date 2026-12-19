// Generate.swift — streaming greedy generation loop.
//
// Pipeline per request:
//   preprocess → SAM+CLIP encode → prefill → greedy decode with stop on
//   EOS / "</svg>" / token budget, emitting incremental text events.

import Foundation
import MLX
import MLXNN
import MLXRandom

public enum GenerationStopReason: String, Sendable {
    case eos
    case svgClose = "svg_close"
    case limit
    case cancelled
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
    let tokenizer: Pic2SVGTokenizer
    let caches: [KVCache]
    public var maxTokens: Int = SVGModelConfig.defaultMaxTokens
    /// Sampling temperature; 0 = deterministic greedy argmax (default).
    public var temperature: Float = 0.0
    /// Nucleus sampling threshold when `temperature > 0` (1.0 disables top-p filtering).
    public var topP: Float = 0.95
    /// Candidate pool size before nucleus sorting (reduces full-vocab sort cost).
    public var topKCandidates: Int = 256
    private let stopLock = NSLock()
    private var _stopRequested = false
    public var stopRequested: Bool {
        get {
            stopLock.lock()
            defer { stopLock.unlock() }
            return _stopRequested
        }
        set {
            stopLock.lock()
            _stopRequested = newValue
            stopLock.unlock()
        }
    }
    /// Overlap the next GPU step with host-side token consumption.
    public var pipeline = true

    public init(model: UnlimitedSVGModel, tokenizer: Pic2SVGTokenizer) {
        self.model = model
        self.tokenizer = tokenizer
        self.caches = model.language.makeCaches()
    }

    public func reset() {
        for c in caches { c.reset() }
        stopRequested = false
    }

    private func sampleToken(from logits: MLXArray) -> MLXArray {
        guard temperature > 0 else {
            return logits.argMax()
        }
        let scaled = logits.asType(.float32) / temperature
        if topP > 0 && topP < 1 {
            let vocab = scaled.dim(-1)
            if topKCandidates > 0 && topKCandidates < vocab {
                let k = topKCandidates
                let topIdx = MLX.argPartition(-scaled, kth: k - 1, axis: -1)[0..<k]
                let topLogits = MLX.take(scaled, topIdx)
                let order = MLX.argSort(-topLogits)
                let sortedLogits = MLX.take(topLogits, order)
                let sortedProbs = softmax(sortedLogits, axis: -1)
                let cumProbs = MLX.cumsum(sortedProbs, axis: -1)
                let shiftedCum = cumProbs - sortedProbs
                let masked = MLX.where(shiftedCum .< topP, sortedLogits, MLXArray(-Float.infinity))
                let sampledPos = MLXRandom.categorical(masked)
                return topIdx[order[sampledPos]]
            }
            let sortedIdx = MLX.argSort(-scaled)
            let sortedLogits = MLX.take(scaled, sortedIdx)
            let sortedProbs = softmax(sortedLogits, axis: -1)
            let cumProbs = MLX.cumsum(sortedProbs, axis: -1)
            let shiftedCum = cumProbs - sortedProbs
            let masked = MLX.where(shiftedCum .< topP, sortedLogits, MLXArray(-Float.infinity))
            let sampledPos = MLXRandom.categorical(masked)
            return sortedIdx[sampledPos]
        }
        return MLXRandom.categorical(scaled)
    }

    /// Run generation for one image, delivering events through `onEvent` (called
    /// on the caller's thread; MLX work happens here synchronously).
    public func run(imageURL: URL,
                    onEvent: @escaping (GenerationEvent) -> Void) throws -> (String, GenerationStats) {
        reset()
        onEvent(.started)

        var stats = GenerationStats()
        let t0 = Date()

        if stopRequested {
            stats.stopReason = .cancelled
            onEvent(.finished(raw: "", stats: stats))
            return ("", stats)
        }

        // 1. Preprocess + encode
        let prepared = try ImagePreprocess.prepare(at: imageURL)
        if stopRequested {
            stats.stopReason = .cancelled
            onEvent(.finished(raw: "", stats: stats))
            return ("", stats)
        }
        let feats = model.encode(prepared.mlxArray())
        MLX.eval(feats)
        MLX.Memory.clearCache()
        stats.encodeSeconds = Date().timeIntervalSince(t0)
        onEvent(.encoded(seconds: stats.encodeSeconds))

        if stopRequested {
            stats.stopReason = .cancelled
            onEvent(.finished(raw: "", stats: stats))
            return ("", stats)
        }

        // 2. Prefill
        let t1 = Date()
        let ids = tokenizer.promptIds()
        let logits = model.prefill(ids: ids, features: feats, caches: caches)
        var token = Int32(sampleToken(from: logits).item(Int32.self))
        MLX.eval(token)
        stats.firstTokenSeconds = Date().timeIntervalSince(t0)
        stats.prefillSeconds = Date().timeIntervalSince(t1)

        // 3. Decode. Greedy (temperature == 0) or nucleus-sampled, with optional
        //    pipelining: the next step is queued on the GPU (chained on the
        //    pending token) before the current token is consumed on the host.
        let detok = tokenizer.detokenizer()
        let decodeStart = Date()
        var raw = ""
        var reason: GenerationStopReason = .limit
        let budget = min(maxTokens, SVGModelConfig.contextLength - ids.count)
        var pending: MLXArray?            // async token queued by the previous iteration
        var lastQueued: MLXArray?         // track latest in-flight asyncEval for clean drain

        for count in 1...max(budget, 1) {
            if stopRequested { reason = .cancelled; break }

            // Queue the step after the current token (chained on `pending` if any).
            var queued: MLXArray? = nil
            if pipeline && count < budget {
                let input: MLXArray = pending ?? MLXArray(token)
                let next = sampleToken(from: model.step(input, caches: caches))
                MLX.asyncEval(next)
                queued = next
                lastQueued = next
            }
            if let p = pending {                 // wait for the current token
                token = Int32(p.item(Int32.self))
                pending = nil
                if lastQueued === p { lastQueued = nil }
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
            if pipeline {
                pending = queued
            } else {
                let next = sampleToken(from: model.step(MLXArray(token), caches: caches))
                token = Int32(next.item(Int32.self))
            }
        }
        // Drain any in-flight async GPU step before returning so caches are never
        // mutated/reset by a subsequent run while the GPU is still reading them.
        if let inflight = lastQueued {
            MLX.eval(inflight)
        } else if let p = pending {
            MLX.eval(p)
        }

        raw += detok.flush()
        stats.decodeSeconds = Date().timeIntervalSince(decodeStart)
        stats.stopReason = reason
        onEvent(.finished(raw: raw, stats: stats))
        return (raw, stats)
    }
}
