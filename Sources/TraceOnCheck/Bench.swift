// Bench.swift — per-stage timing for the kernel. Run via `TraceOnCheck <model> bench <image> [--int8] [--cache-mib N] [--steps N]`.

import Foundation
import MLX
import TraceOnKit

enum Bench {
    static func now() -> Double { CFAbsoluteTimeGetCurrent() }

    static func sync() {
        let a = MLX.arange(0, 1, dtype: .int32)
        MLX.eval(a)
        _ = a.item(Int32.self)
    }

    static func run(modelDir: URL, image: URL, precision: Precision, cacheMiB: Int?, steps: Int) throws {
        if let m = cacheMiB { MLX.Memory.cacheLimit = m * 1_048_576 }
        if let v = ProcessInfo.processInfo.environment["BIAS_VARIANT"], let iv = Int(v) { SAMAttention.biasVariant = iv }
        if let c = ProcessInfo.processInfo.environment["CHUNK"], let ic = Int(c) { SAMAttention.chunkSize = ic }
        let visionDType: DType
        if ProcessInfo.processInfo.environment["VISION_FP16"] == "1" {
            visionDType = .float16
        } else if ProcessInfo.processInfo.environment["VISION_BF16"] == "1" {
            visionDType = .bfloat16
        } else {
            visionDType = UnlimitedSVGModel.defaultVisionDType
        }
        var t = now()
        let model = try UnlimitedSVGModel.load(modelDir: modelDir, dtype: .bfloat16,
                                               visionDType: visionDType, precision: precision)
        sync()
        print(String(format: "load (vision=%@): %.2fs", visionDType == .float16 ? "fp16" : "bf16", now() - t))

        let tok = try TraceOnTokenizer(modelDir: modelDir)
        let ids = tok.promptIds()
        t = now()
        let prepared = try ImagePreprocess.prepare(at: image)
        print(String(format: "preprocess: %.3fs", now() - t))

        // --- encode, with per-stage timing (each stage forced to materialize) ---
        var stage: [String: Double] = [:]
        var order: [String] = []
        var blockTag = "?"
        perfSink = { name, arr in
            let s = now(); MLX.eval(arr); let e = now() - s
            if name.hasPrefix("sam.block") { blockTag = name }
            let key = name.hasPrefix("sam.") ? name : "\(name)@\(blockTag)"
            if stage[key] == nil { order.append(key) }
            stage[key, default: 0] += e
        }
        for round in 0..<2 {
            t = now()
            let feats = model.encode(prepared.mlxArray())
            MLX.eval(feats)
            let enc = now() - t
            print(String(format: "encode round %d: %.3fs", round, enc))
            if round == 1 {
                for k in order where k.hasPrefix("sam.") || k.contains("@sam.block0") || k.contains("@sam.block2") || k.contains("@sam.block11") {
                    print("   " + k.padding(toLength: 22, withPad: " ", startingAt: 0) + String(format: "%.3fs", stage[k] ?? 0))
                }
                let sam = order.filter { $0.hasPrefix("sam.") }.reduce(0.0) { $0 + (stage[$1] ?? 0) }
                let clip = order.filter { $0.hasPrefix("clip.") }.reduce(0.0) { $0 + (stage[$1] ?? 0) }
                print(String(format: "   SAM total %.3fs · CLIP total %.3fs", sam, clip))
            }
        }
        perfSink = nil

        // --- prefill ---
        MLX.Memory.clearCache()
        t = now()
        let feats = model.encode(prepared.mlxArray())
        MLX.eval(feats)
        MLX.Memory.clearCache()
        let encTime = now() - t
        t = now()
        let caches = model.makeCaches()
        var logits = model.prefill(ids: ids, features: feats, caches: caches)
        MLX.eval(logits)
        var token = Int32(logits.argMax().item(Int32.self))
        let pre = now() - t
        print(String(format: "encode %.3fs · prefill %.3fs · first token %d", encTime, pre, token))

        // --- decode, timed in blocks to see steady-state ---
        var times: [Double] = []
        for _ in 0..<steps {
            let s = now()
            logits = model.step(token, caches: caches)
            token = Int32(logits.argMax().item(Int32.self))
            times.append(now() - s)
        }
        let steady = times.dropFirst(10)
        let meanMs = steady.reduce(0, +) / Double(steady.count)
        print(String(format: "decode: mean %.2f ms/step = %.1f tok/s (min %.2f, p50 %.2f)", meanMs * 1000, 1 / meanMs,
                     steady.min()! * 1000, steady.sorted()[steady.count / 2] * 1000))
        let sorted = steady.sorted()
        let p90 = sorted[Int(Double(sorted.count) * 0.9)]
        print(String(format: "         p90 %.2f ms · steps where step%64==0: %.2f ms (KV cache growth)", p90 * 1000,
                     times.enumerated().filter { $0.offset % 64 == 63 }.map { $0.element * 1000 }.mean()))

        // Pure GPU throughput: chain N steps lazily (token as array), one sync at the end.
        var chained = 30
        var tokArr = MLXArray([token], [1, 1])
        var chain: [MLXArray] = []
        let tc = now()
        while chained > 0 {
            let l = model.step(tokArr, caches: caches)
            tokArr = l.argMax().reshaped(1, 1)
            chain.append(tokArr)
            chained -= 1
        }
        MLX.eval(tokArr)
        let chainMs = (now() - tc) / Double(30) * 1000
        print(String(format: "decode async chain: %.2f ms/step (host overhead ≈ %.2f ms/step)", chainMs, meanMs * 1000 - chainMs))
    }
}

extension Array where Element == Double {
    func mean() -> Double { isEmpty ? 0 : reduce(0, +) / Double(count) }
}
