// TraceOnCheck — verification harness for the TraceOnKit kernel.
//
//   TraceOnCheck <model-dir> [--image <img> --dump <dir>]
//
// 1. tokenizer sanity (prompt ids, special tokens)
// 2. checkpoint key remap completeness + shapes
// 3. optional: run the encoder + prefill on an image and dump features /
//    first-step logits as .npy for parity comparison against the reference.

import Foundation
import MLX
import TraceOnKit

@main
struct TraceOnCheck {
    static func main() throws {
        var args = Array(CommandLine.arguments.dropFirst())
        var modelDir = URL(fileURLWithPath: "DL")
        var image: String?
        var dumpDir: URL?
        var bench = false
        var precision = Precision.bf16
        var cacheMiB: Int?
        var steps = 120
        while let arg = args.first {
            args.removeFirst()
            switch arg {
            case "bench": bench = true
            case "--image": image = args.isEmpty ? nil : args.removeFirst()
            case "--dump": dumpDir = URL(fileURLWithPath: args.isEmpty ? "/tmp/traceon-dump" : args.removeFirst())
            case "--int8": precision = .int8
    case "--int4e": precision = .int4experts
            case "--cache-mib": cacheMiB = Int(args.isEmpty ? "0" : args.removeFirst())
            case "--steps": steps = Int(args.isEmpty ? "120" : args.removeFirst()) ?? 120
            default: modelDir = URL(fileURLWithPath: arg)
            }
        }
        if bench {
            guard let image else { throw TraceOnError.invalidOutput("bench 需要 --image") }
            try Bench.run(modelDir: modelDir, image: URL(fileURLWithPath: image), precision: precision,
                           cacheMiB: cacheMiB, steps: steps)
            return
        }

        // 1. Tokenizer
        let tok = try TraceOnTokenizer(modelDir: modelDir)
        let ids = tok.promptIds()
        let expect = 1 + SVGModelConfig.visionTokens + SVGModelConfig.expectedSuffix.count
        precondition(ids.count == expect, "prompt length \(ids.count) != \(expect)")
        print("✓ tokenizer: \(ids.count) prompt ids, suffix \(ids.suffix(2))")

        // 2. Remap
        let primary = modelDir.appendingPathComponent("model-00001-of-000001.safetensors")
        let fallback = modelDir.appendingPathComponent("model.safetensors")
        let shard = FileManager.default.fileExists(atPath: primary.path) ? primary : fallback
        let raw = try MLX.loadArrays(url: shard)
        let converted = try UnlimitedSVGModel.remapOfficial(raw)
        let expectedCount = raw.count - 11 * 64 * 3 + 11 * 3
        precondition(converted.count == expectedCount, "remap count \(converted.count) != \(expectedCount)")
        let checks: [(String, [Int])] = [
            ("language.embed_tokens.weight", [129_280, 1280]),
            ("language.layers.0.mlp.gate_proj.weight", [6848, 1280]),
            ("language.layers.1.mlp.switch_mlp.gate_proj.weight", [64, 896, 1280]),
            ("language.layers.1.mlp.gate.weight", [64, 1280]),
            ("projector.weight", [1280, 2048]),
            ("lm_head.weight", [129_280, 1280]),
            ("sam_model.patch_embed.proj.weight", [768, 16, 16, 3]),
            ("sam_model.neck.0.weight", [256, 1, 1, 768]),
            ("sam_model.pos_embed", [1, 64, 64, 768]),
        ]
        for (key, shape) in checks {
            guard let w = converted[key] else { throw TraceOnError.badCheckpoint("缺 \(key)") }
            precondition(w.shape == shape, "\(key) shape \(w.shape) != \(shape)")
        }
        print("✓ remap: \(converted.count) tensors, \(checks.count) shape checks")

        // 3. Optional inference dump
        if let image, let dumpDir {
            try FileManager.default.createDirectory(at: dumpDir, withIntermediateDirectories: true)
            MLX.Memory.cacheLimit = 512 * 1024 * 1024
            let model = try UnlimitedSVGModel.load(modelDir: modelDir)
            let prepared = try ImagePreprocess.prepare(at: URL(fileURLWithPath: image))
            try NPY.save(MLXArray(prepared.pixels, [2048, 2048, 3]), to: dumpDir.appendingPathComponent("pixels.npy"))
            let feats = model.encode(prepared.mlxArray())
            MLX.eval(feats)
            try NPY.save(feats, to: dumpDir.appendingPathComponent("feats.npy"))
            let logits = model.prefill(ids: ids, features: feats, caches: model.makeCaches())
            MLX.eval(logits)
            try NPY.save(logits, to: dumpDir.appendingPathComponent("logits.npy"))
            print("✓ inference: first token \(logits.argMax().item(Int32.self)), dumps in \(dumpDir.path)")
        }
        print("ALL CHECKS PASSED")
    }
}
