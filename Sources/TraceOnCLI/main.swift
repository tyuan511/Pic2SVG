// TraceOnCLI — command-line verification harness for the pure-Swift MLX kernel.
//
//   svgtrace /path/to/image.png --model <dir> [--out <dir>] [--max-tokens N] [--no-stream]

import Foundation
import MLX
import TraceOnKit

var stderr = FileHandle.standardError

func log(_ msg: String) {
    stderr.write(Data("[svgtrace] \(msg)\n".utf8))
}

func fail(_ msg: String) -> Never {
    log(msg)
    exit(1)
}

func argValue(_ arg: String, _ args: inout [String]) -> String {
    guard let v = args.first else { fail("\(arg) 需要参数") }
    args.removeFirst()
    return v
}

var args = Array(CommandLine.arguments.dropFirst())
var modelDir = URL(fileURLWithPath: "DL")
var outDir = URL(fileURLWithPath: "output")
var maxTokens = SVGModelConfig.defaultMaxTokens
var temperature: Float = 0.0
var topP: Float = 0.95
var precision = Precision.bf16
var images: [String] = []
var stream = true

while let arg = args.first {
    args.removeFirst()
    switch arg {
    case "--model": modelDir = URL(fileURLWithPath: argValue(arg, &args))
    case "--out": outDir = URL(fileURLWithPath: argValue(arg, &args))
    case "--max-tokens": maxTokens = Int(argValue(arg, &args)) ?? maxTokens
    case "--temperature": temperature = Float(argValue(arg, &args)) ?? temperature
    case "--top-p": topP = Float(argValue(arg, &args)) ?? topP
    case "--no-stream": stream = false
    case "--int8": precision = .int8
    case "--int4e": precision = .int4experts
    default: images.append(arg)
    }
}
guard !images.isEmpty else {
    fail("用法: svgtrace <image...> --model <checkpoint-dir> [--out dir] [--max-tokens N] [--temperature T] [--top-p P] [--int8] [--no-stream]")
}
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

// Cap the MLX allocator cache like the reference (--cache-mib 512).
MLX.Memory.cacheLimit = 512 * 1024 * 1024

let t0 = Date()
let model = try UnlimitedSVGModel.load(modelDir: modelDir, precision: precision) { msg in
    log(msg)
}
let tokenizer = try TraceOnTokenizer(modelDir: modelDir)
log(String(format: "模型加载完成 %.1fs", Date().timeIntervalSince(t0)))

let generator = SVGGenerator(model: model, tokenizer: tokenizer)
generator.maxTokens = maxTokens
generator.temperature = temperature
generator.topP = topP

for imagePath in images {
    let url = URL(fileURLWithPath: imagePath)
    let stem = url.deletingPathExtension().lastPathComponent
    let caseOut = outDir.appendingPathComponent(stem)
    try FileManager.default.createDirectory(at: caseOut, withIntermediateDirectories: true)

    log("开始: \(imagePath)")

    let (raw, stats) = try generator.run(imageURL: url) { event in
        switch event {
        case .started:
            break
        case .encoded(let s):
            log(String(format: "视觉编码 %.2fs", s))
        case .delta(let text, let tokens, let tps):
            if stream {
                print(text, terminator: "")
                fflush(stdout)
            } else if tokens % 512 == 0 {
                log(String(format: "%d tok · %.1f tok/s", tokens, tps))
            }
        case .finished:
            if stream { print() }
        }
    }

    let svg = SVGExtract.extract(from: raw)
    let rawURL = caseOut.appendingPathComponent("raw.txt")
    try raw.write(to: rawURL, atomically: true, encoding: .utf8)

    var summary = """
    ---
    tokens=\(stats.tokens) stop=\(stats.stopReason.rawValue)
    encode=\(String(format: "%.2fs", stats.encodeSeconds)) prefill=\(String(format: "%.2fs", stats.prefillSeconds)) \
    decode=\(String(format: "%.2fs", stats.decodeSeconds)) speed=\(String(format: "%.1f tok/s", stats.tokensPerSecond))

    """
    if let svg {
        let svgURL = caseOut.appendingPathComponent("output.svg")
        try svg.write(to: svgURL, atomically: true, encoding: .utf8)
        summary += "SVG 已保存: \(svgURL.path)"
    } else {
        summary += "未提取到完整 SVG (raw.txt 已保存)"
    }
    log(summary)
}
