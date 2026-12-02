import Foundation
import TraceOnKit

enum ModelStore {
    static var legacyDirectory: URL {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return support.appendingPathComponent("TraceOn/models/baidu-Unlimited-SVG", isDirectory: true)
    }

    static func validate(directory: URL) -> (missing: [String], weightsBytes: Int64, fixedPrecision: Precision?) {
        func size(_ name: String) -> Int64 {
            let url = directory.appendingPathComponent(name)
            return (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? 0
        }
        let fixedPrecision = try? UnlimitedSVGModel.prequantizedPrecision(modelDir: directory)
        var missing: [String] = []
        if size("config.json") < 100 { missing.append("config.json") }
        if size("tokenizer.json") < 1_000_000 { missing.append("tokenizer.json") }
        if size("tokenizer_config.json") < (fixedPrecision == nil ? 1_000 : 100) {
            missing.append("tokenizer_config.json")
        }
        let bytes: Int64
        if let fixedPrecision {
            let package: ModelPackage
            switch fixedPrecision {
            case .int4experts: package = .fourBit
            case .int8: package = .eightBit
            case .bf16: package = .bf16
            }
            var total: Int64 = 0
            for file in package.weightFiles {
                let fileBytes = size(file.name)
                if fileBytes < file.bytes { missing.append(file.name) }
                total += fileBytes
            }
            bytes = total
        } else {
            let name = "model-00001-of-000001.safetensors"
            let primary = size(name)
            bytes = primary > 0 ? primary : size("model.safetensors")
            if bytes < 6_000_000_000 { missing.append(name) }
        }
        return (missing, bytes, fixedPrecision)
    }
}
