import Foundation

/// The two pre-quantized packages offered by the app. A pinned revision lets
/// an interrupted download resume from either host using the same bytes.
enum ModelPackage: String {
    case fourBit = "4bit"
    case eightBit = "8bit"

    static let eightBitMinimumMemory: UInt64 = 16 * 1024 * 1024 * 1024

    static func recommended(physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) -> Self {
        physicalMemory >= eightBitMinimumMemory ? .eightBit : .fourBit
    }

    var orderedChoices: [Self] { [self, self == .fourBit ? .eightBit : .fourBit] }
    var bits: Int { self == .fourBit ? 4 : 8 }
    var title: String { "Unlimited-SVG MLX \(bits)-bit" }
    var repoID: String { "Xylolabs/Unlimited-SVG-MLX-\(rawValue)" }

    private var revision: String {
        switch self {
        case .fourBit: "020c7dc41b7843b4e2b2a7c9ad3ac73e8aca1882"
        case .eightBit: "dd9f82792ed973748f6c9b54140a09fe31441460"
        }
    }

    var directory: URL {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return support.appendingPathComponent("TraceOn/models/\(repoID)/\(revision)", isDirectory: true)
    }

    struct File: Sendable {
        let name: String
        let bytes: Int64
        var sha256: String? = nil
    }

    var weights: File {
        switch self {
        case .fourBit:
            File(name: "model.safetensors", bytes: 2_710_778_485,
                 sha256: "2823810cf8a1e2792b894f00710ad6060b412d99bf44b04b3ea40447d0e40b0b")
        case .eightBit:
            File(name: "model.safetensors", bytes: 3_921_883_941,
                 sha256: "bbcd300023a640728df09cb503ed1e9ea28c1f40caaf4e2684a3bb1974956c66")
        }
    }

    var files: [File] {
        [
            File(name: "config.json", bytes: self == .fourBit ? 40_648 : 33_982),
            File(name: "tokenizer_config.json", bytes: 566),
            File(name: "special_tokens_map.json", bytes: 801),
            File(name: "tokenizer.json", bytes: 10_350_376),
            weights,
        ]
    }

    var isInstalled: Bool {
        files.allSatisfy { file in
            let url = directory.appendingPathComponent(file.name)
            let size = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize
            return size.map(Int64.init) == file.bytes
        }
    }

    func downloadURL(for file: File, source: ModelSource) -> URL {
        URL(string: "https://\(source.rawValue)/\(repoID)/resolve/\(revision)/\(file.name)")!
    }
}

enum ModelSource: String, CaseIterable, Identifiable {
    case huggingFace = "huggingface.co"
    case mirror = "hf-mirror.com"

    static let defaultSource: Self = .mirror

    var id: String { rawValue }
    var title: String {
        self == .mirror
            ? L10n.s("Hugging Face 镜像（hf-mirror.com）", "Hugging Face Mirror (hf-mirror.com)")
            : L10n.s("Hugging Face 官方", "Hugging Face Official")
    }
}
