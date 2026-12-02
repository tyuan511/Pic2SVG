import Foundation

/// The pre-quantized and BF16 MLX packages offered by the app. A pinned revision
/// lets an interrupted download resume from either host using the same bytes.
enum ModelPackage: String, CaseIterable {
    case fourBit = "4bit"
    case eightBit = "8bit"
    case bf16 = "bf16"

    static let eightBitMinimumMemory: UInt64 = 16 * 1024 * 1024 * 1024

    static func recommended(physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) -> Self {
        physicalMemory >= eightBitMinimumMemory ? .eightBit : .fourBit
    }

    var orderedChoices: [Self] {
        switch self {
        case .fourBit: [.fourBit, .eightBit, .bf16]
        case .eightBit: [.eightBit, .fourBit, .bf16]
        case .bf16: [.bf16, .eightBit, .fourBit]
        }
    }

    var title: String {
        switch self {
        case .fourBit: "Unlimited-SVG MLX 4-bit"
        case .eightBit: "Unlimited-SVG MLX 8-bit"
        case .bf16: "Unlimited-SVG MLX BF16"
        }
    }
    var repoID: String { "Xylolabs/Unlimited-SVG-MLX-\(rawValue)" }

    private var revision: String {
        switch self {
        case .fourBit: "020c7dc41b7843b4e2b2a7c9ad3ac73e8aca1882"
        case .eightBit: "dd9f82792ed973748f6c9b54140a09fe31441460"
        case .bf16: "b0e9f7fa4ece23528b456c00d9955df452154986"
        }
    }

    var directory: URL {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return support.appendingPathComponent("Pic2SVG/models/\(repoID)/\(revision)", isDirectory: true)
    }

    static func package(for directory: URL) -> Self? {
        let target = directory.standardizedFileURL
        return allCases.first { $0.directory.standardizedFileURL == target }
    }

    struct File: Sendable {
        let name: String
        let bytes: Int64
        var sha256: String? = nil
    }

    var weightFiles: [File] {
        switch self {
        case .fourBit:
            [File(name: "model.safetensors", bytes: 2_710_778_485,
                  sha256: "2823810cf8a1e2792b894f00710ad6060b412d99bf44b04b3ea40447d0e40b0b")]
        case .eightBit:
            [File(name: "model.safetensors", bytes: 3_921_883_941,
                  sha256: "bbcd300023a640728df09cb503ed1e9ea28c1f40caaf4e2684a3bb1974956c66")]
        case .bf16:
            [
                File(name: "model-00001-of-00002.safetensors", bytes: 5_240_462_002,
                     sha256: "92fe901c3ef142bf3383fc74e3c25970e6324f52cf2a821f91c18baffcd076c9"),
                File(name: "model-00002-of-00002.safetensors", bytes: 1_431_828_399,
                     sha256: "f7fe7727fdc6590547e8b69f85a1e0b2242a24b528385973180593c9f57c8073"),
            ]
        }
    }

    var totalWeightsBytes: Int64 {
        weightFiles.reduce(0) { $0 + $1.bytes }
    }

    var files: [File] {
        let configBytes: Int64
        switch self {
        case .fourBit: configBytes = 40_648
        case .eightBit: configBytes = 33_982
        case .bf16: configBytes = 2_407
        }
        var result = [
            File(name: "config.json", bytes: configBytes),
            File(name: "tokenizer_config.json", bytes: 566),
            File(name: "special_tokens_map.json", bytes: 801),
            File(name: "tokenizer.json", bytes: 10_350_376),
        ]
        if self == .bf16 {
            result.append(File(name: "model.safetensors.index.json", bytes: 60_282))
        }
        return result + weightFiles
    }

    var isInstalled: Bool {
        files.allSatisfy { file in
            let url = directory.appendingPathComponent(file.name)
            let size = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize
            return size.map(Int64.init) == file.bytes
        }
    }

    /// Total bytes currently stored in `directory` (including partial `.part` downloads).
    var localBytes: Int64 {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
        return entries.reduce(0) { sum, url in
            let values = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
            guard values?.isRegularFile == true, let size = values?.fileSize else { return sum }
            return sum + Int64(size)
        }
    }

    var hasLocalFiles: Bool {
        FileManager.default.fileExists(atPath: directory.path)
    }

    func deleteLocalFiles() throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: directory.path) {
            try fm.removeItem(at: directory)
        }
        let repoDir = directory.deletingLastPathComponent()
        if let remaining = try? fm.contentsOfDirectory(atPath: repoDir.path), remaining.isEmpty {
            try? fm.removeItem(at: repoDir)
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
