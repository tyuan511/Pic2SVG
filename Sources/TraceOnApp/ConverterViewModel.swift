// ConverterViewModel.swift — owns the loaded model, runs generation off the
// main actor, and publishes streaming text + progress for the UI.

import Combine
import Foundation
import AppKit
import UniformTypeIdentifiers
import TraceOnKit

enum AppPhase: Equatable {
    case idle
    case loadingModel(String)
    case ready
    case encoding
    case decoding
    case done(GenerationStats)
    case failed(String)
}

@MainActor
final class ConverterViewModel: ObservableObject {
    @Published var phase: AppPhase = .idle
    @Published var imageURL: URL?
    @Published var imageThumbnail: NSImage?
    @Published var rawText = ""
    @Published var svgText: String?
    @Published var tokensPerSecond: Double = 0
    @Published var tokens = 0
    /// Raw text snapshot refreshed at most every 100 ms (drives the WebKit preview).
    @Published private(set) var previewText = ""
    private var lastPreviewAt = Date.distantPast
    /// Smoothes the live speed readout (raw per-step values are jittery).
    @Published var displaySpeed: Double = 0
    @Published private(set) var lastStats: GenerationStats?
    @Published var modelDirectory: URL {
        didSet { UserDefaults.standard.set(modelDirectory.path, forKey: "modelDirectory") }
    }
    @Published var modelStatus: String = ""
    @Published var modelBytes: Int64 = 0
    @Published var precision: Precision {
        didSet {
            UserDefaults.standard.set(precision.rawValue, forKey: "precision")
            if oldValue != precision {
                generator = nil            // force a reload with the new precision
                loadedFrom = nil
            }
            refreshModelStatus()
        }
    }
    @Published var showDownloader = false
    @Published var lastError: String?

    let downloader = ModelDownloader()

    private var generator: SVGGenerator?
    private var loadedFrom: URL?
    private var worker: Task<Void, Never>?

    init() {
        let saved = UserDefaults.standard.string(forKey: "modelDirectory")
        modelDirectory = saved.map { URL(fileURLWithPath: $0) } ?? ModelStore.defaultDirectory
        if let p = UserDefaults.standard.string(forKey: "precision"), let v = Precision(rawValue: p) {
            precision = v
        } else {
            precision = .int8          // 2× decode speed, ~half the memory
        }
        refreshModelStatus()
    }

    func refreshModelStatus() {
        let v = ModelStore.validate(directory: modelDirectory)
        modelBytes = v.weightsBytes
        guard v.ok else {
            modelStatus = "缺少: " + v.missing.joined(separator: ", ")
            return
        }
        let cache = UnlimitedSVGModel.int8CacheState(for: modelDirectory)
        switch precision {
        case .bf16:
            modelStatus = String(format: "BF16 · %.1f GB", Double(v.weightsBytes) / 1e9)
        case .int8:
            modelStatus = cache.exists
                ? String(format: "INT8 缓存就绪 · %.1f GB", Double(cache.bytes) / 1e9)
                : "INT8 · 首次使用需转换（约 1 分钟）"
        }
    }

    // MARK: - Image intake

    func loadImage(_ url: URL) {
        guard let image = NSImage(contentsOf: url) else {
            lastError = "无法读取图片：\(url.lastPathComponent)"
            return
        }
        imageURL = url
        imageThumbnail = image
        rawText = ""
        svgText = nil
        phase = .idle
    }

    func openWithPanel() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg, .tiff, .bmp, .gif, .webP, .heic]
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        loadImage(url)
    }

    func pasteFromClipboard() {
        if !paste(NSPasteboard.general) {
            lastError = "剪贴板里没有图片"
        }
    }

    func loadImageData(_ data: Data) {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("traceon-\(UUID().uuidString.prefix(8)).png")
        do {
            try data.write(to: tmp)
            loadImage(tmp)
        } catch {
            lastError = "无法保存拖入的图片: \(error.localizedDescription)"
        }
    }

    func paste(_ pb: NSPasteboard) -> Bool {
        if let url = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true])?.first as? URL,
           url.pathExtension.lowercased() != "svg", NSImage(contentsOf: url) != nil {
            loadImage(url)
            return true
        }
        if let image = pb.readObjects(forClasses: [NSImage.self], options: nil)?.first as? NSImage,
           let tiff = image.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
           let png = rep.representation(using: .png, properties: [:]) {
            loadImageData(png)
            return true
        }
        return false
    }

    // MARK: - Generation

    var canConvert: Bool {
        imageURL != nil && !(phase == .decoding || phase == .encoding || isloadingPhase)
    }

    private var isloadingPhase: Bool {
        if case .loadingModel = phase { return true }
        return false
    }

    var isBusy: Bool {
        if case .decoding = phase { return true }
        if case .encoding = phase { return true }
        return false
    }

    func convert() {
        guard let url = imageURL else { return }
        worker?.cancel()
        rawText = ""
        svgText = nil
        tokensPerSecond = 0
        displaySpeed = 0
        tokens = 0
        previewText = ""
        lastStats = nil
        lastError = nil

        worker = Task { [weak self] in
            guard let self else { return }
            do {
                let gen = try await self.ensureGenerator()
                guard !Task.isCancelled else { return }
                self.phase = .encoding
                let stream = AsyncStream<StreamEvent> { continuation in
                    Task.detached(priority: .userInitiated) {
                        do {
                            _ = try gen.run(imageURL: url) { event in
                                switch event {
                                case .encoded:
                                    continuation.yield(.encoded)
                                case .delta(let text, let n, let tps):
                                    continuation.yield(.delta(text, n, tps))
                                case .finished(_, let stats):
                                    continuation.yield(.finished(stats))
                                case .started:
                                    break
                                }
                            }
                        } catch {
                            continuation.yield(.failed(error.localizedDescription))
                        }
                        continuation.finish()
                    }
                }
                for await event in stream {
                    switch event {
                    case .encoded:
                        self.phase = .decoding
                    case .delta(let text, let n, let tps):
                        self.rawText += text
                        self.tokens = n
                        if Date().timeIntervalSince(self.lastPreviewAt) > 0.1 {
                            self.lastPreviewAt = Date()
                            self.previewText = self.rawText
                        }
                        self.tokensPerSecond = tps
                        self.displaySpeed = self.displaySpeed * 0.85 + tps * 0.15
                    case .finished(let stats):
                        self.previewText = self.rawText
                        if let svg = SVGExtract.extract(from: self.rawText) {
                            self.svgText = svg
                            self.lastStats = stats
                            self.phase = .done(stats)
                            self.refreshModelStatus()      // INT8 cache may have just been written
                            self.debugDump(svg, stats: stats)
                        } else {
                            self.phase = .failed("模型输出了 \(self.rawText.count) 字符但未闭合 SVG。图表类图片效果最好，可重试一次。")
                        }
                    case .failed(let message):
                        self.phase = .failed(message)
                    }
                }
            } catch {
                self.phase = .failed(error.localizedDescription)
            }
        }
    }

    enum StreamEvent {
        case encoded
        case delta(String, Int, Double)
        case finished(GenerationStats)
        case failed(String)
    }

    /// What the preview should render right now: the finished SVG, or the
    /// partial document while tokens stream in.
    var previewSVG: String? {
        if let svg = svgText { return svg }
        if isBusy, !previewText.isEmpty { return SVGExtract.partialPreview(from: previewText) }
        return nil
    }

    /// Rough progress for the decode phase (most diagrams close within ~1.5k tokens).
    var decodeProgress: Double? {
        guard case .decoding = phase else { return nil }
        return min(1, Double(tokens) / 1500)
    }

    /// Test hook: `TRACEON_DEBUG_OUT=<path>` writes the result SVG there.
    private func debugDump(_ svg: String, stats: GenerationStats) {
        guard let path = ProcessInfo.processInfo.environment["TRACEON_DEBUG_OUT"] else { return }
        try? svg.write(toFile: path, atomically: true, encoding: .utf8)
        let meta = String(format: "tokens=%d tps=%.1f encode=%.2f prefill=%.2f decode=%.2f stop=%@",
                          stats.tokens, stats.tokensPerSecond, stats.encodeSeconds, stats.prefillSeconds,
                          stats.decodeSeconds, stats.stopReason.rawValue)
        try? meta.write(toFile: path + ".txt", atomically: true, encoding: .utf8)
    }

    func stop() {
        generator?.stopRequested = true
    }

    /// Loads the model on first use and keeps it resident.
    private func ensureGenerator() async throws -> SVGGenerator {
        if let g = generator, loadedFrom == modelDirectory {
            g.reset()
            return g
        }
        generator = nil
        loadedFrom = nil
        phase = .loadingModel("读取权重…")
        let dir = modelDirectory
        let prec = precision
        let gen = try await Task.detached(priority: .userInitiated) { () -> SVGGenerator in
            MLX.GPU.set(cacheLimit: 512 * 1024 * 1024)
            let model = try UnlimitedSVGModel.load(modelDir: dir, precision: prec) { _ in }
            let tok = try TraceOnTokenizer(modelDir: dir)
            return SVGGenerator(model: model, tokenizer: tok)
        }.value
        generator = gen
        loadedFrom = dir
        return gen
    }

    // MARK: - Export

    func saveSVG(to url: URL) throws {
        guard let svg = svgText else { return }
        try svg.write(to: url, atomically: true, encoding: .utf8)
    }

    func copySVG() {
        guard let svg = svgText else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(svg, forType: .string)
    }
}

import MLX
