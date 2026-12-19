// ConverterViewModel.swift — Central state coordinator for MLX inference,
// SVG DOM editing, persistent history, canvas controls, and export.

import AppKit
import Combine
import Foundation
import MLX
import Pic2SVGKit
import UniformTypeIdentifiers

enum AppPhase: Equatable {
    case idle
    case loadingModel(String)
    case ready
    case encoding
    case decoding
    case done(GenerationStats)
    case failed(String)
}

enum InspectorTab: String, CaseIterable, Identifiable {
    case layers
    case inspector
    case palette

    var id: String { rawValue }

    var title: String {
        switch self {
        case .layers: return L10n.s("图层", "Layers")
        case .inspector: return L10n.s("属性", "Inspect")
        case .palette: return L10n.s("配色", "Palette")
        }
    }
}

@MainActor
final class ConverterViewModel: ObservableObject {
    // Sub-stores
    let svgDoc = SVGDocumentModel()
    let history = HistoryStore()
    let canvasController = SVGCanvasController()
    let downloader = ModelDownloader()
    let updater = UpdateManager()

    // Document & workspace state
    @Published var phase: AppPhase = .idle
    @Published var currentRecordID: UUID?
    @Published var documentTitle: String = L10n.s("未命名", "Untitled")
    @Published var imageURL: URL?
    @Published var imageThumbnail: NSImage?
    @Published var sourceImageDataURL: String?

    @Published var canvasMode: CanvasMode = .svg
    @Published var compareStyle: CompareStyle = .split
    @Published var overlayOpacity: Double = 0.65
    @Published var canvasBackground: CanvasBackground = .checkerboard
    @Published var showHistory: Bool = false
    @Published var showLayers: Bool = true
    @Published var inspectorTab: InspectorTab = .layers
    @Published var focusTextRequestID: Int = 0

    // Generation state
    @Published var rawText = ""
    @Published var svgText: String?
    @Published var tokensPerSecond: Double = 0
    @Published var tokens = 0
    @Published private(set) var previewText = ""
    @Published var displaySpeed: Double = 0
    @Published private(set) var lastStats: GenerationStats?

    // Model state
    @Published var modelDirectory: URL {
        didSet {
            guard oldValue != modelDirectory else { return }
            UserDefaults.standard.set(modelDirectory.path, forKey: "modelDirectory")
            invalidateGenerator()
            refreshModelStatus()
        }
    }
    @Published private(set) var modelStatus = ""
    @Published private(set) var isLegacyModel = false
    @Published var legacyPrecision: Precision {
        didSet {
            guard oldValue != legacyPrecision else { return }
            UserDefaults.standard.set(legacyPrecision.rawValue, forKey: "precision")
            invalidateGenerator()
            refreshModelStatus()
        }
    }
    let recommendedModel = ModelPackage.recommended()
    @Published var showDownloader = false
    @Published var lastError: String?

    private var lastPreviewAt = Date.distantPast
    private var previewer = SVGExtract.PartialPreviewer()
    @Published private(set) var cachedPreviewSVG = ""
    private var generator: SVGGenerator?
    private var loadedFrom: URL?
    private var loadedPrecision: Precision?
    private var worker: Task<Void, Never>?
    private var saveDebounceTask: Task<Void, Never>?
    private var cancellables: Set<AnyCancellable> = []

    private func invalidateGenerator() {
        generator?.stopRequested = true
        generator = nil
        loadedFrom = nil
        loadedPrecision = nil
    }

    init() {
        let saved = UserDefaults.standard.string(forKey: "modelDirectory")
        let legacy = ModelStore.legacyDirectory
        let recommended = recommendedModel.directory
        let savedPrecision = UserDefaults.standard.string(forKey: "precision")
        legacyPrecision = savedPrecision.flatMap(Precision.init(rawValue:))
            ?? (recommendedModel == .fourBit ? .int4experts : .int8)
        if let saved {
            modelDirectory = URL(fileURLWithPath: saved, isDirectory: true)
        } else if let installed = recommendedModel.orderedChoices.first(where: {
            ModelStore.validate(directory: $0.directory).missing.isEmpty
        }) {
            modelDirectory = installed.directory
        } else if ModelStore.validate(directory: legacy).missing.isEmpty {
            modelDirectory = legacy
        } else {
            modelDirectory = recommended
        }
        refreshModelStatus()

        svgDoc.onDocumentEdited = { [weak self] in
            guard let self else { return }
            self.scheduleHistorySave()
        }

        updater.startDailyCheckLoop()

        L10n.shared.$preference
            .dropFirst()
            .sink { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if self.documentTitle == "未命名" || self.documentTitle == "Untitled" {
                        self.documentTitle = L10n.s("未命名", "Untitled")
                    } else if self.documentTitle == "剪贴板 SVG" || self.documentTitle == "Clipboard SVG" {
                        self.documentTitle = L10n.s("剪贴板 SVG", "Clipboard SVG")
                    }
                    self.refreshModelStatus()
                    self.objectWillChange.send()
                }
            }
            .store(in: &cancellables)
    }

    // MARK: - Computed properties for canvas

    var hasAnyDocument: Bool {
        imageThumbnail != nil || !svgDoc.isEmpty || isBusy
    }

    var activeCanvasSVG: String {
        if isBusy {
            return cachedPreviewSVG
        }
        return svgDoc.instrumentedSVG
    }

    var activeCanvasWidth: Double {
        if !svgDoc.isEmpty { return svgDoc.canvasWidth }
        if let img = imageThumbnail, img.size.width > 0 { return Double(img.size.width) }
        return 1024
    }

    var activeCanvasHeight: Double {
        if !svgDoc.isEmpty { return svgDoc.canvasHeight }
        if let img = imageThumbnail, img.size.height > 0 { return Double(img.size.height) }
        return 1024
    }

    var canConvert: Bool {
        imageURL != nil && !isBusy
    }

    var isLoadingPhase: Bool {
        if case .loadingModel = phase { return true }
        return false
    }

    var isBusy: Bool {
        if case .loadingModel = phase { return true }
        if case .decoding = phase { return true }
        if case .encoding = phase { return true }
        return false
    }

    var decodeProgress: Double? {
        guard case .decoding = phase else { return nil }
        return min(1, Double(tokens) / 1500)
    }

    // MARK: - Model status

    var selectedModelTitle: String {
        if let package = ModelPackage.package(for: modelDirectory) {
            return package == recommendedModel
                ? L10n.s("\(package.title)（本机推荐）", "\(package.title) (Recommended)")
                : package.title
        }
        if modelDirectory.standardizedFileURL == ModelStore.legacyDirectory.standardizedFileURL {
            return "baidu/Unlimited-SVG"
        }
        return modelDirectory.lastPathComponent
    }

    func refreshModelStatus() {
        let info = ModelStore.validate(directory: modelDirectory)
        isLegacyModel = info.missing.isEmpty && info.fixedPrecision == nil
        if !info.missing.isEmpty {
            modelStatus = modelDirectory == recommendedModel.directory
                ? L10n.s("模型未下载", "Model missing")
                : L10n.s("缺少 ", "Missing ") + info.missing.joined(separator: L10n.s("、", ", "))
        } else if let fixed = info.fixedPrecision {
            switch fixed {
            case .int4experts: modelStatus = "MLX 4-bit"
            case .int8: modelStatus = "MLX 8-bit"
            case .bf16: modelStatus = "MLX BF16"
            }
        } else if legacyPrecision == .bf16 {
            modelStatus = "BF16"
        } else {
            let cache = UnlimitedSVGModel.cacheState(for: modelDirectory, precision: legacyPrecision)
            let name = legacyPrecision == .int4experts ? "INT4" : "INT8"
            modelStatus = cache.exists ? L10n.s("\(name) 就绪", "\(name) Ready") : L10n.s("\(name) 待转换", "\(name) Pending")
        }
    }

    func handleModelDeleted(at directory: URL) {
        let target = directory.standardizedFileURL
        if loadedFrom?.standardizedFileURL == target || modelDirectory.standardizedFileURL == target {
            invalidateGenerator()
        }
        refreshModelStatus()
    }

    // MARK: - File & History Loading

    func loadFile(_ url: URL, autoConvert: Bool = false) {
        if url.pathExtension.lowercased() == "svg" {
            loadSVGFile(url)
        } else {
            loadImage(url)
            if autoConvert {
                convert()
            }
        }
    }

    func loadSVGFile(_ url: URL) {
        guard let raw = try? String(contentsOf: url, encoding: .utf8) else {
            lastError = L10n.s("无法读取 SVG 文件：\(url.lastPathComponent)", "Unable to read SVG file: \(url.lastPathComponent)")
            return
        }
        let extracted = SVGExtract.extract(from: raw) ?? raw
        guard svgDoc.load(svgString: extracted, resetHistory: true) else {
            lastError = L10n.s("文件不是有效的 SVG 文档：\(url.lastPathComponent)", "Not a valid SVG document: \(url.lastPathComponent)")
            return
        }
        imageURL = nil
        imageThumbnail = nil
        sourceImageDataURL = nil
        rawText = extracted
        svgText = svgDoc.cleanSVG
        documentTitle = url.deletingPathExtension().lastPathComponent
        lastStats = nil
        phase = .ready
        canvasMode = .svg

        let rec = history.saveNew(
            title: documentTitle,
            sourceImageURL: nil,
            svg: svgDoc.cleanSVG,
            tokens: 0,
            tokensPerSecond: 0,
            elementCount: svgDoc.elementCount,
            viewBox: svgDoc.viewBox
        )
        currentRecordID = rec.id
    }

    func loadImage(_ url: URL) {
        guard let image = NSImage(contentsOf: url) else {
            lastError = L10n.s("无法读取图片：\(url.lastPathComponent)", "Unable to read image: \(url.lastPathComponent)")
            return
        }
        imageURL = url
        imageThumbnail = image
        sourceImageDataURL = Self.makeDataURL(from: url, fallbackImage: image)
        documentTitle = url.deletingPathExtension().lastPathComponent
        currentRecordID = nil
        rawText = ""
        svgText = nil
        svgDoc.clear()
        lastStats = nil
        phase = .idle
        canvasMode = .source
    }

    func openHistoryRecord(_ record: HistoryRecord) {
        guard !isBusy else { return }
        guard let svg = history.loadSVG(for: record) else {
            lastError = L10n.s("无法读取历史记录的 SVG 文件", "Unable to load SVG file from history")
            return
        }
        _ = svgDoc.load(svgString: svg, resetHistory: true)
        currentRecordID = record.id
        documentTitle = record.title
        svgText = svgDoc.cleanSVG
        rawText = svg
        lastStats = nil
        phase = .ready

        if let imgURL = history.imageURL(for: record), let img = NSImage(contentsOf: imgURL) {
            imageURL = imgURL
            imageThumbnail = img
            sourceImageDataURL = Self.makeDataURL(from: imgURL, fallbackImage: img)
        } else {
            imageURL = nil
            imageThumbnail = nil
            sourceImageDataURL = nil
        }

        if canvasMode == .source && imageThumbnail == nil {
            canvasMode = .svg
        } else if canvasMode == .compare && imageThumbnail == nil {
            canvasMode = .svg
        } else if canvasMode == .source {
            canvasMode = .svg
        }
    }

    func closeDocument() {
        guard !isBusy else { return }
        imageURL = nil
        imageThumbnail = nil
        sourceImageDataURL = nil
        currentRecordID = nil
        documentTitle = L10n.s("未命名", "Untitled")
        rawText = ""
        svgText = nil
        previewText = ""
        tokens = 0
        tokensPerSecond = 0
        displaySpeed = 0
        lastStats = nil
        lastError = nil
        svgDoc.clear()
        phase = .idle
        canvasMode = .svg
    }

    func openWithPanel() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg, .tiff, .bmp, .gif, .webP, .heic, .svg]
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        loadFile(url)
    }

    func pasteFromClipboard() {
        if !paste(NSPasteboard.general) {
            lastError = L10n.s("剪贴板里没有图片或 SVG 代码", "Clipboard does not contain an image or SVG code")
        }
    }

    func loadImageData(_ data: Data) {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("pic2svg-\(UUID().uuidString.prefix(8)).png")
        do {
            try data.write(to: tmp)
            loadImage(tmp)
        } catch {
            lastError = L10n.s("无法保存拖入的图片: \(error.localizedDescription)", "Failed to save dropped image: \(error.localizedDescription)")
        }
    }

    func paste(_ pb: NSPasteboard) -> Bool {
        if let url = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true])?.first as? URL {
            if url.pathExtension.lowercased() == "svg" {
                loadSVGFile(url)
                return true
            }
            if NSImage(contentsOf: url) != nil {
                loadImage(url)
                return true
            }
        }
        if let str = pb.string(forType: .string),
           let extracted = SVGExtract.extract(from: str) {
            if svgDoc.load(svgString: extracted, resetHistory: true) {
                imageURL = nil
                imageThumbnail = nil
                sourceImageDataURL = nil
                documentTitle = L10n.s("剪贴板 SVG", "Clipboard SVG")
                svgText = svgDoc.cleanSVG
                rawText = extracted
                phase = .ready
                canvasMode = .svg
                let rec = history.saveNew(
                    title: documentTitle,
                    sourceImageURL: nil,
                    svg: svgDoc.cleanSVG,
                    tokens: 0,
                    tokensPerSecond: 0,
                    elementCount: svgDoc.elementCount,
                    viewBox: svgDoc.viewBox
                )
                currentRecordID = rec.id
                return true
            }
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

    func convert() {
        guard canConvert, let url = imageURL else { return }
        let info = ModelStore.validate(directory: modelDirectory)
        if !info.missing.isEmpty {
            showDownloader = true
            return
        }
        let previousWorker = worker
        generator?.stopRequested = true
        previousWorker?.cancel()
        rawText = ""
        svgText = nil
        svgDoc.clear()
        tokensPerSecond = 0
        displaySpeed = 0
        tokens = 0
        previewText = ""
        cachedPreviewSVG = ""
        previewer.reset()
        lastPreviewAt = .distantPast
        lastStats = nil
        lastError = nil
        canvasMode = .svg
        if generator != nil && loadedFrom == modelDirectory && loadedPrecision == legacyPrecision {
            phase = .encoding
        } else {
            phase = .loadingModel(L10n.s("正在加载模型权重…", "Loading model weights…"))
        }

        let runTask = Task { [weak self] in
            // Wait for any previous generation task to exit cleanly before touching
            // shared generator / KVCache buffers.
            await previousWorker?.value
            guard let self, !Task.isCancelled else { return }
            do {
                let gen = try await self.ensureGenerator()
                guard !Task.isCancelled else { return }
                self.phase = .encoding
                let stream = AsyncStream<StreamEvent> { continuation in
                    let producer = Task.detached(priority: .userInitiated) {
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
                    continuation.onTermination = { _ in
                        gen.stopRequested = true
                        producer.cancel()
                    }
                }
                var bufferedRaw = ""
                for await event in stream {
                    switch event {
                    case .encoded:
                        self.phase = .decoding
                    case .delta(let text, let n, let tps):
                        bufferedRaw += text
                        let now = Date()
                        let interval: TimeInterval = n < 500 ? 0.10 : (n < 2000 ? 0.25 : 0.50)
                        if now.timeIntervalSince(self.lastPreviewAt) > interval {
                            self.lastPreviewAt = now
                            self.tokens = n
                            self.tokensPerSecond = tps
                            self.displaySpeed = self.displaySpeed * 0.85 + tps * 0.15
                            self.rawText = bufferedRaw
                            self.previewText = bufferedRaw
                            if let preview = self.previewer.update(raw: bufferedRaw) {
                                self.cachedPreviewSVG = preview
                            }
                        }
                    case .finished(let stats):
                        self.rawText = bufferedRaw
                        self.tokens = stats.tokens
                        self.tokensPerSecond = stats.tokensPerSecond
                        self.displaySpeed = stats.tokensPerSecond
                        self.previewText = bufferedRaw
                        if stats.stopReason == .cancelled {
                            self.cachedPreviewSVG = ""
                            self.previewer.reset()
                            self.phase = .idle
                            continue
                        }
                        if let svg = SVGExtract.extract(from: self.rawText) {
                            _ = self.svgDoc.load(svgString: svg, resetHistory: true)
                            let clean = self.svgDoc.cleanSVG.isEmpty ? svg : self.svgDoc.cleanSVG
                            self.svgText = clean
                            self.lastStats = stats
                            self.phase = .done(stats)
                            self.refreshModelStatus()
                            self.debugDump(clean, stats: stats)

                            let rec = self.history.saveNew(
                                title: self.documentTitle,
                                sourceImageURL: url,
                                svg: clean,
                                tokens: stats.tokens,
                                tokensPerSecond: stats.tokensPerSecond,
                                elementCount: self.svgDoc.elementCount,
                                viewBox: self.svgDoc.viewBox
                            )
                            self.currentRecordID = rec.id
                        } else {
                            let message = L10n.s(
                                "模型输出了 \(self.rawText.count) 字符但未闭合 SVG。图表类图片效果最好，可重试一次。",
                                "Model produced \(self.rawText.count) characters without closing </svg>. Diagrams and charts work best; try again."
                            )
                            self.phase = .failed(message)
                            self.lastError = message
                        }
                    case .failed(let message):
                        self.phase = .failed(message)
                        self.lastError = message
                    }
                }
            } catch {
                self.phase = .failed(error.localizedDescription)
                self.lastError = error.localizedDescription
            }
        }
        worker = runTask
    }

    enum StreamEvent {
        case encoded
        case delta(String, Int, Double)
        case finished(GenerationStats)
        case failed(String)
    }

    func stop() {
        generator?.stopRequested = true
        worker?.cancel()
    }

    private func scheduleHistorySave() {
        guard let recordID = currentRecordID else { return }
        saveDebounceTask?.cancel()
        saveDebounceTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 400_000_000)
            guard !Task.isCancelled, let self else { return }
            let cleanXML = self.svgDoc.cleanSVG
            self.svgText = cleanXML
            self.history.updateSVG(
                id: recordID,
                svg: cleanXML,
                elementCount: self.svgDoc.elementCount,
                viewBox: self.svgDoc.viewBox
            )
        }
    }

    private func debugDump(_ svg: String, stats: GenerationStats) {
        guard let path = ProcessInfo.processInfo.environment["PIC2SVG_DEBUG_OUT"] else { return }
        try? svg.write(toFile: path, atomically: true, encoding: .utf8)
        let meta = String(format: "tokens=%d tps=%.1f encode=%.2f prefill=%.2f decode=%.2f stop=%@",
                          stats.tokens, stats.tokensPerSecond, stats.encodeSeconds, stats.prefillSeconds,
                          stats.decodeSeconds, stats.stopReason.rawValue)
        try? meta.write(toFile: path + ".txt", atomically: true, encoding: .utf8)
    }

    private func ensureGenerator() async throws -> SVGGenerator {
        let prec = legacyPrecision
        if let g = generator, loadedFrom == modelDirectory, loadedPrecision == prec {
            g.reset()
            return g
        }
        invalidateGenerator()
        phase = .loadingModel(L10n.s("正在加载模型权重…", "Loading model weights…"))
        let dir = modelDirectory
        let gen = try await Task.detached(priority: .userInitiated) { [weak self] () -> SVGGenerator in
            MLX.Memory.cacheLimit = 512 * 1024 * 1024
            let model = try UnlimitedSVGModel.load(modelDir: dir, precision: prec) { message in
                Task { @MainActor [weak self] in
                    guard let self, case .loadingModel = self.phase else { return }
                    self.phase = .loadingModel(message)
                }
            }
            let tok = try Pic2SVGTokenizer(modelDir: dir)
            return SVGGenerator(model: model, tokenizer: tok)
        }.value
        generator = gen
        loadedFrom = dir
        loadedPrecision = prec
        return gen
    }

    // MARK: - Export

    func saveSVG(to url: URL) throws {
        let content = svgDoc.isEmpty ? svgText : svgDoc.cleanSVG
        guard let svg = content, !svg.isEmpty else { return }
        try svg.write(to: url, atomically: true, encoding: .utf8)
    }

    func saveSVGWithPanel() {
        let content = svgDoc.isEmpty ? svgText : svgDoc.cleanSVG
        guard let content, !content.isEmpty else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.svg]
        panel.nameFieldStringValue = "\(documentTitle).svg"
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try content.write(to: url, atomically: true, encoding: .utf8)
            } catch {
                lastError = error.localizedDescription
            }
        }
    }

    func copySVG() {
        let content = svgDoc.isEmpty ? svgText : svgDoc.cleanSVG
        guard let svg = content, !svg.isEmpty else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(svg, forType: .string)
    }

    func exportPNGWithPanel(scale: Double) async {
        guard !svgDoc.isEmpty else { return }
        guard let pngData = await canvasController.exportPNG(
            cleanSVG: svgDoc.cleanSVG,
            width: svgDoc.canvasWidth,
            height: svgDoc.canvasHeight,
            scale: scale
        ) else {
            lastError = L10n.s("导出 PNG 失败，请先切换到矢量视图后再试。", "Failed to export PNG. Switch to Result view and try again.")
            return
        }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        let suffix = scale > 1 ? "@\(Int(scale))x" : ""
        panel.nameFieldStringValue = "\(documentTitle)\(suffix).png"
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try pngData.write(to: url)
            } catch {
                lastError = error.localizedDescription
            }
        }
    }

    // MARK: - Helpers

    private static func makeDataURL(from url: URL, fallbackImage: NSImage) -> String? {
        if let data = try? Data(contentsOf: url), data.count < 8_000_000 {
            let ext = url.pathExtension.lowercased()
            let mime: String
            switch ext {
            case "jpg", "jpeg": mime = "image/jpeg"
            case "webp": mime = "image/webp"
            case "gif": mime = "image/gif"
            default: mime = "image/png"
            }
            if ext == "png" || ext == "jpg" || ext == "jpeg" || ext == "webp" || ext == "gif" {
                return "data:\(mime);base64,\(data.base64EncodedString())"
            }
        }
        if let tiff = fallbackImage.tiffRepresentation,
           let rep = NSBitmapImageRep(data: tiff),
           let png = rep.representation(using: .png, properties: [:]) {
            return "data:image/png;base64,\(png.base64EncodedString())"
        }
        return nil
    }
}
