// HistoryStore.swift — Persistent conversion & edit history stored under
// ~/Library/Application Support/TraceOn/History, with headless WebKit SVG
// thumbnail rendering cached as PNG on disk.

import AppKit
import Foundation
import WebKit

struct HistoryRecord: Identifiable, Codable, Equatable {
    let id: UUID
    var title: String
    let createdAt: Date
    var updatedAt: Date
    var imageFilename: String?
    var svgFilename: String
    var tokens: Int
    var tokensPerSecond: Double
    var elementCount: Int
    var viewBox: String?
    var isPinned: Bool
}

@MainActor
final class HistoryStore: ObservableObject {
    @Published private(set) var records: [HistoryRecord] = []
    @Published private(set) var thumbnailVersion: Int = 0

    let directory: URL
    private let indexURL: URL
    private var thumbnailCache: [UUID: NSImage] = [:]
    private let thumbRenderer = SVGThumbnailRenderer()

    init() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        directory = appSupport.appendingPathComponent("TraceOn/History", isDirectory: true)
        indexURL = directory.appendingPathComponent("index.json")
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        loadIndex()
        backfillMissingThumbnails()
    }

    var sortedRecords: [HistoryRecord] {
        records.sorted { lhs, rhs in
            if lhs.isPinned != rhs.isPinned { return lhs.isPinned }
            return lhs.updatedAt > rhs.updatedAt
        }
    }

    func imageURL(for record: HistoryRecord) -> URL? {
        guard let name = record.imageFilename else { return nil }
        let url = directory.appendingPathComponent(name)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    func svgURL(for record: HistoryRecord) -> URL {
        directory.appendingPathComponent(record.svgFilename)
    }

    func thumbURL(for recordID: UUID) -> URL {
        directory.appendingPathComponent("\(recordID.uuidString).thumb.png")
    }

    func loadSVG(for record: HistoryRecord) -> String? {
        try? String(contentsOf: svgURL(for: record), encoding: .utf8)
    }

    /// Returns the rendered SVG thumbnail if available, falling back to the
    /// original raster image while the SVG thumbnail finishes rendering.
    func thumbnail(for record: HistoryRecord) -> NSImage? {
        _ = thumbnailVersion
        if let cached = thumbnailCache[record.id] { return cached }
        let tURL = thumbURL(for: record.id)
        if FileManager.default.fileExists(atPath: tURL.path),
           let img = NSImage(contentsOf: tURL) {
            thumbnailCache[record.id] = img
            return img
        }
        if let imgURL = imageURL(for: record), let img = NSImage(contentsOf: imgURL) {
            return img
        }
        return nil
    }

    @discardableResult
    func saveNew(
        title: String,
        sourceImageURL: URL?,
        svg: String,
        tokens: Int,
        tokensPerSecond: Double,
        elementCount: Int,
        viewBox: String?
    ) -> HistoryRecord {
        let id = UUID()
        let svgFilename = "\(id.uuidString).svg"
        try? svg.write(to: directory.appendingPathComponent(svgFilename), atomically: true, encoding: .utf8)

        var imageFilename: String?
        if let src = sourceImageURL {
            let ext = src.pathExtension.isEmpty ? "png" : src.pathExtension.lowercased()
            let dstName = "\(id.uuidString).\(ext)"
            let dstURL = directory.appendingPathComponent(dstName)
            if (try? FileManager.default.copyItem(at: src, to: dstURL)) != nil {
                imageFilename = dstName
            } else if let data = try? Data(contentsOf: src) {
                try? data.write(to: dstURL)
                imageFilename = dstName
            }
        }

        let now = Date()
        let record = HistoryRecord(
            id: id,
            title: title,
            createdAt: now,
            updatedAt: now,
            imageFilename: imageFilename,
            svgFilename: svgFilename,
            tokens: tokens,
            tokensPerSecond: tokensPerSecond,
            elementCount: elementCount,
            viewBox: viewBox,
            isPinned: false
        )
        records.insert(record, at: 0)
        saveIndex()
        renderThumbnailAsync(id: id, svg: svg)
        return record
    }

    func updateSVG(id: UUID, svg: String, elementCount: Int, viewBox: String?) {
        guard let idx = records.firstIndex(where: { $0.id == id }) else { return }
        let url = svgURL(for: records[idx])
        try? svg.write(to: url, atomically: true, encoding: .utf8)
        records[idx].updatedAt = Date()
        records[idx].elementCount = elementCount
        records[idx].viewBox = viewBox
        saveIndex()
        renderThumbnailAsync(id: id, svg: svg)
    }

    func rename(id: UUID, title: String) {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let idx = records.firstIndex(where: { $0.id == id }) else { return }
        records[idx].title = trimmed
        records[idx].updatedAt = Date()
        saveIndex()
    }

    func togglePin(id: UUID) {
        guard let idx = records.firstIndex(where: { $0.id == id }) else { return }
        records[idx].isPinned.toggle()
        saveIndex()
    }

    func delete(id: UUID) {
        guard let idx = records.firstIndex(where: { $0.id == id }) else { return }
        let rec = records.remove(at: idx)
        thumbnailCache.removeValue(forKey: id)
        try? FileManager.default.removeItem(at: svgURL(for: rec))
        try? FileManager.default.removeItem(at: thumbURL(for: id))
        if let img = imageURL(for: rec) {
            try? FileManager.default.removeItem(at: img)
        }
        saveIndex()
    }

    func clearUnpinned() {
        let toDelete = records.filter { !$0.isPinned }
        for rec in toDelete {
            thumbnailCache.removeValue(forKey: rec.id)
            try? FileManager.default.removeItem(at: svgURL(for: rec))
            try? FileManager.default.removeItem(at: thumbURL(for: rec.id))
            if let img = imageURL(for: rec) {
                try? FileManager.default.removeItem(at: img)
            }
        }
        records.removeAll { !$0.isPinned }
        saveIndex()
    }

    // MARK: - Thumbnail generation

    private func backfillMissingThumbnails() {
        let missing = records.filter { !FileManager.default.fileExists(atPath: thumbURL(for: $0.id).path) }
        guard !missing.isEmpty else { return }
        Task { [weak self] in
            guard let self else { return }
            for rec in missing {
                if let svg = self.loadSVG(for: rec) {
                    await self.renderAndStoreThumbnail(id: rec.id, svg: svg)
                }
            }
        }
    }

    private func renderThumbnailAsync(id: UUID, svg: String) {
        Task { [weak self] in
            await self?.renderAndStoreThumbnail(id: id, svg: svg)
        }
    }

    private func renderAndStoreThumbnail(id: UUID, svg: String) async {
        guard let pngData = await thumbRenderer.render(svg: svg, width: 320, height: 204),
              let image = NSImage(data: pngData) else { return }
        try? pngData.write(to: thumbURL(for: id), options: .atomic)
        thumbnailCache[id] = image
        thumbnailVersion &+= 1
    }

    // MARK: - Persistence

    private func loadIndex() {
        guard let data = try? Data(contentsOf: indexURL) else { return }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        if let decoded = try? decoder.decode([HistoryRecord].self, from: data) {
            records = decoded.filter { FileManager.default.fileExists(atPath: svgURL(for: $0).path) }
        }
    }

    private func saveIndex() {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        if let data = try? encoder.encode(records) {
            try? data.write(to: indexURL, options: .atomic)
        }
    }
}

// MARK: - Headless WebKit SVG Thumbnail Renderer

@MainActor
private final class SVGThumbnailRenderer: NSObject, WKNavigationDelegate {
    private var webView: WKWebView?
    private var isReady = false
    private var readyWaiters: [CheckedContinuation<Void, Never>] = []

    private func ensureReady() async {
        if isReady { return }
        if webView == nil {
            let wv = WKWebView(frame: CGRect(x: 0, y: 0, width: 320, height: 220))
            wv.navigationDelegate = self
            webView = wv
            wv.loadHTMLString("<!DOCTYPE html><html><head><meta charset='utf-8'></head><body></body></html>", baseURL: nil)
        }
        await withCheckedContinuation { cont in
            if isReady {
                cont.resume()
            } else {
                readyWaiters.append(cont)
            }
        }
    }

    nonisolated func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        Task { @MainActor in
            self.isReady = true
            let waiters = self.readyWaiters
            self.readyWaiters.removeAll()
            waiters.forEach { $0.resume() }
        }
    }

    func render(svg: String, width: Int, height: Int) async -> Data? {
        await ensureReady()
        guard let wv = webView else { return nil }

        // Ensure xmlns is present so Image+Blob parses standalone SVG reliably
        var normalized = svg
        if !normalized.contains("xmlns=") {
            normalized = normalized.replacingOccurrences(
                of: "<svg",
                with: "<svg xmlns=\"http://www.w3.org/2000/svg\"",
                options: [],
                range: normalized.range(of: "<svg")
            )
        }

        let js = """
        return await new Promise((resolve) => {
          try {
            const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
            const url = URL.createObjectURL(blob);
            const img = new Image();
            img.onload = () => {
              const canvas = document.createElement('canvas');
              canvas.width = w;
              canvas.height = h;
              const ctx = canvas.getContext('2d');
              const iw = img.naturalWidth || 1024;
              const ih = img.naturalHeight || 1024;
              const pad = 10;
              const scale = Math.min((w - pad * 2) / iw, (h - pad * 2) / ih);
              const dw = iw * scale;
              const dh = ih * scale;
              ctx.drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
              URL.revokeObjectURL(url);
              resolve(canvas.toDataURL('image/png'));
            };
            img.onerror = () => { URL.revokeObjectURL(url); resolve(''); };
            img.src = url;
          } catch (e) {
            resolve('');
          }
        });
        """

        do {
            let result = try await wv.callAsyncJavaScript(
                js,
                arguments: ["svg": normalized, "w": width, "h": height],
                in: nil,
                contentWorld: .page
            )
            if let dataURL = result as? String,
               let comma = dataURL.firstIndex(of: ",") {
                let b64 = String(dataURL[dataURL.index(after: comma)...])
                return Data(base64Encoded: b64)
            }
        } catch {
            return nil
        }
        return nil
    }
}
