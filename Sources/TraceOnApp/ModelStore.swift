// ModelStore.swift — where the checkpoint lives, whether it is complete, and
// a resumable downloader for first-run setup.

import Foundation
import Combine

enum ModelStore {
    static var defaultDirectory: URL {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return support.appendingPathComponent("TraceOn/models/baidu-Unlimited-SVG", isDirectory: true)
    }

    struct Required: Hashable {
        let name: String
        let alternatives: [String]
        let minimumBytes: Int64
    }

    static let required: [Required] = [
        Required(name: "model-00001-of-000001.safetensors", alternatives: ["model.safetensors"], minimumBytes: 6_000_000_000),
        Required(name: "config.json", alternatives: [], minimumBytes: 100),
        Required(name: "tokenizer.json", alternatives: [], minimumBytes: 1_000_000),
        Required(name: "tokenizer_config.json", alternatives: [], minimumBytes: 1_000),
    ]

    /// Returns (present, missing names).
    static func validate(directory: URL) -> (ok: Bool, missing: [String], weightsBytes: Int64) {
        var missing: [String] = []
        var bytes: Int64 = 0
        for req in required {
            let candidates = [req.name] + req.alternatives
            let hit = candidates.first { name in
                let url = directory.appendingPathComponent(name)
                guard let size = try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64 else { return false }
                return size >= req.minimumBytes
            }
            if let hit {
                if hit.hasSuffix(".safetensors") {
                    bytes = (try? FileManager.default.attributesOfItem(atPath: directory.appendingPathComponent(hit).path)[.size] as? Int64) ?? 0
                }
            } else {
                missing.append(req.name)
            }
        }
        return (missing.isEmpty, missing, bytes)
    }

    static let hubBase = "https://huggingface.co/baidu/Unlimited-SVG/resolve/main/"
    static let mirrorBase = "https://modelscope.cn/models/baidu/Unlimited-SVG/resolve/master/"
}

/// Resumable downloader for the ~6.7 GB checkpoint. Writes into `.part` files
/// and issues HTTP Range requests to continue an interrupted transfer.
@MainActor
final class ModelDownloader: NSObject, ObservableObject {
    @Published private(set) var progress: Double = 0
    @Published private(set) var status: String = ""
    @Published private(set) var isRunning = false
    @Published private(set) var error: String?

    private var session: URLSession?
    private var handle: FileHandle?
    private var doneBytes: Int64 = 0
    private var fileBytes: Int64 = 0
    private var continuation: CheckedContinuation<Bool, Never>?

    private static let totalBytes: Int64 = 6_700_000_000
    private static let files: [(name: String, minBytes: Int64)] = [
        ("config.json", 100),
        ("tokenizer_config.json", 1_000),
        ("special_tokens_map.json", 100),
        ("tokenizer.json", 1_000_000),
        ("model-00001-of-000001.safetensors", 6_000_000_000),
    ]

    /// Downloads every required file into `directory`, skipping complete ones.
    func download(into directory: URL, useMirror: Bool) async -> Bool {
        guard !isRunning else { return false }
        isRunning = true
        error = nil
        progress = 0
        doneBytes = 0
        defer { isRunning = false; cleanup() }
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let base = useMirror ? ModelStore.mirrorBase : ModelStore.hubBase

        for file in Self.files {
            let dest = directory.appendingPathComponent(file.name)
            if let size = fileSize(dest), size >= file.minBytes {
                doneBytes += size
                continue
            }
            guard let url = URL(string: base + file.name) else { continue }
            let ok = await fetch(url, to: dest, minimumBytes: file.minBytes)
            guard ok else { return false }
            doneBytes += fileSize(dest) ?? file.minBytes
        }
        status = "下载完成"
        progress = 1
        return true
    }

    func cancel() {
        session?.invalidateAndCancel()
        continuation?.resume(returning: false)
        continuation = nil
        status = "已取消（可续传）"
    }

    private func fileSize(_ url: URL) -> Int64? {
        (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? nil
    }

    private func fetch(_ url: URL, to dest: URL, minimumBytes: Int64) async -> Bool {
        let part = dest.appendingPathExtension("part")
        let existing = fileSize(part) ?? 0
        status = "下载 \(url.lastPathComponent)" + (existing > 0 ? "（从 \(existing >> 20) MB 续传）" : "")

        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 90
        config.timeoutIntervalForResource = 48 * 3600
        let session = URLSession(configuration: config, delegate: self, delegateQueue: .main)
        self.session = session

        var request = URLRequest(url: url)
        if existing > 0 { request.setValue("bytes=\(existing)-", forHTTPHeaderField: "Range") }

        if !FileManager.default.fileExists(atPath: part.path) {
            FileManager.default.createFile(atPath: part.path, contents: nil)
        }
        let handle = try! FileHandle(forWritingTo: part)
        try? handle.seek(toOffset: UInt64(existing))
        self.handle = handle
        fileBytes = existing

        return await withCheckedContinuation { (c: CheckedContinuation<Bool, Never>) in
            continuation = c
            session.dataTask(with: request).resume()
        }
    }

    private func finish(ok: Bool) {
        try? handle?.close()
        handle = nil
        session?.finishTasksAndInvalidate()
        session = nil
        continuation?.resume(returning: ok)
        continuation = nil
    }

    private func cleanup() {
        try? handle?.close()
        handle = nil
    }
}

extension ModelDownloader: URLSessionDataDelegate {
    nonisolated func urlSession(_ session: URLSession, dataTask: URLSessionDataTask,
                                didReceive response: URLResponse,
                                completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        let http = response as? HTTPURLResponse
        // Server ignored the Range request (200 instead of 206): start over.
        let hadRange = dataTask.currentRequest?.value(forHTTPHeaderField: "Range") != nil
        let restart = http?.statusCode == 200 && hadRange
        Task { @MainActor in
            if restart {
                self.fileBytes = 0
                try? self.handle?.truncate(atOffset: 0)
                try? self.handle?.seek(toOffset: 0)
            }
        }
        completionHandler(.allow)
    }

    nonisolated func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        Task { @MainActor in
            self.handle?.write(data)
            self.fileBytes += Int64(data.count)
            let total = Double(self.doneBytes + self.fileBytes)
            self.progress = min(1, total / Double(Self.totalBytes))
            self.status = String(format: "%@ · %.0f MB", dataTask.currentRequest?.url?.lastPathComponent ?? "", Double(self.fileBytes) / 1_048_576)
        }
    }

    nonisolated func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        Task { @MainActor in
            if let error {
                self.error = error.localizedDescription
                self.status = "下载中断"
                self.finish(ok: false)
                return
            }
            try? self.handle?.close()
            self.handle = nil
            self.finish(ok: true)
        }
    }
}
