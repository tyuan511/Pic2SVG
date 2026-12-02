import Combine
import CryptoKit
import Darwin
import Foundation

@MainActor
final class ModelDownloader: ObservableObject {
    @Published private(set) var progress: Double = 0
    @Published private(set) var status = ""
    @Published private(set) var isRunning = false
    @Published private(set) var error: String?

    private static let maxConcurrency = 8
    private static let chunkSize: Int64 = 8 * 1024 * 1024
    private static let maxChunkRetries = 4

    private var activeController: FileDownloadController?
    private var activeWorkTask: Task<Void, Error>?
    private var verification: Task<Bool, Error>?
    private var cancelled = false

    func download(_ package: ModelPackage, from source: ModelSource, into directory: URL) async -> Bool {
        guard !isRunning else { return false }
        isRunning = true
        cancelled = false
        error = nil
        progress = 0
        status = L10n.s("准备下载…", "Preparing download…")
        defer {
            activeWorkTask = nil
            activeController = nil
            isRunning = false
        }

        let files = package.files
        let totalBytes = files.reduce(Int64(0)) { $0 + $1.bytes }

        do {
            let fm = FileManager.default
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)
            var doneBytes: Int64 = 0

            for file in files {
                try checkCancellation()
                let dest = directory.appendingPathComponent(file.name)
                let part = dest.appendingPathExtension("part")
                let manifest = ChunkManifest.url(forPart: part)

                if fileSize(dest) != file.bytes {
                    let originURL = package.downloadURL(for: file, source: source)
                    try await fetchFile(
                        originURL: originURL,
                        fileName: file.name,
                        into: part,
                        manifestURL: manifest,
                        fileBytes: file.bytes,
                        baseBytes: doneBytes,
                        totalBytes: totalBytes
                    )
                    try checkCancellation()

                    if let digest = file.sha256 {
                        status = L10n.s("校验模型权重…", "Verifying weights…")
                        let task = Task.detached { try Self.matchesSHA256(part, digest: digest) }
                        verification = task
                        defer { verification = nil }
                        let matches = try await task.value
                        try checkCancellation()
                        guard matches else {
                            try? fm.removeItem(at: part)
                            try? fm.removeItem(at: manifest)
                            throw DownloadError.invalidChecksum
                        }
                    }

                    try? fm.removeItem(at: manifest)
                    if fm.fileExists(atPath: dest.path) {
                        _ = try fm.replaceItemAt(dest, withItemAt: part)
                    } else {
                        try fm.moveItem(at: part, to: dest)
                    }
                } else {
                    try? fm.removeItem(at: part)
                    try? fm.removeItem(at: manifest)
                }

                doneBytes += file.bytes
                progress = Double(doneBytes) / Double(totalBytes)
            }

            status = L10n.s("下载完成", "Download complete")
            return true
        } catch is CancellationError {
            status = L10n.s("已取消，可继续下载", "Paused — resume anytime")
        } catch {
            self.error = error.localizedDescription
            status = L10n.s("下载中断", "Download interrupted")
        }
        return false
    }

    func clearFeedback() {
        guard !isRunning else { return }
        progress = 0
        status = ""
        error = nil
    }

    func cancel() {
        cancelled = true
        activeController?.cancel()
        activeWorkTask?.cancel()
        verification?.cancel()
    }

    private func checkCancellation() throws {
        if cancelled || Task.isCancelled { throw CancellationError() }
    }

    private func fileSize(_ url: URL) -> Int64 {
        (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize).map(Int64.init) ?? 0
    }

    private func fetchFile(
        originURL: URL,
        fileName: String,
        into partURL: URL,
        manifestURL: URL,
        fileBytes: Int64,
        baseBytes: Int64,
        totalBytes: Int64
    ) async throws {
        let controller = FileDownloadController(
            originURL: originURL,
            partURL: partURL,
            manifestURL: manifestURL,
            fileBytes: fileBytes,
            chunkSize: Self.chunkSize,
            maxConcurrency: Self.maxConcurrency,
            maxRetries: Self.maxChunkRetries,
            baseBytes: baseBytes,
            totalPackageBytes: totalBytes
        ) { [weak self] nextProgress, workerCount, speed in
            Task { @MainActor [weak self] in
                guard let self, self.isRunning, !self.cancelled else { return }
                if nextProgress > self.progress {
                    self.progress = nextProgress
                }
                self.status = Self.formatStatus(
                    fileName: fileName,
                    workerCount: workerCount,
                    bytesPerSecond: speed
                )
            }
        }
        activeController = controller
        defer { activeController = nil }

        let initialProgress = try controller.prepareInitialProgress()
        if initialProgress > progress {
            progress = initialProgress
        }
        let initialWorkers = controller.plannedWorkerCount
        status = Self.formatStatus(fileName: fileName, workerCount: initialWorkers, bytesPerSecond: 0)

        let task = Task.detached(priority: .userInitiated) {
            try await controller.run()
        }
        activeWorkTask = task
        defer { activeWorkTask = nil }
        try await task.value
    }

    private static func formatStatus(fileName: String, workerCount: Int, bytesPerSecond: Double) -> String {
        let speedText: String
        if bytesPerSecond >= 1_000_000 {
            speedText = String(format: "%.1f MB/s", bytesPerSecond / 1_000_000)
        } else if bytesPerSecond >= 1_000 {
            speedText = String(format: "%.0f KB/s", bytesPerSecond / 1_000)
        } else {
            speedText = ""
        }

        if workerCount > 1 {
            return speedText.isEmpty
                ? L10n.s("下载 \(fileName)（\(workerCount) 线程）", "Downloading \(fileName) (\(workerCount) streams)")
                : L10n.s("下载 \(fileName)（\(workerCount) 线程 · \(speedText)）", "Downloading \(fileName) (\(workerCount) streams · \(speedText))")
        }
        return speedText.isEmpty
            ? L10n.s("下载 \(fileName)", "Downloading \(fileName)")
            : L10n.s("下载 \(fileName)（\(speedText)）", "Downloading \(fileName) (\(speedText))")
    }

    private nonisolated static func matchesSHA256(_ url: URL, digest: String) throws -> Bool {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let chunk = try handle.read(upToCount: 1_048_576), !chunk.isEmpty {
            try Task.checkCancellation()
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined() == digest
    }
}

// MARK: - Chunk Manifest

private struct ChunkManifest: Codable, Sendable {
    let totalBytes: Int64
    let chunkSize: Int64
    var completed: [Bool]

    static func url(forPart partURL: URL) -> URL {
        partURL.appendingPathExtension("chunks")
    }

    static func chunkCount(for fileBytes: Int64, chunkSize: Int64) -> Int {
        max(1, Int((fileBytes + chunkSize - 1) / chunkSize))
    }

    func byteRange(for index: Int) -> (start: Int64, end: Int64, length: Int64) {
        let start = Int64(index) * chunkSize
        let end = max(start, min(totalBytes - 1, start + chunkSize - 1))
        let length = totalBytes == 0 ? 0 : (end - start + 1)
        return (start, end, length)
    }

    var completedBytes: Int64 {
        var sum: Int64 = 0
        for (idx, done) in completed.enumerated() where done {
            sum += byteRange(for: idx).length
        }
        return sum
    }

    func writeAtomically(to url: URL) throws {
        let data = try JSONEncoder().encode(self)
        try data.write(to: url, options: .atomic)
    }

    static func loadOrInitialize(partURL: URL, manifestURL: URL, fileBytes: Int64, chunkSize: Int64) throws -> ChunkManifest {
        let fm = FileManager.default
        let count = chunkCount(for: fileBytes, chunkSize: chunkSize)
        let partSize = (try? partURL.resourceValues(forKeys: [.fileSizeKey]).fileSize).map(Int64.init) ?? 0

        if fm.fileExists(atPath: manifestURL.path),
           fm.fileExists(atPath: partURL.path),
           partSize == fileBytes,
           let data = try? Data(contentsOf: manifestURL),
           let decoded = try? JSONDecoder().decode(ChunkManifest.self, from: data),
           decoded.totalBytes == fileBytes,
           decoded.chunkSize == chunkSize,
           decoded.completed.count == count
        {
            return decoded
        }

        // Migrate partial sequential `.part` files left by earlier single-threaded downloads.
        var completed = Array(repeating: false, count: count)
        if !fm.fileExists(atPath: manifestURL.path),
           fm.fileExists(atPath: partURL.path),
           partSize > 0,
           partSize < fileBytes
        {
            let fullChunks = Int(partSize / chunkSize)
            for idx in 0..<min(fullChunks, count) {
                completed[idx] = true
            }
        } else if fm.fileExists(atPath: partURL.path) {
            try fm.removeItem(at: partURL)
        }

        try? fm.removeItem(at: manifestURL)
        try preallocate(partURL, bytes: fileBytes)

        let manifest = ChunkManifest(totalBytes: fileBytes, chunkSize: chunkSize, completed: completed)
        try manifest.writeAtomically(to: manifestURL)
        return manifest
    }

    private static func preallocate(_ url: URL, bytes: Int64) throws {
        let fd = Darwin.open(url.path, O_RDWR | O_CREAT, 0o644)
        guard fd >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { Darwin.close(fd) }
        guard Darwin.ftruncate(fd, off_t(bytes)) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }
}

// MARK: - Multi-connection Controller

private final class FileDownloadController: @unchecked Sendable {
    private let originURL: URL
    private let partURL: URL
    private let manifestURL: URL
    private let fileBytes: Int64
    private let chunkSize: Int64
    private let maxConcurrency: Int
    private let maxRetries: Int
    private let baseBytes: Int64
    private let totalPackageBytes: Int64
    private let onProgress: @Sendable (Double, Int, Double) -> Void

    private let lock = NSLock()
    private var cancelled = false
    private var workers: [WorkerSession] = []
    private var manifest: ChunkManifest?

    init(
        originURL: URL,
        partURL: URL,
        manifestURL: URL,
        fileBytes: Int64,
        chunkSize: Int64,
        maxConcurrency: Int,
        maxRetries: Int,
        baseBytes: Int64,
        totalPackageBytes: Int64,
        onProgress: @escaping @Sendable (Double, Int, Double) -> Void
    ) {
        self.originURL = originURL
        self.partURL = partURL
        self.manifestURL = manifestURL
        self.fileBytes = fileBytes
        self.chunkSize = chunkSize
        self.maxConcurrency = maxConcurrency
        self.maxRetries = maxRetries
        self.baseBytes = baseBytes
        self.totalPackageBytes = totalPackageBytes
        self.onProgress = onProgress
    }

    var plannedWorkerCount: Int {
        lock.withLock {
            guard let manifest else { return 1 }
            let remaining = manifest.completed.filter { !$0 }.count
            return max(1, min(maxConcurrency, remaining))
        }
    }

    func prepareInitialProgress() throws -> Double {
        let loaded = try ChunkManifest.loadOrInitialize(
            partURL: partURL,
            manifestURL: manifestURL,
            fileBytes: fileBytes,
            chunkSize: chunkSize
        )
        lock.withLock {
            manifest = loaded
        }
        return min(1.0, Double(baseBytes + loaded.completedBytes) / Double(max(1, totalPackageBytes)))
    }

    func cancel() {
        let currentWorkers = lock.withLock { () -> [WorkerSession] in
            cancelled = true
            return workers
        }
        for worker in currentWorkers {
            worker.cancel()
        }
    }

    func run() async throws {
        let loadedManifest: ChunkManifest
        if let existing = lock.withLock({ manifest }) {
            loadedManifest = existing
        } else {
            loadedManifest = try ChunkManifest.loadOrInitialize(
                partURL: partURL,
                manifestURL: manifestURL,
                fileBytes: fileBytes,
                chunkSize: chunkSize
            )
            lock.withLock { manifest = loadedManifest }
        }

        let pending = loadedManifest.completed.enumerated().compactMap { $0.element ? nil : $0.offset }
        if pending.isEmpty || fileBytes == 0 {
            return
        }

        do {
            try await runChunked(manifest: loadedManifest, pending: pending)
        } catch is RangeUnsupportedError {
            // Mirror/proxy returned 200 instead of 206 for Range requests: fall back cleanly to 1 stream.
            try? FileManager.default.removeItem(at: manifestURL)
            let singleManifest = try ChunkManifest.loadOrInitialize(
                partURL: partURL,
                manifestURL: manifestURL,
                fileBytes: fileBytes,
                chunkSize: fileBytes
            )
            try await runChunked(manifest: singleManifest, pending: [0], forceSingleStream: true)
        }
    }

    private func runChunked(
        manifest initialManifest: ChunkManifest,
        pending: [Int],
        forceSingleStream: Bool = false
    ) async throws {
        try checkCancelled()

        let totalChunks = initialManifest.completed.count
        let workerCount = forceSingleStream ? 1 : max(1, min(maxConcurrency, pending.count))
        let useRange = !forceSingleStream && totalChunks > 1

        let fd = Darwin.open(partURL.path, O_RDWR, 0o644)
        guard fd >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { Darwin.close(fd) }

        let tracker = ProgressTracker(
            workerCount: workerCount,
            baseBytes: baseBytes,
            initialFileBytes: initialManifest.completedBytes,
            totalPackageBytes: totalPackageBytes
        ) { [onProgress] progress, speed in
            onProgress(progress, workerCount, speed)
        }

        let queue = ChunkQueue(
            pendingDescending: pending.reversed(),
            manifest: initialManifest,
            manifestURL: manifestURL
        )

        let createdWorkers = (0..<workerCount).map { _ in WorkerSession() }
        let alreadyCancelled = lock.withLock { () -> Bool in
            workers = createdWorkers
            return cancelled
        }
        defer {
            lock.withLock { workers = [] }
            for worker in createdWorkers {
                worker.invalidate()
            }
        }
        if alreadyCancelled {
            for worker in createdWorkers { worker.cancel() }
            throw CancellationError()
        }

        try await withThrowingTaskGroup(of: Void.self) { group in
            for workerIndex in 0..<workerCount {
                let worker = createdWorkers[workerIndex]
                group.addTask { [self] in
                    while let chunkIndex = await queue.nextChunk() {
                        try self.checkCancelled()
                        let range = initialManifest.byteRange(for: chunkIndex)
                        try await self.downloadChunkWithRetry(
                            worker: worker,
                            workerIndex: workerIndex,
                            fd: fd,
                            start: range.start,
                            end: range.end,
                            length: range.length,
                            useRange: useRange,
                            queue: queue,
                            tracker: tracker
                        )
                        tracker.finishChunk(worker: workerIndex, chunkBytes: range.length)
                        try await queue.markCompleted(chunkIndex)
                    }
                }
            }
            try await group.waitForAll()
        }

        try checkCancelled()
        if Darwin.fsync(fd) != 0 {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        tracker.emitFinal()
    }

    private func downloadChunkWithRetry(
        worker: WorkerSession,
        workerIndex: Int,
        fd: Int32,
        start: Int64,
        end: Int64,
        length: Int64,
        useRange: Bool,
        queue: ChunkQueue,
        tracker: ProgressTracker
    ) async throws {
        var attempt = 0
        var refreshedSignedURL = false

        while true {
            try checkCancelled()
            let targetURL = await queue.currentURL(fallback: originURL)
            do {
                let resolved = try await worker.fetch(
                    url: targetURL,
                    start: start,
                    end: end,
                    expectedLength: length,
                    totalFileBytes: fileBytes,
                    useRange: useRange,
                    fd: fd,
                    onBytes: { delta in
                        tracker.record(worker: workerIndex, delta: delta)
                    }
                )
                if let resolved {
                    await queue.updateResolvedURL(resolved)
                }
                return
            } catch is CancellationError {
                throw CancellationError()
            } catch is RangeUnsupportedError {
                throw RangeUnsupportedError()
            } catch {
                tracker.resetWorker(worker: workerIndex)

                // If a cached signed CDN URL expired (401/403/410), clear it and fall back to originURL immediately.
                if !refreshedSignedURL,
                   targetURL != originURL,
                   case DownloadError.http(let code) = error,
                   code == 401 || code == 403 || code == 410
                {
                    refreshedSignedURL = true
                    await queue.invalidateResolvedURL()
                    continue
                }

                guard attempt < maxRetries, Self.isRetryable(error) else {
                    throw error
                }
                attempt += 1
                let delaySeconds = Self.retryDelay(for: error, attempt: attempt)
                try await Task.sleep(nanoseconds: UInt64(delaySeconds * 1_000_000_000))
                try checkCancelled()
            }
        }
    }

    private func checkCancelled() throws {
        if Task.isCancelled || lock.withLock({ cancelled }) {
            throw CancellationError()
        }
    }

    private static func isRetryable(_ error: Error) -> Bool {
        if let urlError = error as? URLError {
            switch urlError.code {
            case .timedOut, .cannotFindHost, .cannotConnectToHost, .networkConnectionLost,
                 .dnsLookupFailed, .notConnectedToInternet, .resourceUnavailable, .internationalRoamingOff,
                 .callIsActive, .dataNotAllowed:
                return true
            default:
                return false
            }
        }
        if case DownloadError.http(let code) = error {
            return code == 408 || code == 429 || (500...599).contains(code)
        }
        return false
    }

    private static func retryDelay(for error: Error, attempt: Int) -> Double {
        if case DownloadError.http(429) = error {
            return min(16, pow(2.0, Double(attempt)))
        }
        return min(8, pow(2.0, Double(attempt - 1)))
    }
}

// MARK: - Chunk Queue Actor

private actor ChunkQueue {
    private var pending: [Int]
    private var manifest: ChunkManifest
    private let manifestURL: URL
    private var resolvedURL: URL?

    init(pendingDescending: [Int], manifest: ChunkManifest, manifestURL: URL) {
        self.pending = pendingDescending
        self.manifest = manifest
        self.manifestURL = manifestURL
    }

    func nextChunk() -> Int? {
        pending.popLast()
    }

    func currentURL(fallback: URL) -> URL {
        resolvedURL ?? fallback
    }

    func updateResolvedURL(_ url: URL) {
        resolvedURL = url
    }

    func invalidateResolvedURL() {
        resolvedURL = nil
    }

    func markCompleted(_ index: Int) throws {
        manifest.completed[index] = true
        try manifest.writeAtomically(to: manifestURL)
    }
}

// MARK: - Progress & Speed Tracker

private final class ProgressTracker: @unchecked Sendable {
    private let lock = NSLock()
    private let baseBytes: Int64
    private let totalPackageBytes: Int64
    private var confirmedFileBytes: Int64
    private var workerActiveBytes: [Int64]
    private var sessionBytes: Int64 = 0
    private var samples: [(time: TimeInterval, bytes: Int64)] = []
    private var lastEmitTime: TimeInterval = 0
    private var maxProgress: Double = 0
    private let onEmit: @Sendable (Double, Double) -> Void

    init(
        workerCount: Int,
        baseBytes: Int64,
        initialFileBytes: Int64,
        totalPackageBytes: Int64,
        onEmit: @escaping @Sendable (Double, Double) -> Void
    ) {
        self.baseBytes = baseBytes
        self.confirmedFileBytes = initialFileBytes
        self.totalPackageBytes = max(1, totalPackageBytes)
        self.workerActiveBytes = Array(repeating: 0, count: workerCount)
        self.onEmit = onEmit
        let now = ProcessInfo.processInfo.systemUptime
        self.samples.append((now, 0))
    }

    func record(worker: Int, delta: Int64) {
        guard delta > 0 else { return }
        let payload: (Double, Double)? = lock.withLock {
            workerActiveBytes[worker] += delta
            sessionBytes += delta

            let now = ProcessInfo.processInfo.systemUptime
            samples.append((now, sessionBytes))
            while samples.count > 2, now - samples[1].time > 2.5 {
                samples.removeFirst()
            }

            guard now - lastEmitTime >= 0.15 else { return nil }
            lastEmitTime = now

            let active = workerActiveBytes.reduce(0, +)
            let rawProgress = Double(baseBytes + confirmedFileBytes + active) / Double(totalPackageBytes)
            let progress = max(maxProgress, min(1.0, rawProgress))
            maxProgress = progress
            return (progress, currentSpeedLocked())
        }
        if let payload {
            onEmit(payload.0, payload.1)
        }
    }

    func finishChunk(worker: Int, chunkBytes: Int64) {
        lock.withLock {
            workerActiveBytes[worker] = 0
            confirmedFileBytes += chunkBytes
        }
    }

    func resetWorker(worker: Int) {
        lock.withLock {
            workerActiveBytes[worker] = 0
        }
    }

    func emitFinal() {
        let payload = lock.withLock { () -> (Double, Double) in
            let rawProgress = Double(baseBytes + confirmedFileBytes) / Double(totalPackageBytes)
            let progress = max(maxProgress, min(1.0, rawProgress))
            maxProgress = progress
            return (progress, currentSpeedLocked())
        }
        onEmit(payload.0, payload.1)
    }

    private func currentSpeedLocked() -> Double {
        guard let first = samples.first, let last = samples.last else { return 0 }
        let dt = last.time - first.time
        guard dt >= 0.15 else { return 0 }
        return Double(max(0, last.bytes - first.bytes)) / dt
    }
}

// MARK: - Single Persistent Worker URLSession

private final class WorkerSession: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private struct ActiveTransfer {
        let start: Int64
        let expectedLength: Int64
        let expectedContentRange: String?
        let fd: Int32
        let onBytes: @Sendable (Int64) -> Void
        let continuation: CheckedContinuation<URL?, Error>
        var received: Int64 = 0
        var finalURL: URL?
        var pendingError: Error?
    }

    private let stateLock = NSLock()
    private let queue: OperationQueue
    private var session: URLSession!
    private var active: ActiveTransfer?
    private var currentTask: URLSessionDataTask?
    private var isCancelled = false

    override init() {
        let opQueue = OperationQueue()
        opQueue.maxConcurrentOperationCount = 1
        opQueue.qualityOfService = .userInitiated
        self.queue = opQueue
        super.init()

        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 48 * 3600
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.urlCache = nil
        self.session = URLSession(configuration: config, delegate: self, delegateQueue: opQueue)
    }

    func cancel() {
        let task = stateLock.withLock { () -> URLSessionDataTask? in
            isCancelled = true
            return currentTask
        }
        task?.cancel()
    }

    func invalidate() {
        session.invalidateAndCancel()
    }

    func fetch(
        url: URL,
        start: Int64,
        end: Int64,
        expectedLength: Int64,
        totalFileBytes: Int64,
        useRange: Bool,
        fd: Int32,
        onBytes: @escaping @Sendable (Int64) -> Void
    ) async throws -> URL? {
        var request = URLRequest(url: url)
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        let expectedRange: String?
        if useRange {
            request.setValue("bytes=\(start)-\(end)", forHTTPHeaderField: "Range")
            expectedRange = "bytes \(start)-\(end)/\(totalFileBytes)"
        } else {
            expectedRange = nil
        }

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                queue.addOperation { [weak self] in
                    guard let self else {
                        continuation.resume(throwing: CancellationError())
                        return
                    }
                    let task: URLSessionDataTask? = self.stateLock.withLock {
                        if self.isCancelled || Task.isCancelled {
                            return nil
                        }
                        let t = self.session.dataTask(with: request)
                        self.currentTask = t
                        self.active = ActiveTransfer(
                            start: start,
                            expectedLength: expectedLength,
                            expectedContentRange: expectedRange,
                            fd: fd,
                            onBytes: onBytes,
                            continuation: continuation
                        )
                        return t
                    }

                    if let task {
                        task.resume()
                    } else {
                        continuation.resume(throwing: CancellationError())
                    }
                }
            }
        } onCancel: { [weak self] in
            self?.cancelCurrentTaskOnly()
        }
    }

    private func cancelCurrentTaskOnly() {
        let task = stateLock.withLock { currentTask }
        task?.cancel()
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        var updated = request
        if let range = task.originalRequest?.value(forHTTPHeaderField: "Range"),
           updated.value(forHTTPHeaderField: "Range") == nil
        {
            updated.setValue(range, forHTTPHeaderField: "Range")
        }
        if updated.value(forHTTPHeaderField: "Accept-Encoding") == nil {
            updated.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        }
        completionHandler(updated)
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard var transfer = active else {
            completionHandler(.cancel)
            return
        }
        do {
            guard let http = response as? HTTPURLResponse else {
                throw DownloadError.invalidResponse
            }
            if let expectedRange = transfer.expectedContentRange {
                switch http.statusCode {
                case 206:
                    let actual = http.value(forHTTPHeaderField: "Content-Range")?
                        .trimmingCharacters(in: .whitespaces)
                        .lowercased()
                    guard actual == expectedRange else {
                        throw DownloadError.invalidResponse
                    }
                case 200:
                    throw RangeUnsupportedError()
                default:
                    throw DownloadError.http(http.statusCode)
                }
            } else {
                guard http.statusCode == 200 || http.statusCode == 206 else {
                    throw DownloadError.http(http.statusCode)
                }
            }
            transfer.finalURL = http.url
            active = transfer
            completionHandler(.allow)
        } catch {
            transfer.pendingError = error
            active = transfer
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard var transfer = active, transfer.pendingError == nil else { return }
        do {
            let next = transfer.received + Int64(data.count)
            guard next <= transfer.expectedLength else {
                throw DownloadError.unexpectedSize
            }
            try Self.pwriteAll(data, to: transfer.fd, at: transfer.start + transfer.received)
            transfer.received = next
            active = transfer
            transfer.onBytes(Int64(data.count))
        } catch {
            transfer.pendingError = error
            active = transfer
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        stateLock.withLock {
            if currentTask === task {
                currentTask = nil
            }
        }
        guard let transfer = active else { return }
        active = nil

        if let pending = transfer.pendingError {
            transfer.continuation.resume(throwing: pending)
        } else if let error {
            if let urlError = error as? URLError, urlError.code == .cancelled {
                transfer.continuation.resume(throwing: CancellationError())
            } else {
                transfer.continuation.resume(throwing: error)
            }
        } else if transfer.received != transfer.expectedLength {
            transfer.continuation.resume(throwing: DownloadError.unexpectedSize)
        } else {
            transfer.continuation.resume(returning: transfer.finalURL)
        }
    }

    private static func pwriteAll(_ data: Data, to fd: Int32, at offset: Int64) throws {
        if data.isEmpty { return }
        try data.withUnsafeBytes { rawBuffer in
            guard let base = rawBuffer.baseAddress else { return }
            var writtenTotal = 0
            while writtenTotal < rawBuffer.count {
                let n = Darwin.pwrite(
                    fd,
                    base.advanced(by: writtenTotal),
                    rawBuffer.count - writtenTotal,
                    off_t(offset + Int64(writtenTotal))
                )
                if n > 0 {
                    writtenTotal += n
                } else if n == -1 && errno == EINTR {
                    continue
                } else {
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
            }
        }
    }
}

// MARK: - Errors

private struct RangeUnsupportedError: Error {}

private enum DownloadError: LocalizedError {
    case http(Int), invalidResponse, unexpectedSize, invalidChecksum

    var errorDescription: String? {
        switch self {
        case .http(let code): L10n.s("服务器返回 HTTP \(code)", "Server returned HTTP \(code)")
        case .invalidResponse: L10n.s("服务器返回了无效的文件范围", "Server returned an invalid byte range")
        case .unexpectedSize: L10n.s("下载的文件大小与模型版本不符", "Downloaded file size does not match expected model")
        case .invalidChecksum: L10n.s("权重 SHA-256 校验失败，请重新下载", "Weights SHA-256 verification failed; please download again")
        }
    }
}
