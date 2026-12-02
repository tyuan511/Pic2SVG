// UpdateManager.swift — GitHub Releases auto-updater with daily background check.

import AppKit
import Foundation

struct GitHubRelease: Equatable {
    struct Asset: Equatable, Decodable {
        let name: String
        let browserDownloadURL: URL
        let size: Int64

        enum CodingKeys: String, CodingKey {
            case name
            case browserDownloadURL = "browser_download_url"
            case size
        }
    }

    let tagName: String
    let name: String
    let body: String
    let htmlURL: URL
    let dmgAsset: Asset?

    var cleanVersion: String {
        Self.normalizeVersion(tagName)
    }

    static func normalizeVersion(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.hasPrefix("v") || s.hasPrefix("V") {
            s.removeFirst()
        }
        return s
    }
}

enum UpdateCheckState: Equatable {
    case idle
    case checking
    case upToDate
    case available(GitHubRelease)
    case downloading(progress: Double, receivedBytes: Int64, totalBytes: Int64)
    case installing
    case failed(String)
}

@MainActor
final class UpdateManager: ObservableObject {
    static let repoSlug = "tyuan511/Pic2SVG"
    static let checkIntervalSeconds: TimeInterval = 24 * 60 * 60 // Once per day

    private enum Keys {
        static let autoCheck = "autoCheckUpdates"
        static let lastCheck = "lastUpdateCheckAt"
        static let skippedVersion = "skippedUpdateVersion"
    }

    @Published var state: UpdateCheckState = .idle
    @Published var showUpdateSheet = false
    @Published var autoCheckEnabled: Bool {
        didSet {
            UserDefaults.standard.set(autoCheckEnabled, forKey: Keys.autoCheck)
        }
    }
    @Published private(set) var lastCheckedAt: Date?

    private var skippedVersion: String? {
        get { UserDefaults.standard.string(forKey: Keys.skippedVersion) }
        set { UserDefaults.standard.set(newValue, forKey: Keys.skippedVersion) }
    }

    private var downloadTask: URLSessionDownloadTask?
    private var downloadDelegate: DownloadDelegate?
    private var periodicTask: Task<Void, Never>?

    var currentVersion: String {
        (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "0.1.0"
    }

    init() {
        let storedAuto = UserDefaults.standard.object(forKey: Keys.autoCheck) as? Bool
        self.autoCheckEnabled = storedAuto ?? true
        if let ts = UserDefaults.standard.object(forKey: Keys.lastCheck) as? TimeInterval {
            self.lastCheckedAt = Date(timeIntervalSince1970: ts)
        }
    }

    /// Checks once shortly after launch, then repeats every 24 hours while the app remains open.
    func startDailyCheckLoop() {
        guard periodicTask == nil else { return }
        periodicTask = Task { [weak self] in
            // Wait briefly after launch so startup stays snappy
            try? await Task.sleep(for: .seconds(2))
            if let self, self.autoCheckEnabled {
                await self.checkForUpdates(userInitiated: false)
            }
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(3600))
                if let self, self.shouldRunScheduledCheck() {
                    await self.checkForUpdates(userInitiated: false)
                }
            }
        }
    }

    private func shouldRunScheduledCheck() -> Bool {
        guard autoCheckEnabled else { return false }
        if case .checking = state { return false }
        if case .downloading = state { return false }
        if case .installing = state { return false }
        guard let last = lastCheckedAt else { return true }
        return Date().timeIntervalSince(last) >= Self.checkIntervalSeconds
    }

    func checkForUpdates(userInitiated: Bool) async {
        if case .checking = state { return }
        if case .downloading = state { return }
        if case .installing = state { return }

        state = .checking
        if userInitiated {
            showUpdateSheet = true
        }

        do {
            guard let url = URL(string: "https://api.github.com/repos/\(Self.repoSlug)/releases/latest") else {
                throw URLError(.badURL)
            }
            var req = URLRequest(url: url, timeoutInterval: 15)
            req.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
            req.setValue("Pic2SVG/\(currentVersion)", forHTTPHeaderField: "User-Agent")

            let (data, response) = try await URLSession.shared.data(for: req)
            guard let http = response as? HTTPURLResponse else {
                throw URLError(.badServerResponse)
            }

            let now = Date()
            lastCheckedAt = now
            UserDefaults.standard.set(now.timeIntervalSince1970, forKey: Keys.lastCheck)

            if http.statusCode == 404 {
                // No published releases yet
                state = userInitiated ? .upToDate : .idle
                return
            }
            guard (200..<300).contains(http.statusCode) else {
                throw NSError(
                    domain: "UpdateManager",
                    code: http.statusCode,
                    userInfo: [NSLocalizedDescriptionKey: "GitHub API HTTP \(http.statusCode)"]
                )
            }

            let payload = try JSONDecoder().decode(ReleasePayload.self, from: data)
            let dmgAsset = payload.assets.first(where: { $0.name.hasSuffix("-arm64.dmg") })
                ?? payload.assets.first(where: { $0.name.hasSuffix(".dmg") })

            let release = GitHubRelease(
                tagName: payload.tagName,
                name: payload.name ?? payload.tagName,
                body: payload.body ?? "",
                htmlURL: payload.htmlURL,
                dmgAsset: dmgAsset
            )

            if Self.isNewerVersion(remote: release.cleanVersion, current: currentVersion) {
                if !userInitiated && skippedVersion == release.cleanVersion {
                    state = .idle
                    return
                }
                state = .available(release)
                showUpdateSheet = true
            } else {
                state = userInitiated ? .upToDate : .idle
            }
        } catch {
            if userInitiated {
                state = .failed(error.localizedDescription)
            } else {
                state = .idle
            }
        }
    }

    func skipVersion(_ release: GitHubRelease) {
        skippedVersion = release.cleanVersion
        showUpdateSheet = false
        state = .idle
    }

    func cancelDownload() {
        downloadTask?.cancel()
        downloadTask = nil
        downloadDelegate = nil
        state = .idle
    }

    func installUpdate(_ release: GitHubRelease) {
        guard let asset = release.dmgAsset else {
            NSWorkspace.shared.open(release.htmlURL)
            return
        }

        let tempDMG = FileManager.default.temporaryDirectory
            .appendingPathComponent("Pic2SVG-\(release.cleanVersion).dmg")
        try? FileManager.default.removeItem(at: tempDMG)

        state = .downloading(progress: 0, receivedBytes: 0, totalBytes: asset.size)

        let delegate = DownloadDelegate(
            destination: tempDMG,
            onProgress: { [weak self] received, total in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    let expected = total > 0 ? total : asset.size
                    let frac = expected > 0 ? min(1, Double(received) / Double(expected)) : 0
                    self.state = .downloading(progress: frac, receivedBytes: received, totalBytes: expected)
                }
            },
            onFinish: { [weak self] result in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.downloadTask = nil
                    self.downloadDelegate = nil
                    switch result {
                    case .success(let dmgURL):
                        await self.applyDMGUpdate(dmgURL: dmgURL)
                    case .failure(let err):
                        if (err as NSError).code == NSURLErrorCancelled {
                            self.state = .idle
                        } else {
                            self.state = .failed(err.localizedDescription)
                        }
                    }
                }
            }
        )

        self.downloadDelegate = delegate
        let session = URLSession(configuration: .default, delegate: delegate, delegateQueue: nil)
        let task = session.downloadTask(with: asset.browserDownloadURL)
        self.downloadTask = task
        task.resume()
    }

    private func applyDMGUpdate(dmgURL: URL) async {
        state = .installing
        let targetApp = Bundle.main.bundleURL
        let canReplaceInPlace = targetApp.pathExtension == "app"
            && FileManager.default.isWritableFile(atPath: targetApp.deletingLastPathComponent().path)

        guard canReplaceInPlace else {
            // Running from SwiftPM build dir or non-writable folder: open DMG in Finder
            NSWorkspace.shared.open(dmgURL)
            state = .idle
            showUpdateSheet = false
            return
        }

        do {
            try await Task.detached(priority: .userInitiated) {
                let fm = FileManager.default
                let mountDir = fm.temporaryDirectory
                    .appendingPathComponent("pic2svg-mount-\(UUID().uuidString)")
                let stagedDir = fm.temporaryDirectory
                    .appendingPathComponent("pic2svg-stage-\(UUID().uuidString)")
                try fm.createDirectory(at: mountDir, withIntermediateDirectories: true)
                try fm.createDirectory(at: stagedDir, withIntermediateDirectories: true)

                defer {
                    let detach = Process()
                    detach.executableURL = URL(fileURLWithPath: "/usr/bin/hdiutil")
                    detach.arguments = ["detach", mountDir.path, "-quiet", "-force"]
                    detach.standardInput = FileHandle.nullDevice
                    detach.standardOutput = FileHandle.nullDevice
                    detach.standardError = FileHandle.nullDevice
                    try? detach.run()
                    detach.waitUntilExit()
                    try? fm.removeItem(at: mountDir)
                    try? fm.removeItem(at: stagedDir)
                }

                let attach = Process()
                attach.executableURL = URL(fileURLWithPath: "/usr/bin/hdiutil")
                attach.arguments = ["attach", dmgURL.path, "-nobrowse", "-readonly", "-quiet", "-mountpoint", mountDir.path]
                attach.standardInput = FileHandle.nullDevice
                attach.standardOutput = FileHandle.nullDevice
                attach.standardError = FileHandle.nullDevice
                try attach.run()
                attach.waitUntilExit()
                guard attach.terminationStatus == 0 else {
                    throw NSError(domain: "UpdateManager", code: Int(attach.terminationStatus),
                                  userInfo: [NSLocalizedDescriptionKey: L10n.s("无法挂载更新镜像", "Failed to mount update DMG")])
                }

                let sourceApp = mountDir.appendingPathComponent("Pic2SVG.app")
                guard fm.fileExists(atPath: sourceApp.path) else {
                    throw NSError(domain: "UpdateManager", code: -1,
                                  userInfo: [NSLocalizedDescriptionKey: L10n.s("镜像中未找到 Pic2SVG.app", "Pic2SVG.app not found in DMG")])
                }

                let stagedApp = stagedDir.appendingPathComponent("Pic2SVG.app")
                let copy = Process()
                copy.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
                copy.arguments = [sourceApp.path, stagedApp.path]
                copy.standardInput = FileHandle.nullDevice
                copy.standardOutput = FileHandle.nullDevice
                copy.standardError = FileHandle.nullDevice
                try copy.run()
                copy.waitUntilExit()
                guard copy.terminationStatus == 0 else {
                    throw NSError(domain: "UpdateManager", code: Int(copy.terminationStatus),
                                  userInfo: [NSLocalizedDescriptionKey: L10n.s("复制新版本失败", "Failed to copy updated app")])
                }

                // Atomically swap the bundle on disk while the current binary's inode stays mapped
                // in memory. This avoids spawning a child shell script that LaunchServices kills
                // when the current app exits, and surfaces any permission errors before quitting.
                _ = try fm.replaceItemAt(
                    targetApp,
                    withItemAt: stagedApp,
                    backupItemName: nil,
                    options: []
                )
            }.value

            try? FileManager.default.removeItem(at: dmgURL)

            // Launch the newly installed bundle as an independent LaunchServices instance
            // before terminating the current process.
            let config = NSWorkspace.OpenConfiguration()
            config.createsNewApplicationInstance = true
            config.activates = true
            _ = try await NSWorkspace.shared.openApplication(at: targetApp, configuration: config)

            // Dismiss any presented modal sheets first — NSApp.terminate(nil) refuses to quit
            // while an attached sheet is active, leaving the window dimmed and stuck.
            showUpdateSheet = false
            for window in NSApp.windows {
                if let sheet = window.attachedSheet {
                    window.endSheet(sheet)
                }
            }

            // Give SwiftUI/AppKit a brief moment to close the sheet cleanly, then terminate,
            // with an unconditional exit(0) fallback so the old instance always exits.
            try? await Task.sleep(for: .milliseconds(100))
            NSApp.terminate(nil)
            try? await Task.sleep(for: .milliseconds(300))
            exit(0)
        } catch {
            state = .failed(error.localizedDescription)
        }
    }

    // MARK: - SemVer Comparison

    static func isNewerVersion(remote: String, current: String) -> Bool {
        let r = parseVersion(remote)
        let c = parseVersion(current)
        let count = max(r.numbers.count, c.numbers.count)
        for i in 0..<count {
            let rv = i < r.numbers.count ? r.numbers[i] : 0
            let cv = i < c.numbers.count ? c.numbers[i] : 0
            if rv != cv { return rv > cv }
        }
        // If numeric parts are equal, stable > prerelease
        if r.prerelease != c.prerelease {
            if r.prerelease == nil { return true }
            if c.prerelease == nil { return false }
            return (r.prerelease ?? "") > (c.prerelease ?? "")
        }
        return false
    }

    private static func parseVersion(_ raw: String) -> (numbers: [Int], prerelease: String?) {
        let cleaned = GitHubRelease.normalizeVersion(raw)
        let parts = cleaned.split(separator: "-", maxSplits: 1, omittingEmptySubsequences: false)
        let nums = parts[0].split(separator: ".").map { Int($0) ?? 0 }
        let pre = parts.count > 1 ? String(parts[1]) : nil
        return (nums, pre)
    }

    // MARK: - Codable & Download Delegate

    private struct ReleasePayload: Decodable {
        let tagName: String
        let name: String?
        let body: String?
        let htmlURL: URL
        let assets: [GitHubRelease.Asset]

        enum CodingKeys: String, CodingKey {
            case tagName = "tag_name"
            case name
            case body
            case htmlURL = "html_url"
            case assets
        }
    }

    private final class DownloadDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
        let destination: URL
        let onProgress: (Int64, Int64) -> Void
        let onFinish: (Result<URL, Error>) -> Void

        init(
            destination: URL,
            onProgress: @escaping (Int64, Int64) -> Void,
            onFinish: @escaping (Result<URL, Error>) -> Void
        ) {
            self.destination = destination
            self.onProgress = onProgress
            self.onFinish = onFinish
        }

        func urlSession(
            _ session: URLSession,
            downloadTask: URLSessionDownloadTask,
            didWriteData bytesWritten: Int64,
            totalBytesWritten: Int64,
            totalBytesExpectedToWrite: Int64
        ) {
            onProgress(totalBytesWritten, totalBytesExpectedToWrite)
        }

        func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
            do {
                try? FileManager.default.removeItem(at: destination)
                try FileManager.default.moveItem(at: location, to: destination)
                onFinish(.success(destination))
            } catch {
                onFinish(.failure(error))
            }
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            if let error {
                onFinish(.failure(error))
            }
        }
    }
}
