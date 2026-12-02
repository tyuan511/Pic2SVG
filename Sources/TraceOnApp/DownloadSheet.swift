// DownloadSheet.swift — Clean macOS native sheet for selecting and downloading MLX models.

import SwiftUI

struct DownloadSheet: View {
    let recommended: ModelPackage
    @ObservedObject var downloader: ModelDownloader
    @ObservedObject private var l10n = L10n.shared
    let onInstalled: (URL) -> Void
    var onDeleted: ((URL) -> Void)? = nil
    @Environment(\.dismiss) private var dismiss
    @AppStorage("modelDownloadSource") private var source = ModelSource.defaultSource
    @State private var selection: ModelPackage
    @State private var showDeleteConfirm = false
    @State private var deleteError: String?
    @State private var diskVersion = 0

    init(
        recommended: ModelPackage,
        currentDirectory: URL? = nil,
        downloader: ModelDownloader,
        onInstalled: @escaping (URL) -> Void,
        onDeleted: ((URL) -> Void)? = nil
    ) {
        self.recommended = recommended
        self.downloader = downloader
        self.onInstalled = onInstalled
        self.onDeleted = onDeleted
        _selection = State(initialValue: Self.defaultSelection(recommended: recommended, currentDirectory: currentDirectory))
    }

    private static func defaultSelection(recommended: ModelPackage, currentDirectory: URL?) -> ModelPackage {
        if let currentDirectory {
            let target = currentDirectory.standardizedFileURL
            if let current = recommended.orderedChoices.first(where: { $0.directory.standardizedFileURL == target }),
               current.isInstalled {
                return current
            }
        }
        return recommended.orderedChoices.first(where: \.isInstalled) ?? recommended
    }

    var body: some View {
        let _ = diskVersion
        let isInstalled = selection.isInstalled
        let localBytes = selection.localBytes
        let hasLocalFiles = selection.hasLocalFiles

        VStack(spacing: 0) {
            // Header
            HStack(spacing: 10) {
                Image(systemName: "cpu")
                    .font(.system(size: 18, weight: .medium))
                    .foregroundStyle(Color.accentColor)
                VStack(alignment: .leading, spacing: 2) {
                    Text(L10n.s("模型管理", "Model Manager"))
                        .font(.headline)
                    Text(L10n.s("选择或下载本地 MLX 推理模型，全部权重保存在本机", "Choose or download a local MLX model — all weights stay on your Mac"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }
            .padding(.horizontal, 20)
            .padding(.top, 18)
            .padding(.bottom, 12)

            Form {
                Section {
                    Picker(L10n.s("模型版本", "Model Package"), selection: $selection) {
                        ForEach(recommended.orderedChoices, id: \.self) { package in
                            let size = Double(package.totalWeightsBytes) / 1e9
                            let suffix = package == recommended ? L10n.s(" · 推荐", " · Recommended") : ""
                            Text(String(format: "%@ (%.2f GB)%@", package.title, size, suffix))
                                .tag(package)
                        }
                    }
                    .disabled(downloader.isRunning)

                    Picker(L10n.s("下载源", "Mirror"), selection: $source) {
                        ForEach(ModelSource.allCases) { source in
                            Text(source.title).tag(source)
                        }
                    }
                    .disabled(downloader.isRunning)

                    LabeledContent(L10n.s("本地状态", "Status")) {
                        HStack(spacing: 6) {
                            Circle()
                                .fill(isInstalled ? Color.green : (localBytes > 0 ? Color.orange : Color.secondary.opacity(0.4)))
                                .frame(width: 7, height: 7)
                            Text(statusText(isInstalled: isInstalled, localBytes: localBytes))
                                .foregroundStyle(.secondary)
                        }
                    }
                }

                if downloader.isRunning || downloader.progress > 0 || downloader.error != nil || deleteError != nil {
                    Section {
                        if downloader.isRunning || downloader.progress > 0 {
                            VStack(alignment: .leading, spacing: 6) {
                                ProgressView(value: downloader.progress)
                                HStack {
                                    Text(downloader.status)
                                        .monospacedDigit()
                                        .lineLimit(1)
                                    Spacer()
                                    Text(downloader.progress.formatted(.percent.precision(.fractionLength(0))))
                                        .monospacedDigit()
                                }
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            }
                        }
                        if let error = downloader.error ?? deleteError {
                            Text(error)
                                .font(.caption)
                                .foregroundStyle(.red)
                        }
                    }
                }
            }
            .formStyle(.grouped)
            .scrollDisabled(true)

            Divider()

            HStack {
                if !downloader.isRunning && hasLocalFiles {
                    Button(role: .destructive) {
                        showDeleteConfirm = true
                    } label: {
                        Text(isInstalled ? L10n.s("删除模型…", "Delete Model…") : L10n.s("清理缓存…", "Clear Cache…"))
                    }
                }
                Spacer()
                if downloader.isRunning {
                    Button(L10n.s("取消下载", "Cancel")) { downloader.cancel() }
                } else {
                    Button(L10n.s("关闭", "Close")) { dismiss() }
                        .keyboardShortcut(.cancelAction)
                    Button(isInstalled ? L10n.s("使用此模型", "Use Model") : (downloader.progress > 0 ? L10n.s("继续下载", "Resume") : L10n.s("下载模型", "Download"))) {
                        let package = selection
                        let directory = package.directory
                        deleteError = nil
                        if isInstalled {
                            onInstalled(directory)
                            dismiss()
                        } else {
                            Task {
                                if await downloader.download(package, from: source, into: directory) {
                                    onInstalled(directory)
                                    dismiss()
                                }
                            }
                        }
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 12)
        }
        .frame(width: 480)
        .fixedSize(horizontal: false, vertical: true)
        .interactiveDismissDisabled(downloader.isRunning)
        .onAppear {
            deleteError = nil
            downloader.clearFeedback()
        }
        .onChange(of: selection) {
            deleteError = nil
            downloader.clearFeedback()
        }
        .onDisappear { if downloader.isRunning { downloader.cancel() } }
        .alert(
            isInstalled ? L10n.s("删除本地模型？", "Delete Local Model?") : L10n.s("清理下载缓存？", "Clear Download Cache?"),
            isPresented: $showDeleteConfirm
        ) {
            Button(L10n.s("取消", "Cancel"), role: .cancel) {}
            Button(L10n.s("删除", "Delete"), role: .destructive) {
                deleteSelectedModel()
            }
        } message: {
            let formattedSize = ByteCountFormatter.string(fromByteCount: localBytes, countStyle: .file)
            Text(
                isInstalled
                    ? L10n.s(
                        "将删除「\(selection.title)」的本地文件并释放 \(formattedSize) 空间，之后可随时重新下载。",
                        "This will delete local files for \(selection.title) and free \(formattedSize). You can re-download it anytime."
                    )
                    : L10n.s(
                        "将删除「\(selection.title)」的未完成下载缓存并释放 \(formattedSize) 空间。",
                        "This will remove incomplete download files for \(selection.title) and free \(formattedSize)."
                    )
            )
        }
    }

    private func statusText(isInstalled: Bool, localBytes: Int64) -> String {
        if isInstalled {
            let size = ByteCountFormatter.string(fromByteCount: localBytes, countStyle: .file)
            return L10n.s("已下载就绪 · \(size)", "Ready on disk · \(size)")
        } else if localBytes > 0 {
            let size = ByteCountFormatter.string(fromByteCount: localBytes, countStyle: .file)
            return L10n.s("部分下载 · \(size)", "Partial download · \(size)")
        } else {
            return L10n.s("尚未下载", "Not downloaded")
        }
    }

    private func deleteSelectedModel() {
        do {
            let directory = selection.directory
            try selection.deleteLocalFiles()
            deleteError = nil
            downloader.clearFeedback()
            diskVersion += 1
            onDeleted?(directory)
        } catch {
            deleteError = error.localizedDescription
        }
    }
}
