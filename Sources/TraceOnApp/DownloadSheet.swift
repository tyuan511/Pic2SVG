// DownloadSheet.swift — Clean macOS native sheet for selecting and downloading MLX models.

import SwiftUI

struct DownloadSheet: View {
    let recommended: ModelPackage
    @ObservedObject var downloader: ModelDownloader
    let onInstalled: (URL) -> Void
    @Environment(\.dismiss) private var dismiss
    @AppStorage("modelDownloadSource") private var source = ModelSource.defaultSource
    @State private var selection: ModelPackage

    init(recommended: ModelPackage, downloader: ModelDownloader, onInstalled: @escaping (URL) -> Void) {
        self.recommended = recommended
        self.downloader = downloader
        self.onInstalled = onInstalled
        _selection = State(initialValue: recommended)
    }

    var body: some View {
        let isInstalled = selection.isInstalled

        VStack(spacing: 0) {
            // Header
            HStack(spacing: 10) {
                Image(systemName: "cpu")
                    .font(.system(size: 18, weight: .medium))
                    .foregroundStyle(Color.accentColor)
                VStack(alignment: .leading, spacing: 2) {
                    Text("模型管理")
                        .font(.headline)
                    Text("选择或下载本地 MLX 推理模型，全部权重保存在本机")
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
                    Picker("模型版本", selection: $selection) {
                        ForEach(recommended.orderedChoices, id: \.self) { package in
                            let size = Double(package.weights.bytes) / 1e9
                            let suffix = package == recommended ? " · 推荐" : ""
                            Text(String(format: "%@ (%.2f GB)%@", package.title, size, suffix))
                                .tag(package)
                        }
                    }
                    .disabled(downloader.isRunning)

                    Picker("下载源", selection: $source) {
                        ForEach(ModelSource.allCases) { source in
                            Text(source.title).tag(source)
                        }
                    }
                    .disabled(downloader.isRunning)

                    LabeledContent("本地状态") {
                        HStack(spacing: 6) {
                            Circle()
                                .fill(isInstalled ? Color.green : Color.secondary.opacity(0.4))
                                .frame(width: 7, height: 7)
                            Text(isInstalled ? "已下载就绪" : "尚未下载")
                                .foregroundStyle(.secondary)
                        }
                    }
                }

                if downloader.isRunning || downloader.progress > 0 || downloader.error != nil {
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
                        if let error = downloader.error {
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
                Spacer()
                if downloader.isRunning {
                    Button("取消下载") { downloader.cancel() }
                } else {
                    Button("关闭") { dismiss() }
                        .keyboardShortcut(.cancelAction)
                    Button(isInstalled ? "使用此模型" : (downloader.progress > 0 ? "继续下载" : "下载模型")) {
                        let package = selection
                        let directory = package.directory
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
        .onAppear { downloader.clearFeedback() }
        .onChange(of: selection) { downloader.clearFeedback() }
        .onDisappear { if downloader.isRunning { downloader.cancel() } }
    }
}
