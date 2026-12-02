// UpdateSheet.swift — Software update prompt and progress sheet.

import SwiftUI

struct UpdateSheet: View {
    @ObservedObject var updater: UpdateManager
    @ObservedObject private var l10n = L10n.shared
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: "arrow.down.circle.fill")
                    .font(.system(size: 32))
                    .foregroundStyle(Color.accentColor)

                VStack(alignment: .leading, spacing: 3) {
                    Text(headerTitle)
                        .font(.headline)
                    Text(L10n.s("当前版本：v\(updater.currentVersion)", "Current version: v\(updater.currentVersion)"))
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }

            contentBody

            HStack {
                footerButtons
            }
        }
        .padding(20)
        .frame(width: 460)
    }

    private var headerTitle: String {
        switch updater.state {
        case .checking:
            return L10n.s("正在检查更新…", "Checking for Updates…")
        case .upToDate:
            return L10n.s("已是最新版本", "You're Up to Date")
        case .available(let release):
            return L10n.s("发现新版本 \(release.tagName)", "New Version \(release.tagName) Available")
        case .downloading:
            return L10n.s("正在下载更新…", "Downloading Update…")
        case .installing:
            return L10n.s("正在安装并重启…", "Installing & Relaunching…")
        case .failed:
            return L10n.s("检查更新失败", "Update Failed")
        case .idle:
            return L10n.s("软件更新", "Software Update")
        }
    }

    @ViewBuilder
    private var contentBody: some View {
        switch updater.state {
        case .checking:
            HStack(spacing: 10) {
                ProgressView().controlSize(.small)
                Text(L10n.s("正在连接 GitHub Releases…", "Connecting to GitHub Releases…"))
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            .padding(.vertical, 12)

        case .upToDate:
            Text(L10n.s("当前 TraceOn (v\(updater.currentVersion)) 已是最新发布版本。", "TraceOn (v\(updater.currentVersion)) is the latest available version."))
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .padding(.vertical, 6)

        case .available(let release):
            VStack(alignment: .leading, spacing: 8) {
                if !release.body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    ScrollView {
                        Text(release.body)
                            .font(.system(size: 12))
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                            .padding(10)
                    }
                    .frame(height: 180)
                    .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
                }
                if let asset = release.dmgAsset {
                    let sizeText = ByteCountFormatter.string(fromByteCount: asset.size, countStyle: .file)
                    Text(L10n.s("安装包：\(asset.name)（\(sizeText)）", "Package: \(asset.name) (\(sizeText))"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

        case .downloading(let progress, let received, let total):
            VStack(alignment: .leading, spacing: 8) {
                ProgressView(value: progress)
                HStack {
                    let recStr = ByteCountFormatter.string(fromByteCount: received, countStyle: .file)
                    let totStr = total > 0 ? ByteCountFormatter.string(fromByteCount: total, countStyle: .file) : "—"
                    Text("\(recStr) / \(totStr)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                    Spacer()
                    Text("\(Int(progress * 100))%")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                }
            }
            .padding(.vertical, 8)

        case .installing:
            HStack(spacing: 10) {
                ProgressView().controlSize(.small)
                Text(L10n.s("正在解压并替换应用，即将自动重启…", "Extracting and replacing app, relaunching shortly…"))
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            .padding(.vertical, 12)

        case .failed(let message):
            Text(message)
                .font(.subheadline)
                .foregroundStyle(.red)
                .padding(.vertical, 6)

        case .idle:
            EmptyView()
        }
    }

    @ViewBuilder
    private var footerButtons: some View {
        switch updater.state {
        case .available(let release):
            Button(L10n.s("跳过此版本", "Skip This Version")) {
                updater.skipVersion(release)
            }
            Spacer()
            Button(L10n.s("稍后提醒", "Later")) {
                dismiss()
            }
            .keyboardShortcut(.cancelAction)
            Button(L10n.s("立即更新", "Update Now")) {
                updater.installUpdate(release)
            }
            .buttonStyle(.borderedProminent)
            .keyboardShortcut(.defaultAction)

        case .downloading:
            Spacer()
            Button(L10n.s("取消", "Cancel")) {
                updater.cancelDownload()
                dismiss()
            }
            .keyboardShortcut(.cancelAction)

        case .checking, .installing:
            Spacer()
            Button(L10n.s("关闭", "Close")) {
                dismiss()
            }
            .disabled(updater.state == .installing)

        case .upToDate, .failed, .idle:
            Spacer()
            if case .failed = updater.state {
                Button(L10n.s("重试", "Retry")) {
                    Task { await updater.checkForUpdates(userInitiated: true) }
                }
            }
            Button(L10n.s("好", "OK")) {
                dismiss()
            }
            .buttonStyle(.borderedProminent)
            .keyboardShortcut(.defaultAction)
        }
    }
}
