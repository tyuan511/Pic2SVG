// SettingsView.swift — Native macOS grouped Settings window.

import AppKit
import SwiftUI
import TraceOnKit

struct SettingsView: View {
    @EnvironmentObject var vm: ConverterViewModel
    @ObservedObject private var l10n = L10n.shared
    @State private var showModelSheet = false

    private var modelReady: Bool {
        ModelStore.validate(directory: vm.modelDirectory).missing.isEmpty
    }

    var body: some View {
        Form {
            Section(L10n.s("通用", "General")) {
                Picker(L10n.s("界面语言", "Language"), selection: $l10n.preference) {
                    ForEach(AppLanguage.allCases) { lang in
                        Text(lang.menuTitle).tag(lang)
                    }
                }
                Toggle(L10n.s("打开时及每天自动检查更新", "Check for updates on launch & daily"), isOn: $vm.updater.autoCheckEnabled)
                LabeledContent(L10n.s("当前版本", "Version")) {
                    HStack(spacing: 8) {
                        Text("v\(vm.updater.currentVersion)")
                            .foregroundStyle(.secondary)
                            .monospacedDigit()
                        Button(L10n.s("检查更新…", "Check for Updates…")) {
                            Task { await vm.updater.checkForUpdates(userInitiated: true) }
                        }
                        .controlSize(.small)
                    }
                }
            }

            Section(L10n.s("本地模型", "Local Model")) {
                LabeledContent(L10n.s("当前状态", "Status")) {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(modelReady ? Color.green : Color.orange)
                            .frame(width: 8, height: 8)
                        Text(vm.modelStatus)
                            .foregroundStyle(.primary)
                    }
                }

                LabeledContent(L10n.s("模型目录", "Directory")) {
                    HStack(spacing: 8) {
                        Text(abbreviatedPath(vm.modelDirectory.path))
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .help(vm.modelDirectory.path)

                        Button(L10n.s("更改…", "Change…")) { pickModelDirectory() }
                            .controlSize(.small)
                            .disabled(vm.isBusy)

                        Button {
                            NSWorkspace.shared.open(vm.modelDirectory)
                        } label: {
                            Image(systemName: "folder")
                        }
                        .controlSize(.small)
                        .help(L10n.s("在访达中打开模型目录", "Open model folder in Finder"))
                    }
                }

                if vm.isLegacyModel {
                    Picker(L10n.s("推理精度", "Precision"), selection: $vm.legacyPrecision) {
                        Text(L10n.s("INT4 专家（省显存）", "INT4 Experts (Low Memory)")).tag(Precision.int4experts)
                        Text(L10n.s("INT8（均衡）", "INT8 (Balanced)")).tag(Precision.int8)
                        Text(L10n.s("BF16（原精度）", "BF16 (Full)")).tag(Precision.bf16)
                    }
                    .disabled(vm.isBusy)
                }

                LabeledContent(L10n.s("本机推荐", "Recommended")) {
                    HStack(spacing: 8) {
                        Text(vm.recommendedModel.title)
                            .foregroundStyle(.secondary)
                        Button(L10n.s("管理模型…", "Manage…")) {
                            showModelSheet = true
                        }
                        .controlSize(.small)
                        .disabled(vm.isBusy)
                    }
                }
            }

            Section(L10n.s("历史记录", "History")) {
                LabeledContent(L10n.s("本地缓存", "Local Cache")) {
                    HStack(spacing: 8) {
                        Text(L10n.s("\(vm.history.records.count) 条转换记录", "\(vm.history.records.count) conversions"))
                            .foregroundStyle(.secondary)
                            .monospacedDigit()
                        Button(L10n.s("打开目录", "Open Folder")) {
                            NSWorkspace.shared.open(vm.history.directory)
                        }
                        .controlSize(.small)
                    }
                }
            }

            Section(L10n.s("关于 TraceOn", "About TraceOn")) {
                LabeledContent(L10n.s("推理内核", "Engine")) {
                    Text("TraceOnKit · Swift + MLX (Metal)")
                        .foregroundStyle(.secondary)
                }
                LabeledContent(L10n.s("基础模型", "Base Model")) {
                    Text(L10n.s("baidu/Unlimited-SVG · 3.3B MoE (0.5B 激活)", "baidu/Unlimited-SVG · 3.3B MoE (0.5B active)"))
                        .foregroundStyle(.secondary)
                }
                LabeledContent(L10n.s("隐私说明", "Privacy")) {
                    Text(L10n.s("所有推理均在本机完成，图片不会上传", "All inference runs locally; images never leave your Mac"))
                        .foregroundStyle(.secondary)
                }
                LabeledContent("GitHub") {
                    HStack(spacing: 8) {
                        Link("tyuan511/traceon", destination: URL(string: "https://github.com/tyuan511/traceon")!)
                            .font(.system(size: 12))
                        Button {
                            NSWorkspace.shared.open(URL(string: "https://github.com/tyuan511/traceon")!)
                        } label: {
                            Label(L10n.s("去点 Star", "Star on GitHub"), systemImage: "star.fill")
                        }
                        .controlSize(.small)
                    }
                }
            }
        }
        .formStyle(.grouped)
        .scrollDisabled(true)
        .frame(width: 520)
        .fixedSize(horizontal: false, vertical: true)
        .sheet(isPresented: $showModelSheet) {
            DownloadSheet(
                recommended: vm.recommendedModel,
                currentDirectory: vm.modelDirectory,
                downloader: vm.downloader,
                onInstalled: { directory in
                    vm.modelDirectory = directory
                    vm.refreshModelStatus()
                },
                onDeleted: { directory in
                    vm.handleModelDeleted(at: directory)
                }
            )
        }
    }

    private func abbreviatedPath(_ path: String) -> String {
        let home = NSHomeDirectory()
        if path.hasPrefix(home) {
            return "~" + path.dropFirst(home.count)
        }
        return path
    }

    private func pickModelDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.message = L10n.s("选择现有的 Unlimited-SVG 模型目录", "Select an existing Unlimited-SVG model directory")
        if panel.runModal() == .OK, let url = panel.url {
            vm.modelDirectory = url
            vm.refreshModelStatus()
        }
    }
}
