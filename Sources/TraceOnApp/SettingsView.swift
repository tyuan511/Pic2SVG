// SettingsView.swift — Native macOS grouped Settings window.

import AppKit
import SwiftUI
import TraceOnKit

struct SettingsView: View {
    @EnvironmentObject var vm: ConverterViewModel
    @State private var showModelSheet = false

    private var modelReady: Bool {
        ModelStore.validate(directory: vm.modelDirectory).missing.isEmpty
    }

    var body: some View {
        Form {
            Section("本地模型") {
                LabeledContent("当前状态") {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(modelReady ? Color.green : Color.orange)
                            .frame(width: 8, height: 8)
                        Text(vm.modelStatus)
                            .foregroundStyle(.primary)
                    }
                }

                LabeledContent("模型目录") {
                    HStack(spacing: 8) {
                        Text(abbreviatedPath(vm.modelDirectory.path))
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .help(vm.modelDirectory.path)

                        Button("更改…") { pickModelDirectory() }
                            .controlSize(.small)
                            .disabled(vm.isBusy)

                        Button {
                            NSWorkspace.shared.open(vm.modelDirectory)
                        } label: {
                            Image(systemName: "folder")
                        }
                        .controlSize(.small)
                        .help("在访达中打开模型目录")
                    }
                }

                if vm.isLegacyModel {
                    Picker("推理精度", selection: $vm.legacyPrecision) {
                        Text("INT4 专家（省显存）").tag(Precision.int4experts)
                        Text("INT8（均衡）").tag(Precision.int8)
                        Text("BF16（原精度）").tag(Precision.bf16)
                    }
                    .disabled(vm.isBusy)
                }

                LabeledContent("本机推荐") {
                    HStack(spacing: 8) {
                        Text(vm.recommendedModel.title)
                            .foregroundStyle(.secondary)
                        Button("下载 / 切换…") {
                            showModelSheet = true
                        }
                        .controlSize(.small)
                        .disabled(vm.isBusy)
                    }
                }
            }

            Section("历史记录") {
                LabeledContent("本地缓存") {
                    HStack(spacing: 8) {
                        Text("\(vm.history.records.count) 条转换记录")
                            .foregroundStyle(.secondary)
                            .monospacedDigit()
                        Button("打开目录") {
                            NSWorkspace.shared.open(vm.history.directory)
                        }
                        .controlSize(.small)
                    }
                }
            }

            Section("关于 TraceOn") {
                LabeledContent("推理内核") {
                    Text("TraceOnKit · Swift + MLX (Metal)")
                        .foregroundStyle(.secondary)
                }
                LabeledContent("基础模型") {
                    Text("baidu/Unlimited-SVG · 3.3B MoE (0.5B 激活)")
                        .foregroundStyle(.secondary)
                }
                LabeledContent("隐私说明") {
                    Text("所有推理均在本机完成，图片不会上传")
                        .foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
        .scrollDisabled(true)
        .frame(width: 520)
        .fixedSize(horizontal: false, vertical: true)
        .sheet(isPresented: $showModelSheet) {
            DownloadSheet(recommended: vm.recommendedModel, downloader: vm.downloader) { directory in
                vm.modelDirectory = directory
                vm.refreshModelStatus()
            }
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
        panel.message = "选择现有的 Unlimited-SVG 模型目录"
        if panel.runModal() == .OK, let url = panel.url {
            vm.modelDirectory = url
            vm.refreshModelStatus()
        }
    }
}
