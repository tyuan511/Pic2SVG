// SettingsView.swift — model location and runtime options.

import SwiftUI

struct SettingsView: View {
    @EnvironmentObject var vm: ConverterViewModel

    var body: some View {
        Form {
            Section("模型") {
                HStack {
                    Text(vm.modelDirectory.path)
                        .font(.system(size: 11, design: .monospaced))
                        .lineLimit(2)
                        .textSelection(.enabled)
                    Button("选择…") {
                        let panel = NSOpenPanel()
                        panel.canChooseFiles = false
                        panel.canChooseDirectories = true
                        panel.canCreateDirectories = true
                        if panel.runModal() == .OK, let url = panel.url {
                            vm.modelDirectory = url
                            vm.refreshModelStatus()
                        }
                    }
                }
                Text(vm.modelStatus)
                    .foregroundStyle(.secondary)
            }
            Section("关于") {
                LabeledContent("内核") { Text("TraceOnKit · Swift + MLX (Metal)") }
                LabeledContent("模型") { Text("baidu/Unlimited-SVG · 3.3B MoE · 0.5B 激活") }
                LabeledContent("内存占用") { Text("BF16 约 8 GB 统一内存") }
                Text("所有推理均在本机完成，图片不会上传。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding()
    }
}
