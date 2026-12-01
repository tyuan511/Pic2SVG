// SettingsView.swift — model location and runtime options.

import SwiftUI
import TraceOnKit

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
            Section("精度") {
                Picker("推理精度", selection: $vm.precision) {
                    Text("INT8（推荐 · 快 2 倍 · 约 5 GB）").tag(Precision.int8)
                    Text("BF16（最高保真 · 约 8 GB）").tag(Precision.bf16)
                }
                Text("INT8 会在首次使用时把语言模型量化并缓存到模型目录下的 traceon-int8 文件夹（约 3.7 GB），之后加载只需 2 秒。视觉编码器始终为 BF16。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Section("关于") {
                LabeledContent("内核") { Text("TraceOnKit · Swift + MLX (Metal)") }
                LabeledContent("模型") { Text("baidu/Unlimited-SVG · 3.3B MoE · 0.5B 激活") }
                LabeledContent("内存占用") { Text(vm.precision == .int8 ? "INT8 约 5–6 GB 统一内存" : "BF16 约 8 GB 统一内存") }
                Text("所有推理均在本机完成，图片不会上传。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding()
    }
}
