// DownloadSheet.swift — first-run model download with resumable progress.

import SwiftUI

struct DownloadSheet: View {
    let directory: URL
    @EnvironmentObject var vm: ConverterViewModel
    @Environment(\.dismiss) private var dismiss
    @State private var useMirror = false
    @State private var running = false

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("下载 Unlimited-SVG 权重")
                .font(.title2.bold())
            Text("模型来自 baidu/Unlimited-SVG（MIT 许可），约 6.7 GB，保存到：")
                .font(.callout)
                .foregroundStyle(.secondary)
            Text(directory.path)
                .font(.system(size: 11, design: .monospaced))
                .textSelection(.enabled)
                .foregroundStyle(.secondary)

            Toggle("使用 ModelScope 镜像（国内更快）", isOn: $useMirror)
                .disabled(running)

            if running || vm.downloader.progress > 0 {
                ProgressView(value: vm.downloader.progress)
                    .progressViewStyle(.linear)
                HStack {
                    Text(vm.downloader.status)
                    Spacer()
                    Text(String(format: "%.0f%%", vm.downloader.progress * 100))
                }
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            if let err = vm.downloader.error {
                Text("下载出错：\(err)（可点击继续，支持断点续传）")
                    .font(.caption)
                    .foregroundStyle(.red)
            }

            HStack {
                if running {
                    Button("取消") {
                        vm.downloader.cancel()
                        running = false
                    }
                }
                Spacer()
                Button("关闭") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button(running ? "下载中…" : (vm.downloader.progress > 0 ? "继续" : "下载")) {
                    running = true
                    Task {
                        let ok = await vm.downloader.download(into: directory, useMirror: useMirror)
                        running = false
                        if ok {
                            vm.refreshModelStatus()
                            dismiss()
                        }
                    }
                }
                .glassButtonStyle(prominent: true)
                .disabled(running)
            }
        }
        .padding(24)
        .frame(width: 520)
        .onReceive(vm.downloader.$isRunning) { running = $0 }
    }
}
