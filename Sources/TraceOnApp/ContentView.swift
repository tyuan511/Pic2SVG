// ContentView.swift — main window: source image on the left, streaming SVG
// preview on the right, status strip at the bottom.

import AppKit
import SwiftUI
import UniformTypeIdentifiers
import TraceOnKit

struct ContentView: View {
    @EnvironmentObject var vm: ConverterViewModel
    @State private var dropTargeted = false

    var body: some View {
        VStack(spacing: 0) {
            HSplitView {
                sourcePane
                    .frame(minWidth: 300, maxWidth: 460, minHeight: 400)
                previewPane
                    .frame(minWidth: 420, minHeight: 400)
            }
            statusBar
        }
        .background(Color(NSColor.windowBackgroundColor))
        .onDrop(of: [.image, .fileURL], isTargeted: $dropTargeted) { providers in
            handleDrop(providers)
        }
        .overlay {
            if dropTargeted {
                RoundedRectangle(cornerRadius: 16)
                    .strokeBorder(Color.accentColor, lineWidth: 4)
                    .background(Color.accentColor.opacity(0.08))
                    .padding(8)
                    .allowsHitTesting(false)
            }
        }
        .sheet(isPresented: $vm.showDownloader) {
            DownloadSheet(directory: vm.modelDirectory)
                .environmentObject(vm)
        }
        .alert("出错了", isPresented: Binding(get: { vm.lastError != nil }, set: { if !$0 { vm.lastError = nil } })) {
            Button("好") { vm.lastError = nil }
        } message: { Text(vm.lastError ?? "") }
    }

    // MARK: Source

    var sourcePane: some View {
        VStack(alignment: .leading, spacing: 12) {
            ZStack {
                if let image = vm.imageThumbnail {
                    Image(nsImage: image)
                        .resizable()
                        .scaledToFit()
                        .cornerRadius(8)
                        .shadow(radius: 4)
                } else {
                    dropHint
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(RoundedRectangle(cornerRadius: 10).fill(Color(NSColor.controlBackgroundColor)))

            HStack {
                Button { pickImage() } label: { Label("选择图片", systemImage: "photo") }
                    .disabled(vm.isBusy)
                Button { pasteImage() } label: { Label("粘贴", systemImage: "doc.on.clipboard") }
                    .disabled(vm.isBusy)
                Spacer()
                if vm.isBusy {
                    Button("停止", role: .destructive) { vm.stop() }
                } else {
                    Button { vm.convert() } label: {
                        Label("转换为 SVG", systemImage: "wand.and.stars")
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(!vm.canConvert)
                }
            }
            if let url = vm.imageURL {
                Text(url.lastPathComponent)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        }
        .padding(16)
    }

    var dropHint: some View {
        VStack(spacing: 10) {
            Image(systemName: "square.and.arrow.down.on.square")
                .font(.system(size: 40, weight: .light))
                .foregroundStyle(.secondary)
            Text("拖入图片、粘贴（⌘V）或选择文件")
                .foregroundStyle(.secondary)
            Text("图表 · 流程图 · 界面截图 · 线稿 · Logo")
                .font(.caption)
                .foregroundStyle(.tertiary)
        }
    }

    // MARK: Preview

    var previewPane: some View {
        VStack(spacing: 0) {
            SVGPreview(svgText: previewSVG, rawText: vm.rawText, isStreaming: vm.isBusy)
            controls
        }
    }

    var previewSVG: String? {
        if let svg = vm.svgText { return svg }
        if vm.isBusy, !vm.rawText.isEmpty { return SVGExtract.partialPreview(from: vm.rawText) }
        return nil
    }

    var controls: some View {
        HStack(spacing: 12) {
            if case .done = vm.phase {
                Button { copySVG() } label: { Label("复制 SVG", systemImage: "doc.on.doc") }
                Button { saveSVG() } label: { Label("保存…", systemImage: "square.and.arrow.down") }
                    .buttonStyle(.borderedProminent)
            }
            Spacer()
            modelMenu
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Color(NSColor.controlBackgroundColor))
    }

    var modelMenu: some View {
        Menu {
            Button("指定模型目录…") { pickModelDirectory() }
            Button("重新检查") { vm.refreshModelStatus() }
            Divider()
            Button("下载权重（Hugging Face）") { vm.showDownloader = true }
        } label: {
            Label(vm.modelStatus, systemImage: "shippingbox")
                .font(.caption)
        }
        .menuStyle(.borderlessButton)
        .fixedSize()
    }

    // MARK: Status bar

    var statusBar: some View {
        HStack(spacing: 16) {
            switch vm.phase {
            case .idle, .ready:
                Label("就绪", systemImage: "checkmark.circle")
            case .loadingModel(let msg):
                ProgressView().controlSize(.small)
                Text(msg)
            case .encoding:
                ProgressView().controlSize(.small)
                Text("视觉编码中…")
            case .decoding:
                ProgressView().controlSize(.small)
                Text("生成中 · \(vm.rawText.count) 字符 · \(String(format: "%.0f", vm.tokensPerSecond)) tok/s")
            case .done(let stats):
                Label(String(format: "完成 · %.1f tok/s", stats.tokensPerSecond), systemImage: "checkmark.seal")
            case .failed(let msg):
                Label(msg, systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
            }
            Spacer()
            Text("纯 Swift · MLX Metal 推理 · 全程本地")
                .font(.caption)
                .foregroundStyle(.tertiary)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(Color(NSColor.controlBackgroundColor))
        .font(.callout)
    }

    // MARK: Actions

    func handleDrop(_ providers: [NSItemProvider]) -> Bool {
        if let p = providers.first(where: { $0.canLoadObject(ofClass: URL.self) }) {
            p.loadObject(ofClass: URL.self) { obj, _ in
                if let url = obj as? URL, url.isFileURL {
                    DispatchQueue.main.async { vm.loadImage(url) }
                }
            }
            return true
        }
        if let p = providers.first(where: { $0.hasItemConformingToTypeIdentifier("public.image") }) {
            p.loadDataRepresentation(forTypeIdentifier: "public.image") { data, _ in
                if let data { DispatchQueue.main.async { vm.loadImageData(data) } }
            }
            return true
        }
        return false
    }

    func pickImage() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg, .tiff, .bmp, .gif, .webP, .heic]
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url { vm.loadImage(url) }
    }

    func pasteImage() {
        if !vm.paste(NSPasteboard.general) {
            vm.lastError = "剪贴板里没有图片"
        }
    }

    func pickModelDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.prompt = "选择包含 model-00001-of-000001.safetensors 的目录"
        if panel.runModal() == .OK, let url = panel.url {
            vm.modelDirectory = url
            vm.refreshModelStatus()
        }
    }

    func saveSVG() {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.svg]
        panel.nameFieldStringValue = (vm.imageURL?.deletingPathExtension().lastPathComponent ?? "traceon") + ".svg"
        if panel.runModal() == .OK, let url = panel.url {
            do { try vm.saveSVG(to: url) } catch { vm.lastError = error.localizedDescription }
        }
    }

    func copySVG() { vm.copySVG() }
}

#Preview { ContentView().environmentObject(ConverterViewModel()) }
