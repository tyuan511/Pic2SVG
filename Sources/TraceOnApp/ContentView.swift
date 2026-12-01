// ContentView.swift — the main window: two Liquid Glass cards over an animated
// aurora, with a floating glass control island at the bottom.

import AppKit
import SwiftUI
import UniformTypeIdentifiers
import TraceOnKit

struct ContentView: View {
    @EnvironmentObject var vm: ConverterViewModel
    @Environment(\.colorScheme) private var scheme
    @State private var dropTargeted = false
    @Namespace private var islandNamespace

    var body: some View {
        ZStack {
            AuroraBackground()

            VStack(spacing: 0) {
                HStack(alignment: .top, spacing: 18) {
                    sourceCard
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    previewCard
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                .padding(.horizontal, 22)
                .padding(.top, 52)
                .padding(.bottom, 10)
                .scaleEffect(dropTargeted ? 0.985 : 1)
                .animation(.spring(duration: 0.35), value: dropTargeted)

                controlIsland
                    .padding(.bottom, 18)
            }
        }
        .onDrop(of: [.image, .fileURL], isTargeted: $dropTargeted) { providers in
            handleDrop(providers)
        }
        .overlay {
            if dropTargeted {
                RoundedRectangle(cornerRadius: 28, style: .continuous)
                    .strokeBorder(
                        AngularGradient(colors: [.cyan, .indigo, .pink, .cyan], center: .center),
                        lineWidth: 3
                    )
                    .background(Color.accentColor.opacity(0.08), in: RoundedRectangle(cornerRadius: 28, style: .continuous))
                    .padding(10)
                    .allowsHitTesting(false)
                    .transition(.opacity)
            }
        }
        .animation(.easeInOut(duration: 0.2), value: dropTargeted)
        .toolbar { toolbarContent }
        .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
        .sheet(isPresented: $vm.showDownloader) {
            DownloadSheet(directory: vm.modelDirectory)
                .environmentObject(vm)
        }
        .alert("出错了", isPresented: Binding(get: { vm.lastError != nil }, set: { if !$0 { vm.lastError = nil } })) {
            Button("好") { vm.lastError = nil }
        } message: { Text(vm.lastError ?? "") }
    }

    // MARK: - Source card

    var sourceCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            ZStack {
                if let image = vm.imageThumbnail {
                    Image(nsImage: image)
                        .resizable()
                        .scaledToFit()
                        .clipShape(CardShape(radius: 16))
                        .shadow(color: .black.opacity(scheme == .dark ? 0.5 : 0.18), radius: 14, y: 6)
                        .overlay {
                            Shimmer(active: vm.phase == .encoding)
                                .clipShape(CardShape(radius: 16))
                        }
                        .transition(.opacity.combined(with: .scale(scale: 0.96)))
                } else {
                    dropHint
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .animation(.spring(duration: 0.45), value: vm.imageURL)

            HStack(spacing: 10) {
                if let url = vm.imageURL {
                    HStack(spacing: 6) {
                        Image(systemName: "photo")
                            .font(.caption)
                        Text(url.lastPathComponent)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                    .font(.caption)
                    .padding(.horizontal, 10).padding(.vertical, 6)
                    .glassPill()
                    .transition(.opacity)
                }
                Spacer(minLength: 0)
                Button { pickImage() } label: { Label("选择", systemImage: "folder") }
                    .glassButtonStyle()
                    .disabled(vm.isBusy)
                Button { pasteImage() } label: { Label("粘贴", systemImage: "doc.on.clipboard") }
                    .glassButtonStyle()
                    .disabled(vm.isBusy)
                    .keyboardShortcut("v", modifiers: [.command, .shift])
            }
            .controlSize(.small)
            .font(.callout)
        }
        .padding(16)
        .liquidGlass(.regular, in: CardShape())
    }

    var dropHint: some View {
        VStack(spacing: 14) {
            ZStack {
                Circle()
                    .fill(
                        RadialGradient(colors: [Color.accentColor.opacity(0.55), .clear],
                                       center: .center, startRadius: 4, endRadius: 90)
                    )
                    .blur(radius: 18)
                Image(systemName: dropTargeted ? "arrow.down.circle.fill" : "square.and.arrow.down.on.square")
                    .font(.system(size: 48, weight: .light))
                    .foregroundStyle(.secondary)
                    .symbolEffect(.variableColor.iterative.reversing, isActive: dropTargeted || vm.isBusy)
                    .symbolEffect(.bounce, value: dropTargeted)
            }
            Text(dropTargeted ? "松手开始转换" : "拖入图片，或粘贴 / 选择文件")
                .font(.title3.weight(.medium))
                .foregroundStyle(.primary)
            Text("图表 · 流程图 · 界面截图 · 线稿 · Logo")
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Preview card

    var previewCard: some View {
        @AppStorage("previewDark") var dark = false
        let streaming = vm.phase == .decoding

        return ZStack(alignment: .top) {
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .fill(dark ? Color(white: 0.11) : Color(white: 0.98))
                .padding(10)

            VStack(spacing: 0) {
                LiquidProgress(value: vm.decodeProgress, active: vm.isBusy)
                    .padding(.horizontal, 26)
                    .padding(.top, 20)
                if let svg = vm.previewSVG {
                    SVGWebView(html: SVGPreview.html(for: svg, dark: dark))
                        .id(dark)
                        .clipShape(CardShape(radius: 16))
                        .padding(.horizontal, 18).padding(.vertical, 12)
                        .transition(.opacity)
                } else {
                    VStack(spacing: 10) {
                        Image(systemName: "doc.richtext")
                            .font(.system(size: 40, weight: .light))
                            .foregroundStyle(.tertiary)
                            .symbolEffect(.pulse, isActive: streaming)
                        Text(streaming ? "等待第一个元素…" : "SVG 会在这里流式呈现")
                            .foregroundStyle(.tertiary)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            .clipShape(CardShape(radius: 18))
            .padding(10)

            StreamingGlow(active: streaming)
                .padding(2)

            HStack {
                if streaming {
                    HStack(spacing: 6) {
                        Image(systemName: "bolt.fill")
                            .foregroundStyle(.tint)
                            .symbolEffect(.variableColor.iterative, isActive: true)
                        Text("\(vm.tokens)")
                            .monospacedDigit()
                            .contentTransition(.numericText(value: Double(vm.tokens)))
                        Text("tokens")
                        Text("·")
                        Text(String(format: "%.0f tok/s", vm.displaySpeed))
                            .monospacedDigit()
                    }
                    .font(.callout.weight(.medium))
                    .padding(.horizontal, 12).padding(.vertical, 7)
                    .glassPill()
                    .animation(.snappy, value: vm.tokens)
                    .transition(.scale(scale: 0.8).combined(with: .opacity))
                }
                Spacer()
                Button { dark.toggle() } label: {
                    Image(systemName: dark ? "sun.max" : "moon")
                        .frame(width: 18, height: 18)
                }
                .glassButtonStyle()
                .controlSize(.small)
                .help("切换预览背景")
            }
            .padding(22)
        }
        .liquidGlass(.regular, in: CardShape())
        .animation(.spring(duration: 0.4), value: streaming)
        .animation(.easeInOut(duration: 0.25), value: vm.previewSVG != nil)
    }

    // MARK: - Control island

    var controlIsland: some View {
        HStack(spacing: 10) {
            // Status
            HStack(spacing: 8) {
                statusSymbol
                statusText
            }
            .padding(.horizontal, 14).padding(.vertical, 10)
            .glassPill()
            .glassElement(id: "status", namespace: islandNamespace)

            if case .done(let stats) = vm.phase {
                HStack(spacing: 10) {
                    Button { copySVG() } label: { Label("复制", systemImage: "doc.on.doc") }
                    Button { saveSVG() } label: { Label("保存", systemImage: "square.and.arrow.down") }
                }
                .glassButtonStyle()
                .controlSize(.small)
                .padding(.horizontal, 10).padding(.vertical, 6)
                .glassPill()
                .glassElement(id: "export", namespace: islandNamespace)
                .transition(.scale(scale: 0.7).combined(with: .opacity))
            }

            // Primary action
            Group {
                if vm.isBusy {
                    Button(role: .destructive) { vm.stop() } label: {
                        Label("停止", systemImage: "stop.fill")
                            .frame(minWidth: 72)
                    }
                    .tint(.red)
                } else {
                    Button { vm.convert() } label: {
                        Label("转换为 SVG", systemImage: "wand.and.stars")
                            .frame(minWidth: 120)
                    }
                    .tint(.accentColor)
                    .keyboardShortcut(.return, modifiers: .command)
                }
            }
            .glassButtonStyle(prominent: true)
            .controlSize(.large)
            .disabled(!vm.isBusy && !vm.canConvert)
            .padding(4)
            .glassElement(id: "primary", namespace: islandNamespace)
        }
        .padding(6)
        .glassUnion(id: "island", namespace: islandNamespace)
        .animation(.spring(duration: 0.45), value: vm.phase)
    }

    @ViewBuilder var statusSymbol: some View {
        switch vm.phase {
        case .idle, .ready:
            Image(systemName: "checkmark.circle")
                .foregroundStyle(.green)
        case .loadingModel:
            Image(systemName: "shippingbox")
                .symbolEffect(.pulse, isActive: true)
        case .encoding:
            Image(systemName: "eye")
                .symbolEffect(.pulse, isActive: true)
        case .decoding:
            Image(systemName: "sparkles")
                .symbolEffect(.variableColor.iterative, isActive: true)
                .foregroundStyle(.purple)
        case .done:
            Image(systemName: "checkmark.seal.fill")
                .foregroundStyle(.green)
                .symbolEffect(.bounce, value: vm.lastStats?.tokens ?? 0)
        case .failed:
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.orange)
        }
    }

    @ViewBuilder var statusText: some View {
        switch vm.phase {
        case .idle: Text("就绪")
        case .ready: Text("就绪")
        case .loadingModel(let msg): Text(msg)
        case .encoding: Text("视觉编码中…")
        case .decoding: Text("生成中")
        case .done(let stats):
            Text(String(format: "完成 · %d tokens · %.1f tok/s", stats.tokens, stats.tokensPerSecond))
                .monospacedDigit()
        case .failed(let msg):
            Text(msg).lineLimit(2).multilineTextAlignment(.leading)
        }
    }

    // MARK: - Toolbar

    @ToolbarContentBuilder var toolbarContent: some ToolbarContent {
        ToolbarItemGroup(placement: .primaryAction) {
            Button { pickImage() } label: { Label("打开图片", systemImage: "folder") }
                .disabled(vm.isBusy)
            Button { vm.showDownloader = true } label: { Label("下载权重", systemImage: "arrow.down.circle") }
            Picker("精度", selection: $vm.precision) {
                Text("INT8").tag(Precision.int8)
                Text("BF16").tag(Precision.bf16)
            }
            .pickerStyle(.segmented)
            .frame(width: 150)
            .disabled(vm.isBusy)
            Menu {
                Button("指定模型目录…") { pickModelDirectory() }
                Button("重新检查") { vm.refreshModelStatus() }
                Divider()
                Button("下载权重…") { vm.showDownloader = true }
            } label: {
                Label(vm.modelStatus, systemImage: "shippingbox")
            }
            .disabled(vm.isBusy)
            SettingsLink { Label("设置", systemImage: "gearshape") }
        }
    }

    // MARK: - Actions

    func handleDrop(_ providers: [NSItemProvider]) -> Bool {
        if let p = providers.first(where: { $0.canLoadObject(ofClass: URL.self) }) {
            p.loadObject(ofClass: URL.self) { obj, _ in
                if let url = obj as? URL, url.isFileURL {
                    DispatchQueue.main.async { vm.loadImage(url); vm.convert() }
                }
            }
            return true
        }
        if let p = providers.first(where: { $0.hasItemConformingToTypeIdentifier("public.image") }) {
            p.loadDataRepresentation(forTypeIdentifier: "public.image") { data, _ in
                if let data { DispatchQueue.main.async { vm.loadImageData(data); vm.convert() } }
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
