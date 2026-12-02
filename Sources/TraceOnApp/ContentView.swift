// ContentView.swift — Focused, lightweight macOS Image-to-SVG converter
// with on-demand History & Layers drawers and a floating quick-edit bar.

import AppKit
import SwiftUI
import TraceOnKit
import UniformTypeIdentifiers

struct ContentView: View {
    @EnvironmentObject var vm: ConverterViewModel
    @Environment(\.colorScheme) private var scheme
    @State private var dropTargeted = false
    @State private var copiedFlash = false

    private var shouldShowLayersPanel: Bool {
        vm.showLayers && !vm.svgDoc.isEmpty && !vm.isBusy && vm.canvasMode != .code
    }

    var body: some View {
        HStack(spacing: 0) {
            mainStage
                .frame(maxWidth: .infinity, maxHeight: .infinity)

            if shouldShowLayersPanel {
                Divider()
                LayersDrawerView(doc: vm.svgDoc) {
                    withAnimation(.easeInOut(duration: 0.18)) { vm.showLayers = false }
                }
                .frame(width: 232)
                .transition(.move(edge: .trailing))
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .onDrop(of: [.image, .fileURL], isTargeted: $dropTargeted) { providers in
            handleDrop(providers)
        }
        .overlay {
            if dropTargeted {
                ZStack {
                    Color.accentColor.opacity(0.08)
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 2, dash: [8, 5]))
                        .padding(14)
                    VStack(spacing: 6) {
                        Image(systemName: "arrow.down.doc")
                            .font(.system(size: 30, weight: .medium))
                            .foregroundStyle(Color.accentColor)
                        Text("松手导入并转换")
                            .font(.headline)
                    }
                    .padding(.horizontal, 22)
                    .padding(.vertical, 14)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
                .allowsHitTesting(false)
            }
        }
        .animation(.easeInOut(duration: 0.16), value: dropTargeted)
        .navigationTitle(vm.hasAnyDocument ? vm.documentTitle : "TraceOn")
        .toolbar { toolbarContent }
        .sheet(isPresented: $vm.showDownloader) {
            DownloadSheet(recommended: vm.recommendedModel, downloader: vm.downloader) { directory in
                vm.modelDirectory = directory
                vm.refreshModelStatus()
            }
        }
        .alert("提示", isPresented: Binding(get: { vm.lastError != nil }, set: { if !$0 { vm.lastError = nil } })) {
            Button("好") { vm.lastError = nil }
        } message: {
            Text(vm.lastError ?? "")
        }
    }

    // MARK: - Main Canvas Stage

    private var mainStage: some View {
        ZStack {
            if !vm.hasAnyDocument {
                welcomeView
            } else if vm.canvasMode == .code && !vm.svgDoc.isEmpty {
                CodeEditorView(doc: vm.svgDoc)
            } else {
                SVGCanvasView(
                    svgContent: vm.activeCanvasSVG,
                    svgRevision: vm.svgDoc.revision,
                    isStreaming: vm.isBusy,
                    sourceImageDataURL: vm.sourceImageDataURL,
                    canvasWidth: vm.activeCanvasWidth,
                    canvasHeight: vm.activeCanvasHeight,
                    mode: vm.canvasMode == .code ? .svg : vm.canvasMode,
                    compareStyle: vm.compareStyle,
                    overlayOpacity: vm.overlayOpacity,
                    background: vm.canvasBackground,
                    isDarkChrome: scheme == .dark,
                    selectedNodeID: vm.svgDoc.selectedNodeID,
                    hoveredNodeID: vm.svgDoc.hoveredNodeID,
                    controller: vm.canvasController,
                    onSelectNode: { id in vm.svgDoc.selectedNodeID = id },
                    onHoverNode: { id in vm.svgDoc.hoveredNodeID = id },
                    onMoveNode: { id, dx, dy in vm.svgDoc.translateNode(nodeID: id, deltaX: dx, deltaY: dy) }
                )

                // Top streaming pill while generating
                if vm.isBusy {
                    VStack {
                        streamingPill
                            .padding(.top, 14)
                        Spacer()
                    }
                }

                // Bottom floating minimal control bar
                VStack {
                    Spacer()
                    bottomFloatingBar
                        .padding(.horizontal, 16)
                        .padding(.bottom, 16)
                }
            }
        }
    }

    // MARK: - Welcome Empty State

    private var welcomeView: some View {
        VStack(spacing: 24) {
            // Clean centered drop card
            VStack(spacing: 20) {
                VStack(spacing: 10) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .fill(Color.accentColor.opacity(scheme == .dark ? 0.16 : 0.10))
                            .frame(width: 52, height: 52)
                        Image(systemName: "wand.and.stars")
                            .font(.system(size: 22, weight: .medium))
                            .foregroundStyle(Color.accentColor)
                    }

                    Text("将图片转换为可编辑的 SVG")
                        .font(.system(size: 18, weight: .semibold))
                        .padding(.top, 2)

                    Text("拖入图表、流程图、Logo 或截图，本地 AI 一键生成矢量图")
                        .font(.system(size: 13))
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }

                HStack(spacing: 10) {
                    Button { vm.openWithPanel() } label: {
                        Label("选择图片", systemImage: "photo.on.rectangle")
                            .padding(.horizontal, 6)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)

                    Button { vm.pasteFromClipboard() } label: {
                        Label("粘贴", systemImage: "doc.on.clipboard")
                            .padding(.horizontal, 6)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.large)
                }

                Text("支持 PNG · JPG · WebP · HEIC，也可直接拖入已有 SVG 编辑")
                    .font(.system(size: 11))
                    .foregroundStyle(.tertiary)
            }
            .padding(.horizontal, 40)
            .padding(.vertical, 34)
            .frame(maxWidth: 520)
            .background(
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .fill(scheme == .dark ? Color(white: 0.16) : Color(nsColor: .controlBackgroundColor))
                    .shadow(color: .black.opacity(scheme == .dark ? 0.25 : 0.05), radius: 12, y: 3)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .strokeBorder(
                        Color(nsColor: .separatorColor).opacity(scheme == .dark ? 0.55 : 0.7),
                        style: StrokeStyle(lineWidth: 1, dash: [6, 5])
                    )
            )

            if !vm.history.sortedRecords.isEmpty {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("最近记录")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(.secondary)
                        Spacer()
                        if vm.history.sortedRecords.count > 4 {
                            Button("查看全部") {
                                withAnimation(.easeInOut(duration: 0.18)) { vm.showHistory = true }
                            }
                            .font(.system(size: 11.5))
                            .buttonStyle(.plain)
                            .foregroundStyle(Color.accentColor)
                        }
                    }

                    HStack(spacing: 10) {
                        ForEach(vm.history.sortedRecords.prefix(4)) { rec in
                            Button {
                                vm.openHistoryRecord(rec)
                            } label: {
                                VStack(alignment: .leading, spacing: 6) {
                                    ZStack {
                                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                                            .fill(scheme == .dark ? Color(white: 0.13) : Color.white)
                                        if let img = vm.history.thumbnail(for: rec) {
                                            Image(nsImage: img)
                                                .resizable()
                                                .scaledToFit()
                                                .padding(3)
                                        } else {
                                            VStack(spacing: 3) {
                                                Image(systemName: "scribble.variable")
                                                    .font(.system(size: 17, weight: .light))
                                                    .foregroundStyle(.secondary)
                                                Text("SVG")
                                                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                                    .foregroundStyle(.tertiary)
                                            }
                                        }
                                    }
                                    .frame(width: 108, height: 68)
                                    .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                                            .strokeBorder(Color(nsColor: .separatorColor).opacity(0.4), lineWidth: 0.5)
                                    )

                                    VStack(alignment: .leading, spacing: 1) {
                                        Text(rec.title)
                                            .font(.system(size: 11.5, weight: .medium))
                                            .lineLimit(1)
                                            .foregroundStyle(.primary)
                                        Text("\(rec.elementCount) 图层")
                                            .font(.system(size: 10))
                                            .foregroundStyle(.secondary)
                                    }
                                }
                                .frame(width: 108)
                                .padding(7)
                                .background(
                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                        .fill(scheme == .dark ? Color(white: 0.16) : Color(nsColor: .controlBackgroundColor))
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                        .strokeBorder(Color(nsColor: .separatorColor).opacity(0.6), lineWidth: 0.5)
                                )
                            }
                            .buttonStyle(.plain)
                        }
                        Spacer(minLength: 0)
                    }
                }
                .frame(maxWidth: 520)
            }
        }
        .padding(32)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    // MARK: - Streaming HUD

    private var streamingPill: some View {
        HStack(spacing: 10) {
            ProgressView()
                .controlSize(.small)
                .scaleEffect(0.75)

            if vm.phase == .encoding {
                Text("分析图片中…")
                    .font(.system(size: 12, weight: .medium))
            } else {
                Text("生成中")
                    .font(.system(size: 12, weight: .medium))
                if let prog = vm.decodeProgress {
                    ProgressView(value: prog)
                        .frame(width: 68)
                        .controlSize(.small)
                }
                Text("\(vm.tokens) tok")
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundStyle(.secondary)
            }

            Divider().frame(height: 14)

            Button("停止") { vm.stop() }
                .buttonStyle(.plain)
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(.red)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 7)
        .background(.regularMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
        .shadow(color: .black.opacity(0.1), radius: 8, y: 2)
    }

    // MARK: - Bottom Floating Quick Bar

    @ViewBuilder
    private var bottomFloatingBar: some View {
        if vm.isBusy {
            EmptyView()
        } else if vm.svgDoc.isEmpty && vm.imageThumbnail != nil {
            // Pre-conversion bar
            HStack(spacing: 12) {
                Text("已选择图片")
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
                Button("换一张") { vm.openWithPanel() }
                    .controlSize(.small)
                Button {
                    vm.convert()
                } label: {
                    Label("转换为 SVG", systemImage: "wand.and.stars")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(.regularMaterial, in: Capsule())
            .overlay(Capsule().strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
            .shadow(color: .black.opacity(0.1), radius: 10, y: 3)
        } else if !vm.svgDoc.isEmpty {
            if let selected = vm.svgDoc.selectedNode, selected.tag != "svg", vm.canvasMode == .svg {
                // Contextual Quick-Edit bar for the clicked SVG element
                QuickElementEditBar(doc: vm.svgDoc, node: selected)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            } else {
                // Clean default result bar
                defaultResultBar
                    .transition(.opacity)
            }
        }
    }

    private var defaultResultBar: some View {
        HStack(spacing: 10) {
            // Compare style toggle (only in compare mode)
            if vm.canvasMode == .compare && vm.imageThumbnail != nil {
                Picker("", selection: $vm.compareStyle) {
                    ForEach(CompareStyle.allCases) { st in
                        Text(st.title).tag(st)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.small)
                .frame(width: 96)

                if vm.compareStyle == .overlay {
                    Slider(value: $vm.overlayOpacity, in: 0...1)
                        .controlSize(.mini)
                        .frame(width: 72)
                }

                Divider().frame(height: 14)
            }

            // Cycle background (checkerboard -> light -> dark)
            Button {
                let all = CanvasBackground.allCases
                if let idx = all.firstIndex(of: vm.canvasBackground) {
                    vm.canvasBackground = all[(idx + 1) % all.count]
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: vm.canvasBackground.icon)
                        .font(.system(size: 11.5))
                    Text(vm.canvasBackground.title)
                        .font(.system(size: 11))
                }
                .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("切换画板底色")

            Divider().frame(height: 14)

            // Center / Fit + Zoom readout
            QuickZoomReadout(controller: vm.canvasController)

            if vm.svgDoc.canUndo {
                Divider().frame(height: 14)
                Button { vm.svgDoc.undo() } label: {
                    Image(systemName: "arrow.uturn.backward")
                        .font(.system(size: 11.5))
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.plain)
                .help("撤销 (⌘Z)")
            }

            Divider().frame(height: 14)

            // Quick copy
            Button {
                vm.copySVG()
                copiedFlash = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copiedFlash = false }
            } label: {
                Label(copiedFlash ? "已复制" : "复制", systemImage: copiedFlash ? "checkmark" : "doc.on.doc")
                    .font(.system(size: 11.5, weight: .medium))
            }
            .buttonStyle(.plain)
            .foregroundStyle(copiedFlash ? .green : .primary)
            .help("复制 SVG 代码")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 6)
        .background(.regularMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
        .shadow(color: .black.opacity(0.1), radius: 10, y: 3)
    }

    // MARK: - Minimal Toolbar

    @ToolbarContentBuilder
    private var toolbarContent: some ToolbarContent {
        ToolbarItemGroup(placement: .navigation) {
            Button {
                vm.showHistory.toggle()
            } label: {
                Label("历史", systemImage: "clock.arrow.circlepath")
            }
            .help("历史记录 (⌘⌥H)")
            .popover(isPresented: $vm.showHistory, arrowEdge: .bottom) {
                HistoryPopoverView(history: vm.history) {
                    vm.showHistory = false
                }
                .environmentObject(vm)
            }

            Button { vm.openWithPanel() } label: {
                Label("打开", systemImage: "plus")
            }
            .disabled(vm.isBusy)
            .help("打开图片或 SVG (⌘O)")
        }

        ToolbarItem(placement: .principal) {
            if !vm.svgDoc.isEmpty && !vm.isBusy {
                Picker("视图", selection: $vm.canvasMode) {
                    Text("结果").tag(CanvasMode.svg)
                    if vm.imageThumbnail != nil {
                        Text("对比").tag(CanvasMode.compare)
                    }
                    Text("代码").tag(CanvasMode.code)
                }
                .pickerStyle(.segmented)
                .frame(width: vm.imageThumbnail != nil ? 174 : 120)
            }
        }

        ToolbarItemGroup(placement: .primaryAction) {
            Menu {
                Text("当前模型：\(vm.modelStatus)")
                Divider()
                Button("切换 / 下载模型…") { vm.showDownloader = true }
                Button("指定模型目录…") { pickModelDirectory() }
                if vm.isLegacyModel {
                    Divider()
                    Picker("原版精度", selection: $vm.legacyPrecision) {
                        Text("INT4 专家").tag(Precision.int4experts)
                        Text("INT8").tag(Precision.int8)
                        Text("BF16").tag(Precision.bf16)
                    }
                }
                if vm.imageURL != nil && !vm.svgDoc.isEmpty {
                    Divider()
                    Button("重新转换当前图片") { vm.convert() }
                }
                Divider()
                SettingsLink { Text("设置…") }
            } label: {
                Label(vm.modelStatus, systemImage: "cpu")
            }
            .disabled(vm.isBusy)

            if !vm.svgDoc.isEmpty && !vm.isBusy {
                Menu {
                    Button("保存 SVG…") { vm.saveSVGWithPanel() }
                    Button("复制 SVG 代码") { vm.copySVG() }
                    Divider()
                    Button("导出 PNG (1×)…") { Task { await vm.exportPNGWithPanel(scale: 1) } }
                    Button("导出 PNG (2× Retina)…") { Task { await vm.exportPNGWithPanel(scale: 2) } }
                    Button("导出 PNG (3×)…") { Task { await vm.exportPNGWithPanel(scale: 3) } }
                } label: {
                    Label("导出", systemImage: "square.and.arrow.up")
                }
                .menuIndicator(.hidden)
                .buttonStyle(.borderedProminent)

                if vm.canvasMode != .code {
                    Button {
                        withAnimation(.easeInOut(duration: 0.18)) { vm.showLayers.toggle() }
                    } label: {
                        Label("图层", systemImage: "sidebar.right")
                    }
                    .help("显示/隐藏右侧图层 (⌘⌥L)")
                }
            } else if vm.imageThumbnail != nil && !vm.isBusy {
                Button {
                    vm.convert()
                } label: {
                    Label("转换为 SVG", systemImage: "wand.and.stars")
                }
                .buttonStyle(.borderedProminent)
                .disabled(!vm.canConvert)
            }
        }
    }

    // MARK: - Drop & Model Directory

    private func handleDrop(_ providers: [NSItemProvider]) -> Bool {
        if let p = providers.first(where: { $0.canLoadObject(ofClass: URL.self) }) {
            _ = p.loadObject(ofClass: URL.self) { url, _ in
                if let url, url.isFileURL {
                    DispatchQueue.main.async {
                        vm.loadFile(url, autoConvert: url.pathExtension.lowercased() != "svg")
                    }
                }
            }
            return true
        }
        if let p = providers.first(where: { $0.hasItemConformingToTypeIdentifier("public.image") }) {
            p.loadDataRepresentation(forTypeIdentifier: "public.image") { data, _ in
                if let data {
                    DispatchQueue.main.async {
                        vm.loadImageData(data)
                        vm.convert()
                    }
                }
            }
            return true
        }
        return false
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

// MARK: - Contextual Floating Quick-Edit Bar (appears only when an element is clicked)

private struct QuickElementEditBar: View {
    @ObservedObject var doc: SVGDocumentModel
    let node: SVGNodeItem

    @State private var textDraft = ""

    var body: some View {
        HStack(spacing: 10) {
            HStack(spacing: 5) {
                Image(systemName: node.symbolName)
                    .font(.system(size: 11))
                    .foregroundStyle(Color.accentColor)
                Text(node.displayName)
                    .font(.system(size: 11.5, weight: .medium))
                    .lineLimit(1)
                    .frame(maxWidth: 110, alignment: .leading)
            }

            Divider().frame(height: 14)

            // Fill color quick picker
            ColorPicker("", selection: Binding(
                get: { SVGColor.color(from: node.effectiveFill) ?? .black },
                set: { doc.setFill(nodeID: node.id, hex: SVGColor.hex(from: $0)) }
            ), supportsOpacity: false)
            .labelsHidden()
            .frame(width: 24)
            .help("修改填充颜色")

            // Inline text edit if <text>
            if node.tag == "text" || node.tag == "tspan" {
                TextField("文字内容", text: $textDraft)
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.small)
                    .font(.system(size: 11.5))
                    .frame(width: 136)
                    .onSubmit { doc.setText(nodeID: node.id, text: textDraft) }

                HStack(spacing: 2) {
                    Button {
                        doc.setFontSize(nodeID: node.id, size: max(6, (node.fontSize ?? 16) - 2))
                    } label: {
                        Text("A-").font(.system(size: 10.5, weight: .medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)

                    Button {
                        doc.setFontSize(nodeID: node.id, size: min(200, (node.fontSize ?? 16) + 2))
                    } label: {
                        Text("A+").font(.system(size: 10.5, weight: .medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }
                .help("调整字号")
            }

            Button {
                doc.toggleVisibility(nodeID: node.id)
            } label: {
                Image(systemName: node.isHidden ? "eye.slash" : "eye")
                    .font(.system(size: 12))
                    .frame(width: 24, height: 22)
            }
            .buttonStyle(.plain)
            .help(node.isHidden ? "显示图层" : "隐藏图层")

            Button {
                doc.deleteNode(nodeID: node.id)
            } label: {
                Image(systemName: "trash")
                    .font(.system(size: 11.5))
                    .foregroundStyle(.red)
                    .frame(width: 24, height: 22)
            }
            .buttonStyle(.plain)
            .help("删除选中元素")

            if doc.canUndo {
                Button { doc.undo() } label: {
                    Image(systemName: "arrow.uturn.backward")
                        .font(.system(size: 11.5))
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.plain)
                .help("撤销 (⌘Z)")
            }

            Divider().frame(height: 14)

            Button("完成") {
                if node.tag == "text" || node.tag == "tspan", textDraft != (node.textContent ?? "") {
                    doc.setText(nodeID: node.id, text: textDraft)
                }
                doc.selectedNodeID = nil
            }
            .buttonStyle(.plain)
            .font(.system(size: 11.5, weight: .semibold))
            .foregroundStyle(Color.accentColor)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 7)
        .background(.regularMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
        .shadow(color: .black.opacity(0.12), radius: 10, y: 3)
        .onAppear { textDraft = node.textContent ?? "" }
        .onChange(of: node.id) { textDraft = node.textContent ?? "" }
    }
}

private struct QuickZoomReadout: View {
    @ObservedObject var controller: SVGCanvasController

    var body: some View {
        HStack(spacing: 4) {
            Button { controller.zoomOut() } label: {
                Image(systemName: "minus")
                    .font(.system(size: 10, weight: .semibold))
                    .frame(width: 18, height: 18)
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .help("缩小 (⌘-)")

            Text("\(Int(round(controller.zoom * 100)))%")
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(.secondary)
                .frame(minWidth: 36)

            Button { controller.zoomIn() } label: {
                Image(systemName: "plus")
                    .font(.system(size: 10, weight: .semibold))
                    .frame(width: 18, height: 18)
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .help("放大 (⌘+)")

            Divider().frame(height: 12).padding(.horizontal, 2)

            Button { controller.zoomToFit() } label: {
                HStack(spacing: 3) {
                    Image(systemName: "scope")
                        .font(.system(size: 11))
                    Text("居中")
                        .font(.system(size: 11))
                }
                .foregroundStyle(.primary)
            }
            .buttonStyle(.plain)
            .help("居中适应画布（双击空白处也可居中，⌘0）")
        }
    }
}

#Preview {
    ContentView()
        .environmentObject(ConverterViewModel())
        .frame(width: 980, height: 680)
}
