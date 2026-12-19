// ContentView.swift — Focused, lightweight macOS Image-to-SVG converter
// with on-demand History & Layers drawers and a floating quick-edit bar.

import AppKit
import SwiftUI
import Pic2SVGKit
import UniformTypeIdentifiers

struct ContentView: View {
    @EnvironmentObject var vm: ConverterViewModel
    @EnvironmentObject var svgDoc: SVGDocumentModel
    @EnvironmentObject var history: HistoryStore
    @EnvironmentObject var updater: UpdateManager
    @ObservedObject private var l10n = L10n.shared
    @Environment(\.colorScheme) private var scheme
    @State private var dropTargeted = false
    @State private var copiedFlash = false

    private var shouldShowLayersPanel: Bool {
        vm.showLayers && !svgDoc.isEmpty && !vm.isBusy && vm.canvasMode != .code
    }

    var body: some View {
        HStack(spacing: 0) {
            mainStage
                .frame(maxWidth: .infinity, maxHeight: .infinity)

            if shouldShowLayersPanel {
                Divider()
                LayersDrawerView(
                    doc: svgDoc,
                    selectedTab: $vm.inspectorTab,
                    onAlign: { mode in vm.canvasController.alignSelection(mode) }
                ) {
                    withAnimation(.easeInOut(duration: 0.18)) { vm.showLayers = false }
                }
                .frame(width: 268)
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
                        Text(L10n.s("松手导入并转换", "Drop to import & vectorize"))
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
        .navigationTitle(vm.hasAnyDocument ? vm.documentTitle : "Pic2SVG")
        .toolbar { toolbarContent }
        .sheet(isPresented: $vm.showDownloader) {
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
        .sheet(isPresented: $updater.showUpdateSheet) {
            UpdateSheet(updater: updater)
        }
        .alert(L10n.s("提示", "Notice"), isPresented: Binding(get: { vm.lastError != nil }, set: { if !$0 { vm.lastError = nil } })) {
            Button(L10n.s("好", "OK")) { vm.lastError = nil }
        } message: {
            Text(vm.lastError ?? "")
        }
    }

    // MARK: - Main Canvas Stage

    private var mainStage: some View {
        ZStack {
            if !vm.hasAnyDocument {
                welcomeView
            } else if vm.canvasMode == .code && !svgDoc.isEmpty {
                CodeEditorView(doc: svgDoc)
            } else {
                SVGCanvasView(
                    svgContent: vm.activeCanvasSVG,
                    svgRevision: svgDoc.revision,
                    isStreaming: vm.isBusy,
                    sourceImageDataURL: vm.sourceImageDataURL,
                    canvasWidth: vm.activeCanvasWidth,
                    canvasHeight: vm.activeCanvasHeight,
                    mode: vm.canvasMode == .code ? .svg : vm.canvasMode,
                    compareStyle: vm.compareStyle,
                    overlayOpacity: vm.overlayOpacity,
                    background: vm.canvasBackground,
                    isDarkChrome: scheme == .dark,
                    selectedNodeID: svgDoc.selectedNodeID,
                    selectedNodeIDs: svgDoc.selectedNodeIDs,
                    hoveredNodeID: svgDoc.hoveredNodeID,
                    controller: vm.canvasController,
                    onSelectNode: { id in svgDoc.selectedNodeID = id },
                    onHoverNode: { id in svgDoc.hoveredNodeID = id },
                    onMoveNode: { id, dx, dy in svgDoc.translateNode(nodeID: id, deltaX: dx, deltaY: dy) },
                    onToggleSelectNode: { id in svgDoc.toggleSelection(nodeID: id) },
                    onSetSelection: { ids, additive in svgDoc.setSelection(ids, additive: additive) },
                    onBatchMove: { moves in svgDoc.applyBatchMoves(moves) },
                    onMultiMove: { dx, dy in svgDoc.translateNodes(nodeIDs: svgDoc.selectedNodeIDs, deltaX: dx, deltaY: dy) },
                    onTransformNode: { id, dx, dy, dScale, dRotate in
                        svgDoc.applyTransformDelta(nodeID: id, deltaX: dx, deltaY: dy, scaleFactor: dScale, rotateDelta: dRotate)
                    },
                    onEditText: { id in
                        svgDoc.selectedNodeID = id
                        vm.focusTextRequestID &+= 1
                    },
                    onCanvasAction: { action, id in
                        let activeIDs = svgDoc.selectedNodeIDs.isEmpty ? (id.map { Set([$0]) } ?? []) : svgDoc.selectedNodeIDs
                        switch action {
                        case "selectAll": svgDoc.selectAllTopLevel()
                        case "delete": if !activeIDs.isEmpty { svgDoc.deleteNodes(nodeIDs: activeIDs) }
                        case "duplicate": if !activeIDs.isEmpty { svgDoc.duplicateNodes(nodeIDs: activeIDs) }
                        case "group": if !activeIDs.isEmpty { svgDoc.groupNodes(nodeIDs: activeIDs) }
                        case "ungroup": if let id { svgDoc.ungroup(nodeID: id) }
                        case "forward": if !activeIDs.isEmpty { svgDoc.moveSiblings(nodeIDs: activeIDs, delta: 1) }
                        case "backward": if !activeIDs.isEmpty { svgDoc.moveSiblings(nodeIDs: activeIDs, delta: -1) }
                        default: break
                        }
                    },
                    onContextMenu: { hitID, localPoint, view in
                        presentCanvasContextMenu(hitID: hitID, at: localPoint, in: view)
                    }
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

                    Text(L10n.s("将图片转换为可编辑的 SVG", "Turn images into editable SVG"))
                        .font(.system(size: 18, weight: .semibold))
                        .padding(.top, 2)

                    Text(L10n.s("拖入图表、流程图、Logo 或截图，本地 AI 一键生成矢量图", "Drop charts, diagrams, logos, or UI screenshots to vectorize locally"))
                        .font(.system(size: 13))
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }

                HStack(spacing: 10) {
                    Button { vm.openWithPanel() } label: {
                        Label(L10n.s("选择图片", "Choose Image"), systemImage: "photo.on.rectangle")
                            .padding(.horizontal, 6)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)

                    Button { vm.pasteFromClipboard() } label: {
                        Label(L10n.s("粘贴", "Paste"), systemImage: "doc.on.clipboard")
                            .padding(.horizontal, 6)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.large)
                }

                Text(L10n.s("支持 PNG · JPG · WebP · HEIC，也可直接拖入已有 SVG 编辑", "Supports PNG · JPG · WebP · HEIC, or drop an existing SVG to edit"))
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

            if !history.sortedRecords.isEmpty {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 12) {
                        Text(L10n.s("最近记录", "Recent"))
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(.secondary)
                        Spacer()
                        if history.sortedRecords.count > 4 {
                            Button(L10n.s("查看全部", "Show All")) {
                                withAnimation(.easeInOut(duration: 0.18)) { vm.showHistory = true }
                            }
                            .font(.system(size: 11.5))
                            .buttonStyle(.plain)
                            .foregroundStyle(Color.accentColor)
                        }
                        Button(L10n.s("清除", "Clear")) {
                            withAnimation(.easeInOut(duration: 0.18)) {
                                history.clearAll()
                                vm.currentRecordID = nil
                            }
                        }
                        .font(.system(size: 11.5))
                        .buttonStyle(.plain)
                        .foregroundStyle(.secondary)
                    }

                    HStack(spacing: 10) {
                        ForEach(history.sortedRecords.prefix(4)) { rec in
                            Button {
                                vm.openHistoryRecord(rec)
                            } label: {
                                VStack(alignment: .leading, spacing: 6) {
                                    ZStack {
                                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                                            .fill(scheme == .dark ? Color(white: 0.13) : Color.white)
                                        if let img = history.thumbnail(for: rec) {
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
                                        Text(L10n.s("\(rec.elementCount) 图层", "\(rec.elementCount) layers"))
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

            if case .loadingModel(let msg) = vm.phase {
                Text(msg)
                    .font(.system(size: 12, weight: .medium))
            } else if vm.phase == .encoding {
                Text(L10n.s("分析图片中…", "Analyzing image…"))
                    .font(.system(size: 12, weight: .medium))
            } else {
                Text(L10n.s("生成中", "Generating"))
                    .font(.system(size: 12, weight: .medium))
                if let prog = vm.decodeProgress {
                    ProgressView(value: prog)
                        .frame(width: 68)
                        .controlSize(.small)
                }
                Text(vm.tokensPerSecond > 0
                     ? String(format: "%d tok · %.1f tok/s", vm.tokens, vm.tokensPerSecond)
                     : "\(vm.tokens) tok")
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundStyle(.secondary)
            }

            if !vm.isLoadingPhase {
                Divider().frame(height: 14)

                Button(L10n.s("停止", "Stop")) { vm.stop() }
                    .buttonStyle(.plain)
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(.red)
            }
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
        } else if svgDoc.isEmpty && vm.imageThumbnail != nil {
            // Pre-conversion bar
            HStack(spacing: 12) {
                Text(L10n.s("已选择图片", "Image ready"))
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
                Button(L10n.s("换一张", "Replace")) { vm.openWithPanel() }
                    .controlSize(.small)
                Button {
                    vm.convert()
                } label: {
                    Label(L10n.s("转换为 SVG", "Vectorize"), systemImage: "wand.and.stars")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)
                .disabled(!vm.canConvert)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(.regularMaterial, in: Capsule())
            .overlay(Capsule().strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
            .shadow(color: .black.opacity(0.1), radius: 10, y: 3)
        } else if !svgDoc.isEmpty {
            if svgDoc.isMultiSelected && vm.canvasMode == .svg {
                QuickMultiEditBar(
                    doc: svgDoc,
                    onAlign: { mode in vm.canvasController.alignSelection(mode) },
                    onOpenInspector: {
                        withAnimation(.easeInOut(duration: 0.18)) {
                            vm.showLayers = true
                            vm.inspectorTab = .inspector
                        }
                    }
                )
                .transition(.move(edge: .bottom).combined(with: .opacity))
            } else if let selected = svgDoc.selectedNode, selected.tag != "svg", vm.canvasMode == .svg {
                // Contextual Quick-Edit bar for the clicked SVG element
                QuickElementEditBar(
                    doc: svgDoc,
                    node: selected,
                    focusTextRequestID: vm.focusTextRequestID,
                    onOpenInspector: {
                        withAnimation(.easeInOut(duration: 0.18)) {
                            vm.showLayers = true
                            vm.inspectorTab = .inspector
                        }
                    }
                )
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
                .frame(width: l10n.isChinese ? 96 : 118)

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
            .help(L10n.s("切换画板底色", "Cycle Artboard Background"))

            Divider().frame(height: 14)

            // Add element menu
            if vm.canvasMode == .svg {
                Menu {
                    ForEach(SVGNewElementKind.allCases) { kind in
                        Button {
                            svgDoc.addElement(kind)
                        } label: {
                            Label(kind.title, systemImage: kind.symbolName)
                        }
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "plus.square.on.square")
                            .font(.system(size: 11.5))
                        Text(L10n.s("添加", "Add"))
                            .font(.system(size: 11))
                    }
                    .foregroundStyle(.primary)
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                .help(L10n.s("添加基本图形或文本", "Add Shape or Text"))

                Divider().frame(height: 14)

                Button {
                    withAnimation(.easeInOut(duration: 0.18)) {
                        vm.showLayers = true
                        vm.inspectorTab = .palette
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "paintpalette")
                            .font(.system(size: 11.5))
                        Text(L10n.s("配色", "Palette"))
                            .font(.system(size: 11))
                    }
                    .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help(L10n.s("全局配色替换与文档清理", "Global Palette & Cleanup"))

                Divider().frame(height: 14)
            }

            // Center / Fit + Zoom readout
            QuickZoomReadout(controller: vm.canvasController)

            if svgDoc.canUndo || svgDoc.canRedo {
                Divider().frame(height: 14)
                Button { svgDoc.undo() } label: {
                    Image(systemName: "arrow.uturn.backward")
                        .font(.system(size: 11.5))
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.plain)
                .disabled(!svgDoc.canUndo)
                .opacity(svgDoc.canUndo ? 1 : 0.35)
                .help(L10n.s("撤销 (⌘Z)", "Undo (⌘Z)"))

                Button { svgDoc.redo() } label: {
                    Image(systemName: "arrow.uturn.forward")
                        .font(.system(size: 11.5))
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.plain)
                .disabled(!svgDoc.canRedo)
                .opacity(svgDoc.canRedo ? 1 : 0.35)
                .help(L10n.s("重做 (⌘⇧Z)", "Redo (⌘⇧Z)"))
            }

            Divider().frame(height: 14)

            // Quick copy
            Button {
                vm.copySVG()
                copiedFlash = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copiedFlash = false }
            } label: {
                Label(copiedFlash ? L10n.s("已复制", "Copied") : L10n.s("复制", "Copy"), systemImage: copiedFlash ? "checkmark" : "doc.on.doc")
                    .font(.system(size: 11.5, weight: .medium))
            }
            .buttonStyle(.plain)
            .foregroundStyle(copiedFlash ? .green : .primary)
            .help(L10n.s("复制 SVG 代码", "Copy SVG Code"))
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
                Label(L10n.s("历史", "History"), systemImage: "clock.arrow.circlepath")
            }
            .help(L10n.s("历史记录 (⌘⌥H)", "History (⌘⌥H)"))
            .popover(isPresented: $vm.showHistory, arrowEdge: .bottom) {
                HistoryPopoverView(history: history) {
                    vm.showHistory = false
                }
                .environmentObject(vm)
            }

            Button { vm.openWithPanel() } label: {
                Label(L10n.s("打开", "Open"), systemImage: "plus")
            }
            .disabled(vm.isBusy)
            .help(L10n.s("打开图片或 SVG (⌘O)", "Open Image or SVG (⌘O)"))

            if vm.hasAnyDocument {
                Button { vm.closeDocument() } label: {
                    Label(L10n.s("关闭", "Close"), systemImage: "xmark")
                }
                .disabled(vm.isBusy)
                .help(L10n.s("关闭当前文档", "Close Current Document"))
            }
        }

        ToolbarItem(placement: .principal) {
            if !svgDoc.isEmpty && !vm.isBusy {
                Picker(L10n.s("视图", "View"), selection: $vm.canvasMode) {
                    Text(L10n.s("结果", "Result")).tag(CanvasMode.svg)
                    if vm.imageThumbnail != nil {
                        Text(L10n.s("对比", "Compare")).tag(CanvasMode.compare)
                    }
                    Text(L10n.s("代码", "Code")).tag(CanvasMode.code)
                }
                .pickerStyle(.segmented)
                .frame(width: vm.imageThumbnail != nil ? 200 : 136)
            }
        }

        ToolbarItemGroup(placement: .primaryAction) {
            Menu {
                Text(L10n.s("当前模型：\(vm.modelStatus)", "Model: \(vm.modelStatus)"))
                Divider()
                Button(L10n.s("切换 / 下载模型…", "Download / Switch Model…")) { vm.showDownloader = true }
                Button(L10n.s("指定模型目录…", "Choose Model Folder…")) { pickModelDirectory() }
                if vm.isLegacyModel {
                    Divider()
                    Picker(L10n.s("原版精度", "Checkpoint Precision"), selection: $vm.legacyPrecision) {
                        Text(L10n.s("INT4 专家", "INT4 Experts")).tag(Precision.int4experts)
                        Text("INT8").tag(Precision.int8)
                        Text("BF16").tag(Precision.bf16)
                    }
                }
                if vm.imageURL != nil && !svgDoc.isEmpty {
                    Divider()
                    Button(L10n.s("重新转换当前图片", "Re-vectorize Image")) { vm.convert() }
                }
                Divider()
                Picker(L10n.s("语言 / Language", "Language / 语言"), selection: $l10n.preference) {
                    ForEach(AppLanguage.allCases) { lang in
                        Text(lang.menuTitle).tag(lang)
                    }
                }
                Divider()
                Button(L10n.s("检查更新…", "Check for Updates…")) {
                    Task { await updater.checkForUpdates(userInitiated: true) }
                }
                SettingsLink { Text(L10n.s("设置…", "Settings…")) }
            } label: {
                Label(vm.modelStatus, systemImage: "cpu")
            }
            .disabled(vm.isBusy)

            if !svgDoc.isEmpty && !vm.isBusy {
                Menu {
                    Button(L10n.s("保存 SVG…", "Save SVG…")) { vm.saveSVGWithPanel() }
                    Button(L10n.s("复制 SVG 代码", "Copy SVG Code")) { vm.copySVG() }
                    Divider()
                    Button(L10n.s("导出 PNG (1×)…", "Export PNG (1×)…")) { Task { await vm.exportPNGWithPanel(scale: 1) } }
                    Button(L10n.s("导出 PNG (2× Retina)…", "Export PNG (2× Retina)…")) { Task { await vm.exportPNGWithPanel(scale: 2) } }
                    Button(L10n.s("导出 PNG (3×)…", "Export PNG (3×)…")) { Task { await vm.exportPNGWithPanel(scale: 3) } }
                } label: {
                    Label(L10n.s("导出", "Export"), systemImage: "square.and.arrow.up")
                }
                .menuIndicator(.hidden)
                .buttonStyle(.borderedProminent)

                if vm.canvasMode != .code {
                    Button {
                        withAnimation(.easeInOut(duration: 0.18)) { vm.showLayers.toggle() }
                    } label: {
                        Label(L10n.s("图层", "Layers"), systemImage: "sidebar.right")
                    }
                    .help(L10n.s("显示/隐藏右侧图层 (⌘⌥L)", "Show/Hide Layers (⌘⌥L)"))
                }
            } else if vm.imageThumbnail != nil && !vm.isBusy {
                Button {
                    vm.convert()
                } label: {
                    Label(L10n.s("转换为 SVG", "Vectorize"), systemImage: "wand.and.stars")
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
        panel.message = L10n.s("选择现有的 Unlimited-SVG 模型目录", "Select an existing Unlimited-SVG model directory")
        if panel.runModal() == .OK, let url = panel.url {
            vm.modelDirectory = url
            vm.refreshModelStatus()
        }
    }

    private func presentCanvasContextMenu(hitID: String?, at localPoint: NSPoint, in view: NSView) {
        let menu = NSMenu()
        let activeIDs: Set<String> = {
            if let hitID, !hitID.isEmpty {
                return svgDoc.selectedNodeIDs.contains(hitID) ? svgDoc.selectedNodeIDs : [hitID]
            }
            return []
        }()

        if !activeIDs.isEmpty {
            let isMulti = activeIDs.count > 1
            let primary = hitID.flatMap { svgDoc.nodeIndex[$0] } ?? svgDoc.selectedNode

            menu.addItem(ClosureMenuItem(L10n.s("编辑属性…", "Inspect…")) {
                withAnimation(.easeInOut(duration: 0.18)) {
                    vm.showLayers = true
                    vm.inspectorTab = .inspector
                }
            })
            if !isMulti, let p = primary, p.tag == "text" || p.tag == "tspan" {
                menu.addItem(ClosureMenuItem(L10n.s("编辑文字", "Edit Text")) {
                    vm.focusTextRequestID &+= 1
                })
            }
            menu.addItem(ClosureMenuItem(
                isMulti ? L10n.s("复制所选 (\(activeIDs.count))", "Duplicate (\(activeIDs.count))") : L10n.s("复制", "Duplicate"),
                keyEquivalent: "d"
            ) {
                svgDoc.duplicateNodes(nodeIDs: activeIDs)
            })
            menu.addItem(.separator())
            menu.addItem(ClosureMenuItem(L10n.s("置于顶层", "Bring to Front")) { svgDoc.bringToFront(nodeIDs: activeIDs) })
            menu.addItem(ClosureMenuItem(L10n.s("上移一层", "Bring Forward"), keyEquivalent: "]") { svgDoc.moveSiblings(nodeIDs: activeIDs, delta: 1) })
            menu.addItem(ClosureMenuItem(L10n.s("下移一层", "Send Backward"), keyEquivalent: "[") { svgDoc.moveSiblings(nodeIDs: activeIDs, delta: -1) })
            menu.addItem(ClosureMenuItem(L10n.s("置于底层", "Send to Back")) { svgDoc.sendToBack(nodeIDs: activeIDs) })
            menu.addItem(.separator())
            if !isMulti, let p = primary, p.tag == "g" {
                menu.addItem(ClosureMenuItem(L10n.s("解散分组", "Ungroup"), keyEquivalent: "G") { svgDoc.ungroup(nodeID: p.id) })
            } else {
                menu.addItem(ClosureMenuItem(
                    isMulti ? L10n.s("合并成组 (\(activeIDs.count))", "Group (\(activeIDs.count))") : L10n.s("打包成组", "Wrap in Group"),
                    keyEquivalent: "g"
                ) {
                    svgDoc.groupNodes(nodeIDs: activeIDs)
                })
            }
            if isMulti {
                let alignItem = NSMenuItem(title: L10n.s("对齐", "Align"), action: nil, keyEquivalent: "")
                let alignMenu = NSMenu()
                alignMenu.addItem(ClosureMenuItem(L10n.s("左对齐", "Align Left")) { vm.canvasController.alignSelection("left") })
                alignMenu.addItem(ClosureMenuItem(L10n.s("水平居中", "Align Center H")) { vm.canvasController.alignSelection("centerX") })
                alignMenu.addItem(ClosureMenuItem(L10n.s("右对齐", "Align Right")) { vm.canvasController.alignSelection("right") })
                alignMenu.addItem(.separator())
                alignMenu.addItem(ClosureMenuItem(L10n.s("顶对齐", "Align Top")) { vm.canvasController.alignSelection("top") })
                alignMenu.addItem(ClosureMenuItem(L10n.s("垂直居中", "Align Center V")) { vm.canvasController.alignSelection("centerY") })
                alignMenu.addItem(ClosureMenuItem(L10n.s("底对齐", "Align Bottom")) { vm.canvasController.alignSelection("bottom") })
                alignItem.submenu = alignMenu
                menu.addItem(alignItem)
            }
            let isHidden = primary?.isHidden ?? false
            menu.addItem(ClosureMenuItem(isHidden ? L10n.s("显示", "Show") : L10n.s("隐藏", "Hide")) {
                svgDoc.toggleVisibility(nodeIDs: activeIDs)
            })
            if !isMulti, let p = primary {
                menu.addItem(ClosureMenuItem(L10n.s("复制元素 SVG", "Copy Element SVG")) {
                    if let svg = svgDoc.standaloneSVG(for: p.id) {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(svg, forType: .string)
                    }
                })
            }
            menu.addItem(.separator())
            menu.addItem(ClosureMenuItem(
                isMulti ? L10n.s("删除所选 (\(activeIDs.count))", "Delete (\(activeIDs.count))") : L10n.s("删除", "Delete")
            ) {
                svgDoc.deleteNodes(nodeIDs: activeIDs)
            })
        } else {
            // Empty canvas context menu
            let addItem = NSMenuItem(title: L10n.s("添加", "Add"), action: nil, keyEquivalent: "")
            let addMenu = NSMenu()
            for kind in SVGNewElementKind.allCases {
                addMenu.addItem(ClosureMenuItem(kind.title) { svgDoc.addElement(kind) })
            }
            addItem.submenu = addMenu
            menu.addItem(addItem)
            menu.addItem(ClosureMenuItem(L10n.s("全选", "Select All"), keyEquivalent: "a") { svgDoc.selectAllTopLevel() })
            menu.addItem(.separator())
            menu.addItem(ClosureMenuItem(L10n.s("适应窗口", "Zoom to Fit"), keyEquivalent: "0") { vm.canvasController.zoomToFit() })
            menu.addItem(ClosureMenuItem(L10n.s("实际大小 (100%)", "Actual Size (100%)"), keyEquivalent: "1") { vm.canvasController.zoomActual() })
            menu.addItem(.separator())
            let undoItem = ClosureMenuItem(L10n.s("撤销", "Undo"), keyEquivalent: "z") { svgDoc.undo() }
            undoItem.isEnabled = svgDoc.canUndo
            menu.addItem(undoItem)
            let redoItem = ClosureMenuItem(L10n.s("重做", "Redo"), keyEquivalent: "Z") { svgDoc.redo() }
            redoItem.isEnabled = svgDoc.canRedo
            menu.addItem(redoItem)
        }

        menu.popUp(positioning: nil, at: localPoint, in: view)
    }
}

private final class ClosureMenuItem: NSMenuItem {
    private let handler: () -> Void

    init(_ title: String, keyEquivalent: String = "", handler: @escaping () -> Void) {
        self.handler = handler
        super.init(title: title, action: #selector(invoke), keyEquivalent: keyEquivalent)
        self.target = self
    }

    @available(*, unavailable)
    required init(coder: NSCoder) { fatalError() }

    @objc private func invoke() {
        handler()
    }
}

// MARK: - Multi-Selection Quick Bar

private struct QuickMultiEditBar: View {
    @ObservedObject var doc: SVGDocumentModel
    let onAlign: (String) -> Void
    let onOpenInspector: () -> Void

    private var ids: Set<String> { doc.selectedNodeIDs }
    private var primary: SVGNodeItem? { doc.selectedNode }

    var body: some View {
        HStack(spacing: 8) {
            HStack(spacing: 5) {
                Image(systemName: "square.on.square.dashed")
                    .font(.system(size: 11))
                    .foregroundStyle(Color.accentColor)
                Text(L10n.s("已选 \(ids.count) 项", "\(ids.count) selected"))
                    .font(.system(size: 11.5, weight: .semibold))
            }

            Divider().frame(height: 14)

            HStack(spacing: 5) {
                CircularColorPicker(selection: Binding(
                    get: { SVGColor.color(from: primary?.effectiveFill) ?? .black },
                    set: { doc.setFill(nodeIDs: ids, hex: SVGColor.hex(from: $0)) }
                ), size: 17)
                .help(L10n.s("批量填充颜色", "Batch Fill Color"))

                CircularColorPicker(selection: Binding(
                    get: { SVGColor.color(from: primary?.effectiveStroke) ?? .black },
                    set: { doc.setStroke(nodeIDs: ids, hex: SVGColor.hex(from: $0)) }
                ), size: 17)
                .overlay(
                    Circle()
                        .strokeBorder(Color(nsColor: .windowBackgroundColor), lineWidth: 2)
                        .padding(3)
                        .allowsHitTesting(false)
                )
                .help(L10n.s("批量描边颜色", "Batch Stroke Color"))

                Menu {
                    ForEach([100, 80, 60, 40, 20, 0], id: \.self) { pct in
                        Button("\(pct)%") { doc.setOpacity(nodeIDs: ids, opacity: Double(pct) / 100.0) }
                    }
                } label: {
                    Text("\(Int(round((primary?.opacity ?? 1) * 100)))%")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                .help(L10n.s("批量不透明度", "Batch Opacity"))
            }

            Divider().frame(height: 14)

            Menu {
                Button(L10n.s("左对齐", "Align Left")) { onAlign("left") }
                Button(L10n.s("水平居中", "Align Center H")) { onAlign("centerX") }
                Button(L10n.s("右对齐", "Align Right")) { onAlign("right") }
                Divider()
                Button(L10n.s("顶对齐", "Align Top")) { onAlign("top") }
                Button(L10n.s("垂直居中", "Align Center V")) { onAlign("centerY") }
                Button(L10n.s("底对齐", "Align Bottom")) { onAlign("bottom") }
            } label: {
                Label(L10n.s("对齐", "Align"), systemImage: "align.horizontal.center")
                    .font(.system(size: 11))
            }
            .menuStyle(.borderlessButton)
            .fixedSize()
            .help(L10n.s("对齐所选元素", "Align Selected Elements"))

            Button { doc.groupNodes(nodeIDs: ids) } label: {
                Image(systemName: "folder.badge.plus")
                    .font(.system(size: 11.5))
                    .frame(width: 22, height: 22)
            }
            .buttonStyle(.plain)
            .help(L10n.s("合并成组 (⌘G)", "Group Selected (⌘G)"))

            Button { doc.duplicateNodes(nodeIDs: ids) } label: {
                Image(systemName: "plus.square.on.square")
                    .font(.system(size: 11))
                    .frame(width: 22, height: 22)
            }
            .buttonStyle(.plain)
            .help(L10n.s("复制所选 (⌘D)", "Duplicate Selected (⌘D)"))

            Button { doc.toggleVisibility(nodeIDs: ids) } label: {
                Image(systemName: "eye.slash")
                    .font(.system(size: 11))
                    .frame(width: 22, height: 22)
            }
            .buttonStyle(.plain)
            .help(L10n.s("隐藏/显示所选", "Toggle Visibility"))

            Button { doc.deleteNodes(nodeIDs: ids) } label: {
                Image(systemName: "trash")
                    .font(.system(size: 11))
                    .foregroundStyle(.red)
                    .frame(width: 22, height: 22)
            }
            .buttonStyle(.plain)
            .help(L10n.s("删除所选", "Delete Selected"))

            if doc.canUndo || doc.canRedo {
                Divider().frame(height: 14)
                Button { doc.undo() } label: {
                    Image(systemName: "arrow.uturn.backward").font(.system(size: 11)).frame(width: 20, height: 22)
                }
                .buttonStyle(.plain).disabled(!doc.canUndo).opacity(doc.canUndo ? 1 : 0.35)
                Button { doc.redo() } label: {
                    Image(systemName: "arrow.uturn.forward").font(.system(size: 11)).frame(width: 20, height: 22)
                }
                .buttonStyle(.plain).disabled(!doc.canRedo).opacity(doc.canRedo ? 1 : 0.35)
            }

            Divider().frame(height: 14)

            Button(action: onOpenInspector) {
                Label(L10n.s("属性", "Inspect"), systemImage: "slider.horizontal.3")
                    .font(.system(size: 11, weight: .medium))
            }
            .buttonStyle(.plain)

            Button(L10n.s("完成", "Done")) {
                doc.clearSelection()
            }
            .buttonStyle(.plain)
            .font(.system(size: 11.5, weight: .semibold))
            .foregroundStyle(Color.accentColor)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(.regularMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
        .shadow(color: .black.opacity(0.12), radius: 10, y: 3)
    }
}

// MARK: - Contextual Floating Quick-Edit Bar (appears only when an element is clicked)

private struct QuickElementEditBar: View {
    @ObservedObject var doc: SVGDocumentModel
    @ObservedObject private var l10n = L10n.shared
    let node: SVGNodeItem
    let focusTextRequestID: Int
    let onOpenInspector: () -> Void

    @State private var textDraft = ""
    @FocusState private var textFieldFocused: Bool

    private var isBold: Bool {
        let w = node.fontWeight ?? "400"
        return w == "bold" || (Int(w) ?? 400) >= 600
    }

    var body: some View {
        HStack(spacing: 8) {
            HStack(spacing: 5) {
                Image(systemName: node.symbolName)
                    .font(.system(size: 11))
                    .foregroundStyle(Color.accentColor)
                Text(node.displayName)
                    .font(.system(size: 11.5, weight: .medium))
                    .lineLimit(1)
                    .frame(maxWidth: 96, alignment: .leading)
            }

            Divider().frame(height: 14)

            // Fill & Stroke quick pickers
            HStack(spacing: 5) {
                CircularColorPicker(selection: Binding(
                    get: { SVGColor.color(from: node.effectiveFill) ?? .black },
                    set: { doc.setFill(nodeID: node.id, hex: SVGColor.hex(from: $0)) }
                ), size: 17)
                .help(L10n.s("填充颜色", "Fill Color"))

                CircularColorPicker(selection: Binding(
                    get: { SVGColor.color(from: node.effectiveStroke) ?? .black },
                    set: { doc.setStroke(nodeID: node.id, hex: SVGColor.hex(from: $0)) }
                ), size: 17)
                .overlay(
                    Circle()
                        .strokeBorder(Color(nsColor: .windowBackgroundColor), lineWidth: 2)
                        .padding(3)
                        .allowsHitTesting(false)
                )
                .help(L10n.s("描边颜色", "Stroke Color"))

                // Quick opacity menu
                Menu {
                    ForEach([100, 80, 60, 40, 20, 0], id: \.self) { pct in
                        Button("\(pct)%") {
                            doc.setOpacity(nodeID: node.id, opacity: Double(pct) / 100.0)
                        }
                    }
                } label: {
                    Text("\(Int(round(node.opacity * 100)))%")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                .help(L10n.s("不透明度", "Opacity"))
            }

            // Inline text edit if <text>
            if node.tag == "text" || node.tag == "tspan" {
                Divider().frame(height: 14)
                TextField(L10n.s("文字内容", "Text content"), text: $textDraft)
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.small)
                    .font(.system(size: 11.5))
                    .frame(width: 128)
                    .focused($textFieldFocused)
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

                    Button {
                        doc.setFontWeight(nodeID: node.id, weight: isBold ? "400" : "700")
                    } label: {
                        Text("B").font(.system(size: 10.5, weight: .bold))
                    }
                    .buttonStyle(.bordered)
                    .tint(isBold ? Color.accentColor : nil)
                    .controlSize(.mini)
                }
                .help(L10n.s("调整字号与粗体", "Adjust Font Size & Weight"))
            }

            Divider().frame(height: 14)

            // Arrange + Duplicate + Visibility + Delete
            HStack(spacing: 2) {
                Button { doc.moveSibling(nodeID: node.id, delta: -1) } label: {
                    Image(systemName: "arrow.down")
                        .font(.system(size: 10.5))
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.plain)
                .help(L10n.s("下移一层 (⌘[)", "Send Backward (⌘[)"))

                Button { doc.moveSibling(nodeID: node.id, delta: 1) } label: {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 10.5))
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.plain)
                .help(L10n.s("上移一层 (⌘])", "Bring Forward (⌘])"))

                Button { doc.duplicateNode(nodeID: node.id) } label: {
                    Image(systemName: "plus.square.on.square")
                        .font(.system(size: 11))
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.plain)
                .help(L10n.s("复制 (⌘D)", "Duplicate (⌘D)"))

                Button { doc.toggleVisibility(nodeID: node.id) } label: {
                    Image(systemName: node.isHidden ? "eye.slash" : "eye")
                        .font(.system(size: 11.5))
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.plain)
                .help(node.isHidden ? L10n.s("显示图层", "Show Layer") : L10n.s("隐藏图层", "Hide Layer"))

                Button { doc.deleteNode(nodeID: node.id) } label: {
                    Image(systemName: "trash")
                        .font(.system(size: 11))
                        .foregroundStyle(.red)
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.plain)
                .help(L10n.s("删除选中元素", "Delete Selected Element"))
            }

            if doc.canUndo || doc.canRedo {
                Divider().frame(height: 14)
                Button { doc.undo() } label: {
                    Image(systemName: "arrow.uturn.backward")
                        .font(.system(size: 11))
                        .frame(width: 20, height: 22)
                }
                .buttonStyle(.plain)
                .disabled(!doc.canUndo)
                .opacity(doc.canUndo ? 1 : 0.35)
                .help(L10n.s("撤销 (⌘Z)", "Undo (⌘Z)"))

                Button { doc.redo() } label: {
                    Image(systemName: "arrow.uturn.forward")
                        .font(.system(size: 11))
                        .frame(width: 20, height: 22)
                }
                .buttonStyle(.plain)
                .disabled(!doc.canRedo)
                .opacity(doc.canRedo ? 1 : 0.35)
                .help(L10n.s("重做 (⌘⇧Z)", "Redo (⌘⇧Z)"))
            }

            Divider().frame(height: 14)

            Button(action: onOpenInspector) {
                Label(L10n.s("属性", "Inspect"), systemImage: "slider.horizontal.3")
                    .font(.system(size: 11, weight: .medium))
            }
            .buttonStyle(.plain)
            .help(L10n.s("打开完整属性面板", "Open Full Inspector"))

            Button(L10n.s("完成", "Done")) {
                if node.tag == "text" || node.tag == "tspan", textDraft != (node.textContent ?? "") {
                    doc.setText(nodeID: node.id, text: textDraft)
                }
                doc.selectedNodeID = nil
            }
            .buttonStyle(.plain)
            .font(.system(size: 11.5, weight: .semibold))
            .foregroundStyle(Color.accentColor)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(.regularMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
        .shadow(color: .black.opacity(0.12), radius: 10, y: 3)
        .onAppear { textDraft = node.textContent ?? "" }
        .onChange(of: node.id) { textDraft = node.textContent ?? "" }
        .onChange(of: node.textContent) { textDraft = node.textContent ?? "" }
        .onChange(of: focusTextRequestID) {
            if node.tag == "text" || node.tag == "tspan" {
                textFieldFocused = true
            }
        }
    }
}

struct CircularColorPicker: View {
    @Binding var selection: Color
    var size: CGFloat = 18
    @State private var isHovered = false

    var body: some View {
        ZStack {
            Circle()
                .fill(selection)
                .overlay(
                    Circle()
                        .strokeBorder(
                            Color.primary.opacity(isHovered ? 0.38 : 0.22),
                            lineWidth: 1
                        )
                )
                .shadow(color: .black.opacity(0.1), radius: 1, y: 0.5)

            CircularColorWellOverlay(selection: $selection, size: size)
                .clipShape(Circle())
        }
        .frame(width: size, height: size)
        .scaleEffect(isHovered ? 1.06 : 1.0)
        .animation(.easeOut(duration: 0.12), value: isHovered)
        .onHover { isHovered = $0 }
        .contentShape(Circle())
    }
}

private struct CircularColorWellOverlay: NSViewRepresentable {
    @Binding var selection: Color
    let size: CGFloat

    func makeCoordinator() -> Coordinator {
        Coordinator(selection: $selection)
    }

    func makeNSView(context: Context) -> NSView {
        let container = FixedSizeView(size: size)
        container.clipsToBounds = true

        let well = NSColorWell(style: .minimal)
        well.supportsAlpha = false
        well.color = NSColor(selection)
        well.target = context.coordinator
        well.action = #selector(Coordinator.colorChanged(_:))
        well.alphaValue = 0.01
        well.frame = NSRect(x: 0, y: 0, width: size, height: size)
        well.autoresizingMask = [.width, .height]

        container.addSubview(well)
        context.coordinator.colorWell = well
        return container
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        context.coordinator.selection = $selection
        guard let well = context.coordinator.colorWell else { return }
        let targetHex = SVGColor.hex(from: selection)
        let currentHex = SVGColor.hex(from: Color(nsColor: well.color))
        if targetHex != currentHex {
            context.coordinator.isUpdatingFromSwiftUI = true
            well.color = NSColor(selection)
            context.coordinator.isUpdatingFromSwiftUI = false
        }
    }

    private final class FixedSizeView: NSView {
        private let fixedSize: CGFloat

        init(size: CGFloat) {
            self.fixedSize = size
            super.init(frame: NSRect(x: 0, y: 0, width: size, height: size))
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) { fatalError() }

        override var intrinsicContentSize: NSSize {
            NSSize(width: fixedSize, height: fixedSize)
        }
    }

    final class Coordinator: NSObject {
        var selection: Binding<Color>
        weak var colorWell: NSColorWell?
        var isUpdatingFromSwiftUI = false

        init(selection: Binding<Color>) {
            self.selection = selection
        }

        @objc func colorChanged(_ sender: NSColorWell) {
            guard !isUpdatingFromSwiftUI else { return }
            selection.wrappedValue = Color(nsColor: sender.color)
        }
    }
}

private struct QuickZoomReadout: View {
    @ObservedObject var controller: SVGCanvasController
    @ObservedObject private var l10n = L10n.shared

    var body: some View {
        HStack(spacing: 4) {
            Button { controller.zoomOut() } label: {
                Image(systemName: "minus")
                    .font(.system(size: 10, weight: .semibold))
                    .frame(width: 18, height: 18)
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .help(L10n.s("缩小 (⌘-)", "Zoom Out (⌘-)"))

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
            .help(L10n.s("放大 (⌘+)", "Zoom In (⌘+)"))

            Divider().frame(height: 12).padding(.horizontal, 2)

            Button { controller.zoomToFit() } label: {
                HStack(spacing: 3) {
                    Image(systemName: "scope")
                        .font(.system(size: 11))
                    Text(L10n.s("居中", "Fit"))
                        .font(.system(size: 11))
                }
                .foregroundStyle(.primary)
            }
            .buttonStyle(.plain)
            .help(L10n.s("居中适应画布（双击空白处也可居中，⌘0）", "Zoom to Fit (Double-click canvas or ⌘0)"))
        }
    }
}

#Preview {
    ContentView()
        .environmentObject(ConverterViewModel())
        .frame(width: 980, height: 680)
}
