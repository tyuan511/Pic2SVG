// TraceOnApp — Lightweight macOS Image-to-SVG converter powered by
// baidu/Unlimited-SVG on a pure Swift + MLX kernel.

import AppKit
import SwiftUI

@main
struct TraceOnApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var model = ConverterViewModel()

    var body: some Scene {
        WindowGroup("TraceOn") {
            ContentView()
                .environmentObject(model)
                .frame(minWidth: 780, minHeight: 540)
                .onAppear { appDelegate.viewModel = model }
        }
        .windowToolbarStyle(.unified)
        .defaultSize(width: 980, height: 680)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("打开图片或 SVG…") { appDelegate.viewModel?.openWithPanel() }
                    .keyboardShortcut("o", modifiers: .command)
                Button("保存 SVG…") { appDelegate.viewModel?.saveSVGWithPanel() }
                    .keyboardShortcut("s", modifiers: [.command, .shift])
            }
            CommandGroup(replacing: .undoRedo) {
                Button("撤销") { appDelegate.viewModel?.svgDoc.undo() }
                    .keyboardShortcut("z", modifiers: .command)
                Button("重做") { appDelegate.viewModel?.svgDoc.redo() }
                    .keyboardShortcut("z", modifiers: [.command, .shift])
            }
            CommandGroup(after: .pasteboard) {
                Divider()
                Button("粘贴图片或 SVG") { appDelegate.viewModel?.pasteFromClipboard() }
                    .keyboardShortcut("v", modifiers: [.command, .shift])
                Button("复制当前 SVG") { appDelegate.viewModel?.copySVG() }
                    .keyboardShortcut("c", modifiers: [.command, .shift])
                Button("删除选中元素") {
                    if let id = appDelegate.viewModel?.svgDoc.selectedNodeID {
                        appDelegate.viewModel?.svgDoc.deleteNode(nodeID: id)
                    }
                }
                .keyboardShortcut(.delete, modifiers: .command)
            }
            CommandMenu("视图") {
                Button("转换为 SVG") { appDelegate.viewModel?.convert() }
                    .keyboardShortcut(.return, modifiers: .command)
                Divider()
                Button("放大") { appDelegate.viewModel?.canvasController.zoomIn() }
                    .keyboardShortcut("+", modifiers: .command)
                Button("缩小") { appDelegate.viewModel?.canvasController.zoomOut() }
                    .keyboardShortcut("-", modifiers: .command)
                Button("适应窗口") { appDelegate.viewModel?.canvasController.zoomToFit() }
                    .keyboardShortcut("0", modifiers: .command)
                Button("实际大小 (100%)") { appDelegate.viewModel?.canvasController.zoomActual() }
                    .keyboardShortcut("1", modifiers: .command)
                Divider()
                Button("切换历史记录") {
                    appDelegate.viewModel?.showHistory.toggle()
                }
                .keyboardShortcut("h", modifiers: [.command, .option])
                Button("切换图层列表") {
                    appDelegate.viewModel?.showLayers.toggle()
                }
                .keyboardShortcut("l", modifiers: [.command, .option])
            }
        }
        Settings {
            SettingsView()
                .environmentObject(model)
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    weak var viewModel: ConverterViewModel? {
        didSet { flushPendingURLs() }
    }
    private var pendingURLs: [URL] = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        guard !urls.isEmpty else { return }
        if viewModel != nil {
            openFirst(urls)
        } else {
            pendingURLs.append(contentsOf: urls)
        }
    }

    private func flushPendingURLs() {
        guard viewModel != nil, !pendingURLs.isEmpty else { return }
        let queued = pendingURLs
        pendingURLs.removeAll()
        openFirst(queued)
    }

    private func openFirst(_ urls: [URL]) {
        guard let url = urls.first else { return }
        Task { @MainActor in
            self.viewModel?.loadFile(url, autoConvert: url.pathExtension.lowercased() != "svg")
        }
    }
}
