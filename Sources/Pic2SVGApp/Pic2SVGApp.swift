// Pic2SVGApp — Lightweight macOS Image-to-SVG converter powered by
// baidu/Unlimited-SVG on a pure Swift + MLX kernel.

import AppKit
import Combine
import SwiftUI

@main
struct Pic2SVGApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var model: ConverterViewModel
    @ObservedObject private var l10n = L10n.shared

    init() {
        Self.migrateLegacyAppSupportIfNeeded()
        _model = StateObject(wrappedValue: ConverterViewModel())
    }

    private static func migrateLegacyAppSupportIfNeeded() {
        let fm = FileManager.default
        guard let support = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first else { return }
        let legacyDir = support.appendingPathComponent("TraceOn", isDirectory: true)
        let currentDir = support.appendingPathComponent("Pic2SVG", isDirectory: true)
        if fm.fileExists(atPath: legacyDir.path), !fm.fileExists(atPath: currentDir.path) {
            try? fm.moveItem(at: legacyDir, to: currentDir)
        }
    }

    var body: some Scene {
        WindowGroup("Pic2SVG") {
            ContentView()
                .environmentObject(model)
                .environmentObject(model.svgDoc)
                .environmentObject(model.history)
                .environmentObject(model.updater)
                .frame(minWidth: 780, minHeight: 540)
                .onAppear { appDelegate.viewModel = model }
        }
        .windowToolbarStyle(.unified)
        .defaultSize(width: 980, height: 680)
        .commands {
            CommandGroup(after: .appInfo) {
                Button(L10n.s("检查更新…", "Check for Updates…")) {
                    Task { await appDelegate.viewModel?.updater.checkForUpdates(userInitiated: true) }
                }
            }
            CommandGroup(replacing: .newItem) {
                Button(L10n.s("打开图片或 SVG…", "Open Image or SVG…")) { appDelegate.viewModel?.openWithPanel() }
                    .keyboardShortcut("o", modifiers: .command)
                Button(L10n.s("保存 SVG…", "Save SVG…")) { appDelegate.viewModel?.saveSVGWithPanel() }
                    .keyboardShortcut("s", modifiers: [.command, .shift])
            }
            CommandGroup(replacing: .undoRedo) {
                Button(L10n.s("撤销", "Undo")) { appDelegate.viewModel?.svgDoc.undo() }
                    .keyboardShortcut("z", modifiers: .command)
                Button(L10n.s("重做", "Redo")) { appDelegate.viewModel?.svgDoc.redo() }
                    .keyboardShortcut("z", modifiers: [.command, .shift])
            }
            CommandGroup(after: .pasteboard) {
                Divider()
                Button(L10n.s("粘贴图片或 SVG", "Paste Image or SVG")) { appDelegate.viewModel?.pasteFromClipboard() }
                    .keyboardShortcut("v", modifiers: [.command, .shift])
                Button(L10n.s("复制当前 SVG", "Copy SVG")) { appDelegate.viewModel?.copySVG() }
                    .keyboardShortcut("c", modifiers: [.command, .shift])
                Button(L10n.s("全选元素", "Select All Elements")) {
                    if NSApp.keyWindow?.firstResponder is NSTextView {
                        NSApp.sendAction(#selector(NSText.selectAll(_:)), to: nil, from: nil)
                    } else {
                        appDelegate.viewModel?.svgDoc.selectAllTopLevel()
                    }
                }
                .keyboardShortcut("a", modifiers: .command)
                Button(L10n.s("复制选中元素", "Duplicate Element")) {
                    guard let doc = appDelegate.viewModel?.svgDoc, !doc.selectedNodeIDs.isEmpty else { return }
                    doc.duplicateNodes(nodeIDs: doc.selectedNodeIDs)
                }
                .keyboardShortcut("d", modifiers: .command)
                Button(L10n.s("打包成组", "Wrap in Group")) {
                    guard let doc = appDelegate.viewModel?.svgDoc, !doc.selectedNodeIDs.isEmpty else { return }
                    doc.groupNodes(nodeIDs: doc.selectedNodeIDs)
                }
                .keyboardShortcut("g", modifiers: .command)
                Button(L10n.s("解散分组", "Ungroup")) {
                    if let id = appDelegate.viewModel?.svgDoc.selectedNodeID {
                        appDelegate.viewModel?.svgDoc.ungroup(nodeID: id)
                    }
                }
                .keyboardShortcut("g", modifiers: [.command, .shift])
                Button(L10n.s("上移一层", "Bring Forward")) {
                    guard let doc = appDelegate.viewModel?.svgDoc, !doc.selectedNodeIDs.isEmpty else { return }
                    doc.moveSiblings(nodeIDs: doc.selectedNodeIDs, delta: 1)
                }
                .keyboardShortcut("]", modifiers: .command)
                Button(L10n.s("下移一层", "Send Backward")) {
                    guard let doc = appDelegate.viewModel?.svgDoc, !doc.selectedNodeIDs.isEmpty else { return }
                    doc.moveSiblings(nodeIDs: doc.selectedNodeIDs, delta: -1)
                }
                .keyboardShortcut("[", modifiers: .command)
                Button(L10n.s("删除选中元素", "Delete Selected Element")) {
                    guard let doc = appDelegate.viewModel?.svgDoc, !doc.selectedNodeIDs.isEmpty else { return }
                    doc.deleteNodes(nodeIDs: doc.selectedNodeIDs)
                }
                .keyboardShortcut(.delete, modifiers: .command)
            }
            CommandMenu(L10n.s("视图", "View")) {
                Button(L10n.s("转换为 SVG", "Vectorize to SVG")) { appDelegate.viewModel?.convert() }
                    .keyboardShortcut(.return, modifiers: .command)
                Divider()
                Button(L10n.s("放大", "Zoom In")) { appDelegate.viewModel?.canvasController.zoomIn() }
                    .keyboardShortcut("+", modifiers: .command)
                Button(L10n.s("缩小", "Zoom Out")) { appDelegate.viewModel?.canvasController.zoomOut() }
                    .keyboardShortcut("-", modifiers: .command)
                Button(L10n.s("适应窗口", "Zoom to Fit")) { appDelegate.viewModel?.canvasController.zoomToFit() }
                    .keyboardShortcut("0", modifiers: .command)
                Button(L10n.s("实际大小 (100%)", "Actual Size (100%)")) { appDelegate.viewModel?.canvasController.zoomActual() }
                    .keyboardShortcut("1", modifiers: .command)
                Divider()
                Button(L10n.s("切换历史记录", "Toggle History")) {
                    appDelegate.viewModel?.showHistory.toggle()
                }
                .keyboardShortcut("h", modifiers: [.command, .option])
                Button(L10n.s("切换图层列表", "Toggle Layers")) {
                    appDelegate.viewModel?.showLayers.toggle()
                }
                .keyboardShortcut("l", modifiers: [.command, .option])
                Divider()
                Picker(L10n.s("语言 / Language", "Language / 语言"), selection: $l10n.preference) {
                    ForEach(AppLanguage.allCases) { lang in
                        Text(lang.menuTitle).tag(lang)
                    }
                }
            }
            CommandGroup(replacing: .help) {
                Button(L10n.s("Pic2SVG GitHub 仓库 (去点 Star ★)", "Pic2SVG on GitHub (Star ★)")) {
                    NSWorkspace.shared.open(URL(string: "https://github.com/tyuan511/Pic2SVG")!)
                }
            }
        }
        Settings {
            SettingsView()
                .environmentObject(model)
                .environmentObject(model.history)
                .environmentObject(model.updater)
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    weak var viewModel: ConverterViewModel? {
        didSet { flushPendingURLs() }
    }
    private var pendingURLs: [URL] = []
    private var cancellables = Set<AnyCancellable>()

    /// Maps both Chinese and English menu titles to their bilingual pair so
    /// `NSApp.mainMenu` can be updated in-place when runtime language changes.
    private static let menuTitlePairs: [String: (zh: String, en: String)] = {
        let pairs: [(zh: String, en: String)] = [
            ("检查更新…", "Check for Updates…"),
            ("打开图片或 SVG…", "Open Image or SVG…"),
            ("保存 SVG…", "Save SVG…"),
            ("撤销", "Undo"),
            ("重做", "Redo"),
            ("粘贴图片或 SVG", "Paste Image or SVG"),
            ("复制当前 SVG", "Copy SVG"),
            ("全选元素", "Select All Elements"),
            ("复制选中元素", "Duplicate Element"),
            ("打包成组", "Wrap in Group"),
            ("解散分组", "Ungroup"),
            ("上移一层", "Bring Forward"),
            ("下移一层", "Send Backward"),
            ("删除选中元素", "Delete Selected Element"),
            ("视图", "View"),
            ("转换为 SVG", "Vectorize to SVG"),
            ("放大", "Zoom In"),
            ("缩小", "Zoom Out"),
            ("适应窗口", "Zoom to Fit"),
            ("实际大小 (100%)", "Actual Size (100%)"),
            ("切换历史记录", "Toggle History"),
            ("切换图层列表", "Toggle Layers"),
            ("语言 / Language", "Language / 语言"),
            ("跟随系统", "Follow System"),
            ("Pic2SVG GitHub 仓库 (去点 Star ★)", "Pic2SVG on GitHub (Star ★)"),
        ]
        var dict: [String: (zh: String, en: String)] = [:]
        dict.reserveCapacity(pairs.count * 2)
        for pair in pairs {
            dict[pair.zh] = pair
            dict[pair.en] = pair
        }
        return dict
    }()

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)

        L10n.shared.$preference
            .dropFirst()
            .sink { [weak self] _ in
                Task { @MainActor [weak self] in
                    self?.updateMainMenuTitles()
                }
            }
            .store(in: &cancellables)

        NotificationCenter.default.publisher(for: NSMenu.didBeginTrackingNotification)
            .sink { [weak self] _ in
                Task { @MainActor [weak self] in
                    self?.updateMainMenuTitles()
                }
            }
            .store(in: &cancellables)

        Task { @MainActor [weak self] in
            self?.updateMainMenuTitles()
        }
    }

    @MainActor
    private func updateMainMenuTitles() {
        guard let mainMenu = NSApp.mainMenu else { return }
        updateMenu(mainMenu, isChinese: L10n.shared.isChinese)
    }

    @MainActor
    private func updateMenu(_ menu: NSMenu, isChinese: Bool) {
        for item in menu.items {
            if let pair = Self.menuTitlePairs[item.title] {
                let localized = isChinese ? pair.zh : pair.en
                if item.title != localized {
                    item.title = localized
                }
                if let submenu = item.submenu, submenu.title != localized {
                    submenu.title = localized
                }
            }
            if let submenu = item.submenu {
                updateMenu(submenu, isChinese: isChinese)
            }
        }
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
