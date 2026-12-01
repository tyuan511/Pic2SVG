// TraceOnApp — macOS client for baidu/Unlimited-SVG on a pure Swift + MLX kernel.
//
// Drag an image in, watch the SVG stream out, save it. Everything runs locally
// on the Apple Silicon GPU; nothing leaves the machine.

import SwiftUI
import AppKit

@main
struct TraceOnApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var model = ConverterViewModel()

    var body: some Scene {
        WindowGroup("TraceOn") {
            ContentView()
                .environmentObject(model)
                .frame(minWidth: 980, minHeight: 640)
                .onAppear { appDelegate.viewModel = model }
        }
        .windowToolbarStyle(.unified)
        .defaultSize(width: 1180, height: 760)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("打开图片…") { appDelegate.viewModel?.openWithPanel() }
                    .keyboardShortcut("o")
            }
            CommandGroup(replacing: .pasteboard) {
                Button("粘贴图片") { appDelegate.viewModel?.pasteFromClipboard() }
                    .keyboardShortcut("v")
            }
        }
        Settings {
            SettingsView()
                .environmentObject(model)
                .frame(width: 500)
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    weak var viewModel: ConverterViewModel?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        if let w = NSApp.windows.first {
            w.titlebarAppearsTransparent = true
            w.isMovableByWindowBackground = true
        }
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        guard let url = urls.first else { return }
        viewModel?.loadImage(url)
        viewModel?.convert()          // opening a file with TraceOn starts a conversion
    }
}
