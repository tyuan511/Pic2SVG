// TraceOnApp — macOS client for baidu/Unlimited-SVG on a pure Swift + MLX kernel.
//
// Drag an image in, watch the SVG stream out, save it. Everything runs locally
// on the Apple Silicon GPU; nothing leaves the machine.

import SwiftUI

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
        Settings {
            SettingsView()
                .environmentObject(model)
                .frame(width: 480)
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    weak var viewModel: ConverterViewModel?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        NSLog("[TraceOn] open urls: %@", urls.map(\.path))
        guard let url = urls.first else { return }
        viewModel?.loadImage(url)
        viewModel?.convert()          // opening a file with TraceOn starts a conversion
    }
}
