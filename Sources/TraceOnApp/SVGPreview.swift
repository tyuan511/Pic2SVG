// SVGPreview.swift — WebKit-based streaming renderer with fit/zoom controls.

import AppKit
import SwiftUI
import WebKit

struct SVGPreview: View {
    let svgText: String?
    let rawText: String
    let isStreaming: Bool

    var body: some View {
        VStack(spacing: 0) {
            if let svg = svgText {
                SVGWebView(html: Self.html(for: svg, dark: darkMode))
                    .id(darkMode)
            } else {
                VStack(spacing: 8) {
                    Image(systemName: "doc.richtext")
                        .font(.system(size: 36, weight: .light))
                        .foregroundStyle(.tertiary)
                    Text(isStreaming ? "等待第一个元素…" : "SVG 预览将在这里流式呈现")
                        .foregroundStyle(.tertiary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color(NSColor.textBackgroundColor))
            }
        }
        .toolbar {
            ToolbarItemGroup {
                Toggle(isOn: $darkMode) { Label("深色背景", systemImage: "circle.lefthalf.filled") }
                    .help("切换预览背景")
            }
        }
    }

    @AppStorage("previewDark") private var darkMode = false

    static func html(for svg: String, dark: Bool) -> String {
        let bg = dark ? "#1d1f27" : "#f4f5f7"
        return """
        <!DOCTYPE html><html><head><meta charset="utf-8"><style>
          html,body{margin:0;height:100%;background:\(bg);}
          #wrap{width:100%;height:100%;display:flex;align-items:center;justify-content:center}
          svg{max-width:96%;max-height:96%;}
        </style></head><body><div id="wrap">\(svg)</div></body></html>
        """
    }
}

struct SVGWebView: NSViewRepresentable {
    let html: String

    func makeNSView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        let wv = WKWebView(frame: .zero, configuration: config)
        wv.setValue(false, forKey: "drawsBackground")
        return wv
    }

    func updateNSView(_ wv: WKWebView, context: Context) {
        // Only reload when the document actually changed.
        guard context.coordinator.lastHTML != html else { return }
        context.coordinator.lastHTML = html
        wv.loadHTMLString(html, baseURL: nil)
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    final class Coordinator {
        var lastHTML: String = ""
    }
}
