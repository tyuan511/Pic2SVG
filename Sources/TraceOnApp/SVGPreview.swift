// SVGPreview.swift — WebKit renderer for the (partial) SVG document.

import SwiftUI
import WebKit

enum SVGPreview {
    static func html(for svg: String, dark: Bool) -> String {
        let bg = dark ? "#1c1e27" : "#fafafa"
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
        let wv = WKWebView(frame: .zero, configuration: WKWebViewConfiguration())
        wv.setValue(false, forKey: "drawsBackground")
        return wv
    }

    func updateNSView(_ wv: WKWebView, context: Context) {
        guard context.coordinator.lastHTML != html else { return }
        context.coordinator.lastHTML = html
        wv.loadHTMLString(html, baseURL: nil)
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    final class Coordinator {
        var lastHTML: String = ""
    }
}
