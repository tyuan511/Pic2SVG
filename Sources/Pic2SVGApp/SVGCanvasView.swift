// SVGCanvasView.swift — Interactive WebKit vector studio canvas.
// Features: persistent zero-flicker DOM updates, pan/zoom (pinch + wheel + space-drag),
// checkerboard/light/dark artboards, split-wipe & onion-skin image comparison,
// hover/selection bounding boxes, direct drag-to-move, and high-DPI PNG export.

import AppKit
import SwiftUI
import WebKit

enum CanvasMode: String, CaseIterable, Identifiable {
    case svg = "svg"
    case compare = "compare"
    case source = "source"
    case code = "code"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .svg: return L10n.s("矢量", "Vector")
        case .compare: return L10n.s("对比", "Compare")
        case .source: return L10n.s("原图", "Source")
        case .code: return L10n.s("代码", "Code")
        }
    }

    var icon: String {
        switch self {
        case .svg: return "scribble.variable"
        case .compare: return "rectangle.lefthalf.inset.filled.arrow.left"
        case .source: return "photo"
        case .code: return "chevron.left.forwardslash.chevron.right"
        }
    }
}

enum CompareStyle: String, CaseIterable, Identifiable {
    case split
    case overlay
    var id: String { rawValue }
    var title: String {
        switch self {
        case .split: return L10n.s("卷帘", "Split")
        case .overlay: return L10n.s("叠层", "Overlay")
        }
    }
}

enum CanvasBackground: String, CaseIterable, Identifiable {
    case checkerboard
    case light
    case dark

    var id: String { rawValue }

    var title: String {
        switch self {
        case .checkerboard: return L10n.s("透明格", "Grid")
        case .light: return L10n.s("浅色", "Light")
        case .dark: return L10n.s("深色", "Dark")
        }
    }

    var icon: String {
        switch self {
        case .checkerboard: return "checkerboard.rectangle"
        case .light: return "sun.max"
        case .dark: return "moon"
        }
    }
}

@MainActor
final class SVGCanvasController: ObservableObject {
    weak var webView: WKWebView?
    @Published var zoom: Double = 1.0

    func zoomIn() {
        webView?.evaluateJavaScript("window.TraceCanvas && window.TraceCanvas.zoomBy(1.25);", completionHandler: nil)
    }

    func zoomOut() {
        webView?.evaluateJavaScript("window.TraceCanvas && window.TraceCanvas.zoomBy(0.8);", completionHandler: nil)
    }

    func zoomToFit() {
        webView?.evaluateJavaScript("window.TraceCanvas && window.TraceCanvas.fit();", completionHandler: nil)
    }

    func zoomActual() {
        webView?.evaluateJavaScript("window.TraceCanvas && window.TraceCanvas.setZoom(1.0);", completionHandler: nil)
    }

    func exportPNG(cleanSVG: String, width: Double, height: Double, scale: Double) async -> Data? {
        guard let wv = webView else { return nil }
        let payload: [String: Any] = [
            "svg": cleanSVG,
            "width": max(1, Int(round(width * scale))),
            "height": max(1, Int(round(height * scale)))
        ]
        guard let jsonData = try? JSONSerialization.data(withJSONObject: payload),
              let jsonStr = String(data: jsonData, encoding: .utf8) else { return nil }

        let js = """
        return await window.TraceCanvas.exportPNG(\(jsonStr));
        """
        do {
            let result = try await wv.callAsyncJavaScript(js, arguments: [:], in: nil, contentWorld: .page)
            if let dataURL = result as? String,
               let comma = dataURL.firstIndex(of: ",") {
                let b64 = String(dataURL[dataURL.index(after: comma)...])
                return Data(base64Encoded: b64)
            }
        } catch {
            return nil
        }
        return nil
    }
}

struct SVGCanvasView: NSViewRepresentable {
    let svgContent: String
    let svgRevision: Int
    let isStreaming: Bool
    let sourceImageDataURL: String?
    let canvasWidth: Double
    let canvasHeight: Double
    let mode: CanvasMode
    let compareStyle: CompareStyle
    let overlayOpacity: Double
    let background: CanvasBackground
    let isDarkChrome: Bool
    let selectedNodeID: String?
    let hoveredNodeID: String?
    let controller: SVGCanvasController

    let onSelectNode: (String?) -> Void
    let onHoverNode: (String?) -> Void
    let onMoveNode: (String, Double, Double) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    func makeNSView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        let ucc = WKUserContentController()
        let weakHandler = WeakScriptMessageHandler(delegate: context.coordinator)
        ucc.add(weakHandler, name: "traceCanvas")
        config.userContentController = ucc
        config.preferences.setValue(true, forKey: "developerExtrasEnabled")

        let wv = WKWebView(frame: .zero, configuration: config)
        wv.setValue(false, forKey: "drawsBackground")
        wv.navigationDelegate = context.coordinator
        context.coordinator.webView = wv
        controller.webView = wv

        wv.loadHTMLString(Self.shellHTML, baseURL: nil)
        return wv
    }

    func updateNSView(_ wv: WKWebView, context: Context) {
        context.coordinator.parent = self
        controller.webView = wv
        context.coordinator.syncToJS(force: false)
    }

    static func dismantleNSView(_ nsView: WKWebView, coordinator: Coordinator) {
        nsView.configuration.userContentController.removeScriptMessageHandler(forName: "traceCanvas")
    }

    // MARK: - Coordinator

    final class Coordinator: NSObject, WKNavigationDelegate, WKScriptMessageHandler {
        var parent: SVGCanvasView
        weak var webView: WKWebView?
        private var isLoaded = false

        private var lastSVG: String = ""
        private var lastRevision: Int = -1
        private var lastStreaming: Bool = false
        private var lastSourceDataURL: String? = "__unset__"
        private var lastMode: CanvasMode?
        private var lastCompareStyle: CompareStyle?
        private var lastOverlayOpacity: Double = -1
        private var lastBackground: CanvasBackground?
        private var lastDarkChrome: Bool?
        private var lastSourceLabel: String?
        private var lastSelectedID: String? = "__unset__"
        private var lastHoveredID: String? = "__unset__"
        private var lastDims: String = ""

        init(parent: SVGCanvasView) {
            self.parent = parent
        }

        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            isLoaded = true
            syncToJS(force: true)
        }

        func syncToJS(force: Bool) {
            guard isLoaded, let wv = webView else { return }

            let dims = "\(Int(parent.canvasWidth))x\(Int(parent.canvasHeight))"
            let sourceLabel = L10n.s("原图", "Original")
            if force || lastDarkChrome != parent.isDarkChrome || lastBackground != parent.background || lastSourceLabel != sourceLabel {
                lastDarkChrome = parent.isDarkChrome
                lastBackground = parent.background
                lastSourceLabel = sourceLabel
                callJS(wv, "setTheme", [
                    "darkChrome": parent.isDarkChrome,
                    "background": parent.background.rawValue,
                    "sourceLabel": sourceLabel
                ])
            }

            if force || lastSourceDataURL != parent.sourceImageDataURL {
                lastSourceDataURL = parent.sourceImageDataURL
                callJS(wv, "setSourceImage", [
                    "dataURL": parent.sourceImageDataURL ?? "",
                    "width": parent.canvasWidth,
                    "height": parent.canvasHeight
                ])
            }

            let svgChanged = force || lastSVG != parent.svgContent || lastRevision != parent.svgRevision || lastDims != dims || lastStreaming != parent.isStreaming
            if svgChanged {
                let shouldFit = force || (lastSVG.isEmpty && !parent.svgContent.isEmpty) || (lastDims != dims && !lastDims.isEmpty)
                lastSVG = parent.svgContent
                lastRevision = parent.svgRevision
                lastDims = dims
                lastStreaming = parent.isStreaming
                callJS(wv, "setSVG", [
                    "svg": parent.svgContent,
                    "width": parent.canvasWidth,
                    "height": parent.canvasHeight,
                    "streaming": parent.isStreaming,
                    "fit": shouldFit
                ])
            }

            if force || lastMode != parent.mode || lastCompareStyle != parent.compareStyle || abs(lastOverlayOpacity - parent.overlayOpacity) > 0.001 {
                let prevMode = lastMode
                lastMode = parent.mode
                lastCompareStyle = parent.compareStyle
                lastOverlayOpacity = parent.overlayOpacity
                callJS(wv, "setViewMode", [
                    "mode": parent.mode.rawValue,
                    "compareStyle": parent.compareStyle.rawValue,
                    "overlayOpacity": parent.overlayOpacity,
                    "refit": prevMode == nil
                ])
            }

            if force || lastSelectedID != parent.selectedNodeID || svgChanged {
                lastSelectedID = parent.selectedNodeID
                callJS(wv, "setSelection", [
                    "id": parent.selectedNodeID ?? ""
                ])
            }

            if force || lastHoveredID != parent.hoveredNodeID {
                lastHoveredID = parent.hoveredNodeID
                callJS(wv, "setHover", [
                    "id": parent.hoveredNodeID ?? ""
                ])
            }
        }

        private func callJS(_ wv: WKWebView, _ method: String, _ payload: [String: Any]) {
            guard let data = try? JSONSerialization.data(withJSONObject: payload),
                  let json = String(data: data, encoding: .utf8) else { return }
            wv.evaluateJavaScript("window.TraceCanvas && window.TraceCanvas.\(method)(\(json));", completionHandler: nil)
        }

        func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
            guard let dict = message.body as? [String: Any],
                  let type = dict["type"] as? String else { return }

            Task { @MainActor in
                switch type {
                case "select":
                    let id = (dict["id"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                    self.lastSelectedID = id
                    self.parent.onSelectNode(id)
                case "hover":
                    let id = (dict["id"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                    self.lastHoveredID = id
                    self.parent.onHoverNode(id)
                case "move":
                    if let id = dict["id"] as? String,
                       let dx = dict["dx"] as? Double,
                       let dy = dict["dy"] as? Double {
                        self.parent.onMoveNode(id, dx, dy)
                    }
                case "zoom":
                    if let z = dict["zoom"] as? Double {
                        self.parent.controller.zoom = z
                    }
                default:
                    break
                }
            }
        }
    }

    final class WeakScriptMessageHandler: NSObject, WKScriptMessageHandler {
        weak var delegate: WKScriptMessageHandler?
        init(delegate: WKScriptMessageHandler) { self.delegate = delegate }
        func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
            delegate?.userContentController(userContentController, didReceive: message)
        }
    }

    // MARK: - Studio Canvas Shell HTML/CSS/JS

    static let shellHTML: String = """
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      :root {
        --workspace-bg: #ebebf0;
        --artboard-shadow: 0 2px 10px rgba(0,0,0,0.08), 0 0 0 1px rgba(0,0,0,0.08);
        --badge-bg: rgba(255,255,255,0.88);
        --badge-fg: #555;
        --badge-border: rgba(0,0,0,0.1);
        --checker-a: #ffffff;
        --checker-b: #ececf1;
        --accent: #007aff;
      }
      body.dark {
        --workspace-bg: #1c1c1e;
        --artboard-shadow: 0 6px 24px rgba(0,0,0,0.45), 0 0 0 1px rgba(255,255,255,0.09);
        --badge-bg: rgba(38,38,42,0.9);
        --badge-fg: #a1a1aa;
        --badge-border: rgba(255,255,255,0.12);
        --checker-a: #2c2c30;
        --checker-b: #232327;
        --accent: #0a84ff;
      }
      * { box-sizing: border-box; user-select: none; -webkit-user-select: none; }
      html, body {
        margin: 0; padding: 0; width: 100%; height: 100%;
        overflow: hidden; background: var(--workspace-bg);
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
      }
      #viewport {
        position: relative; width: 100%; height: 100%; overflow: hidden;
        cursor: default;
      }
      #viewport.panning { cursor: grab; }
      #viewport.panning.active { cursor: grabbing; }
      #stage {
        position: absolute; top: 0; left: 0;
        transform-origin: 0 0;
        will-change: transform;
      }
      #artboard {
        position: relative;
        width: 1024px; height: 1024px;
        box-shadow: var(--artboard-shadow);
        border-radius: 2px;
        overflow: hidden;
      }
      #artboard.bg-checkerboard {
        background-color: var(--checker-a);
        background-image:
          linear-gradient(45deg, var(--checker-b) 25%, transparent 25%),
          linear-gradient(-45deg, var(--checker-b) 25%, transparent 25%),
          linear-gradient(45deg, transparent 75%, var(--checker-b) 75%),
          linear-gradient(-45deg, transparent 75%, var(--checker-b) 75%);
        background-size: 20px 20px;
        background-position: 0 0, 0 10px, 10px -10px, -10px 0;
      }
      #artboard.bg-light { background: #ffffff; }
      #artboard.bg-dark  { background: #1e1f24; }

      #source-layer {
        position: absolute; inset: 0;
        display: none; pointer-events: none;
      }
      #source-img {
        width: 100%; height: 100%; object-fit: contain; display: block;
      }
      #svg-layer {
        position: absolute; inset: 0;
      }
      #svg-layer > svg {
        width: 100%; height: 100%; display: block;
      }

      /* Screen-space overlays */
      #overlay {
        position: absolute; inset: 0; pointer-events: none; overflow: hidden;
      }
      #dim-label {
        position: absolute;
        font-size: 11px; font-weight: 500;
        font-variant-numeric: tabular-nums;
        color: var(--badge-fg);
        padding: 2px 6px; border-radius: 4px;
        background: var(--badge-bg);
        border: 0.5px solid var(--badge-border);
        white-space: nowrap;
        display: none;
      }
      #hover-box {
        position: absolute;
        border: 1.5px dashed var(--accent);
        background: rgba(10, 132, 255, 0.05);
        display: none;
      }
      #hover-tag {
        position: absolute; bottom: 100%; left: -1px; margin-bottom: 3px;
        font-size: 10px; font-weight: 600; color: #fff;
        background: var(--accent); padding: 1px 5px; border-radius: 3px;
        white-space: nowrap;
      }
      #select-box {
        position: absolute;
        border: 1.5px solid var(--accent);
        box-shadow: 0 0 0 1px rgba(255,255,255,0.45);
        display: none;
      }
      .handle {
        position: absolute; width: 7px; height: 7px;
        background: #fff; border: 1.5px solid var(--accent);
        border-radius: 1.5px;
      }
      .h-tl { top: -4px; left: -4px; }
      .h-tr { top: -4px; right: -4px; }
      .h-bl { bottom: -4px; left: -4px; }
      .h-br { bottom: -4px; right: -4px; }

      /* Compare split slider */
      #split-line {
        position: absolute; top: 0; bottom: 0; width: 2px;
        background: var(--accent);
        box-shadow: 0 0 6px rgba(0,0,0,0.35);
        pointer-events: none; display: none;
      }
      #split-knob {
        position: absolute; top: 50%; left: 50%;
        transform: translate(-50%, -50%);
        width: 28px; height: 28px; border-radius: 14px;
        background: #fff; border: 2px solid var(--accent);
        box-shadow: 0 2px 8px rgba(0,0,0,0.28);
        display: flex; align-items: center; justify-content: center;
        pointer-events: auto; cursor: ew-resize;
        color: var(--accent); font-size: 12px; font-weight: 700;
      }
      .compare-pill {
        position: absolute; top: 10px;
        font-size: 11px; font-weight: 600;
        padding: 3px 8px; border-radius: 5px;
        background: rgba(0,0,0,0.58); color: #fff;
        backdrop-filter: blur(8px);
        display: none; pointer-events: none;
      }
      #pill-left { left: 10px; }
      #pill-right { left: 10px; }
    </style>
    </head>
    <body>
      <div id="viewport">
        <div id="stage">
          <div id="artboard" class="bg-checkerboard">
            <div id="source-layer"><img id="source-img" alt=""></div>
            <div id="svg-layer"></div>
          </div>
        </div>
        <div id="overlay">
          <div id="dim-label"></div>
          <div id="hover-box"><div id="hover-tag"></div></div>
          <div id="select-box">
            <div class="handle h-tl"></div>
            <div class="handle h-tr"></div>
            <div class="handle h-bl"></div>
            <div class="handle h-br"></div>
          </div>
          <div id="split-line">
            <div id="split-knob">⇄</div>
          </div>
          <div id="pill-left" class="compare-pill">原图</div>
          <div id="pill-right" class="compare-pill">SVG</div>
        </div>
      </div>

    <script>
    (function() {
      const viewport = document.getElementById('viewport');
      const stage = document.getElementById('stage');
      const artboard = document.getElementById('artboard');
      const sourceLayer = document.getElementById('source-layer');
      const sourceImg = document.getElementById('source-img');
      const svgLayer = document.getElementById('svg-layer');
      const dimLabel = document.getElementById('dim-label');
      const hoverBox = document.getElementById('hover-box');
      const hoverTag = document.getElementById('hover-tag');
      const selectBox = document.getElementById('select-box');
      const splitLine = document.getElementById('split-line');
      const splitKnob = document.getElementById('split-knob');
      const pillLeft = document.getElementById('pill-left');
      const pillRight = document.getElementById('pill-right');

      const state = {
        width: 1024,
        height: 1024,
        zoom: 1,
        panX: 0,
        panY: 0,
        mode: 'svg',
        compareStyle: 'split',
        overlayOpacity: 0.65,
        splitPct: 50,
        streaming: false,
        selectedID: '',
        hoveredID: '',
        spaceDown: false,
        panning: false,
        panStartX: 0,
        panStartY: 0,
        panOriginX: 0,
        panOriginY: 0,
        draggingSplit: false,
        dragEl: null,
        dragID: '',
        dragStartClientX: 0,
        dragStartClientY: 0,
        dragMoved: false,
        dragOrigTransform: '',
        dragSvgDX: 0,
        dragSvgDY: 0,
        hasSVG: false,
        hasSource: false,
        lastRenderedSVG: '',
        isFitted: true,
        lastVW: 0,
        lastVH: 0
      };

      function post(msg) {
        try { window.webkit.messageHandlers.traceCanvas.postMessage(msg); } catch (e) {}
      }

      function applyStageTransform() {
        stage.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
        updateOverlays();
      }

      function fitToViewport() {
        const vw = viewport.clientWidth || 800;
        const vh = viewport.clientHeight || 600;
        if (vw < 40 || vh < 40) return;
        const padX = 44;
        const padTop = 38;
        const padBottom = 78;
        const availW = Math.max(80, vw - padX * 2);
        const availH = Math.max(80, vh - padTop - padBottom);
        const scale = Math.min(availW / state.width, availH / state.height);
        state.zoom = Math.max(0.08, Math.min(2.0, scale));
        state.panX = (vw - state.width * state.zoom) / 2;
        state.panY = padTop + (availH - state.height * state.zoom) / 2;
        state.isFitted = true;
        state.lastVW = vw;
        state.lastVH = vh;
        applyStageTransform();
        post({ type: 'zoom', zoom: state.zoom });
      }

      function setZoomAt(newZoom, cx, cy) {
        const clamped = Math.max(0.1, Math.min(8.0, newZoom));
        const ratio = clamped / state.zoom;
        state.panX = cx - (cx - state.panX) * ratio;
        state.panY = cy - (cy - state.panY) * ratio;
        state.zoom = clamped;
        state.isFitted = false;
        applyStageTransform();
        post({ type: 'zoom', zoom: state.zoom });
      }

      function findNodeById(id) {
        if (!id) return null;
        return svgLayer.querySelector(`[data-trace-id="${CSS.escape(id)}"]`);
      }

      function boxForElement(el) {
        if (!el) return null;
        const r = el.getBoundingClientRect();
        const vr = viewport.getBoundingClientRect();
        if (r.width === 0 && r.height === 0) return null;
        return {
          left: r.left - vr.left,
          top: r.top - vr.top,
          width: r.width,
          height: r.height
        };
      }

      function updateOverlays() {
        const ar = artboard.getBoundingClientRect();
        const vr = viewport.getBoundingClientRect();
        const aLeft = ar.left - vr.left;
        const aTop = ar.top - vr.top;

        if (state.hasSVG || state.hasSource) {
          dimLabel.style.display = 'block';
          dimLabel.textContent = `${Math.round(state.width)} × ${Math.round(state.height)}`;
          dimLabel.style.left = `${Math.max(8, aLeft)}px`;
          dimLabel.style.top = `${Math.max(6, aTop - 24)}px`;
        } else {
          dimLabel.style.display = 'none';
        }

        // Compare split visual
        const isSplit = state.mode === 'compare' && state.compareStyle === 'split' && state.hasSource && state.hasSVG;
        if (isSplit) {
          svgLayer.style.clipPath = `inset(0 0 0 ${state.splitPct}%)`;
          const sx = aLeft + (ar.width * state.splitPct / 100);
          splitLine.style.display = 'block';
          splitLine.style.left = `${sx - 1}px`;
          splitLine.style.top = `${aTop}px`;
          splitLine.style.height = `${ar.height}px`;
          pillLeft.style.display = 'block';
          pillLeft.style.left = `${Math.max(8, aLeft + 10)}px`;
          pillLeft.style.top = `${Math.max(8, aTop + 10)}px`;
          pillRight.style.display = 'block';
          const rw = pillRight.offsetWidth || 38;
          pillRight.style.left = `${Math.min(vr.width - rw - 8, Math.max(8, aLeft + ar.width - rw - 10))}px`;
          pillRight.style.top = `${Math.max(8, aTop + 10)}px`;
        } else {
          svgLayer.style.clipPath = '';
          splitLine.style.display = 'none';
          pillLeft.style.display = 'none';
          pillRight.style.display = 'none';
        }

        // Selection & hover boxes (only in svg mode and not streaming)
        const showInteractive = state.mode === 'svg' && !state.streaming && state.hasSVG;
        if (showInteractive && state.selectedID) {
          const el = findNodeById(state.selectedID);
          const b = boxForElement(el);
          if (b) {
            selectBox.style.display = 'block';
            selectBox.style.left = `${b.left}px`;
            selectBox.style.top = `${b.top}px`;
            selectBox.style.width = `${b.width}px`;
            selectBox.style.height = `${b.height}px`;
          } else {
            selectBox.style.display = 'none';
          }
        } else {
          selectBox.style.display = 'none';
        }

        if (showInteractive && state.hoveredID && state.hoveredID !== state.selectedID && !state.dragEl) {
          const el = findNodeById(state.hoveredID);
          const b = boxForElement(el);
          if (b) {
            hoverBox.style.display = 'block';
            hoverBox.style.left = `${b.left}px`;
            hoverBox.style.top = `${b.top}px`;
            hoverBox.style.width = `${b.width}px`;
            hoverBox.style.height = `${b.height}px`;
            const semID = el.getAttribute('id');
            hoverTag.textContent = semID ? `#${semID} · ${el.tagName}` : el.tagName;
          } else {
            hoverBox.style.display = 'none';
          }
        } else {
          hoverBox.style.display = 'none';
        }
      }

      function applyViewVisibility() {
        if (state.mode === 'source') {
          sourceLayer.style.display = state.hasSource ? 'block' : 'none';
          svgLayer.style.display = 'none';
          svgLayer.style.opacity = '1';
        } else if (state.mode === 'compare') {
          sourceLayer.style.display = state.hasSource ? 'block' : 'none';
          svgLayer.style.display = state.hasSVG ? 'block' : 'none';
          svgLayer.style.opacity = state.compareStyle === 'overlay' ? String(state.overlayOpacity) : '1';
        } else {
          sourceLayer.style.display = 'none';
          svgLayer.style.display = state.hasSVG ? 'block' : 'none';
          svgLayer.style.opacity = '1';
        }
        updateOverlays();
      }

      function pickElement(target) {
        if (!target || !svgLayer.contains(target)) return null;
        let cur = target;
        while (cur && cur !== svgLayer) {
          if (cur.hasAttribute && cur.hasAttribute('data-trace-id')) {
            if (cur.tagName.toLowerCase() === 'svg') return null;
            return cur;
          }
          cur = cur.parentElement;
        }
        return null;
      }

      function screenDeltaToSVG(el, dxScreen, dyScreen) {
        const svg = svgLayer.querySelector('svg');
        if (!svg) return { dx: dxScreen / state.zoom, dy: dyScreen / state.zoom };
        const parent = el.parentNode;
        const ctm = (parent && parent.getScreenCTM) ? parent.getScreenCTM() : svg.getScreenCTM();
        if (!ctm) return { dx: dxScreen / state.zoom, dy: dyScreen / state.zoom };
        const inv = ctm.inverse();
        const dx = inv.a * dxScreen + inv.c * dyScreen;
        const dy = inv.b * dxScreen + inv.d * dyScreen;
        return { dx, dy };
      }

      // Split knob drag
      splitKnob.addEventListener('pointerdown', (e) => {
        e.stopPropagation();
        state.draggingSplit = true;
        splitKnob.setPointerCapture(e.pointerId);
      });

      window.addEventListener('pointermove', (e) => {
        if (state.draggingSplit) {
          const ar = artboard.getBoundingClientRect();
          const pct = ((e.clientX - ar.left) / ar.width) * 100;
          state.splitPct = Math.max(0, Math.min(100, pct));
          updateOverlays();
          return;
        }
        if (state.panning) {
          state.panX = state.panOriginX + (e.clientX - state.panStartX);
          state.panY = state.panOriginY + (e.clientY - state.panStartY);
          state.isFitted = false;
          applyStageTransform();
          return;
        }
        if (state.dragEl) {
          const dxS = e.clientX - state.dragStartClientX;
          const dyS = e.clientY - state.dragStartClientY;
          if (!state.dragMoved && Math.hypot(dxS, dyS) < 3) return;
          state.dragMoved = true;
          const { dx, dy } = screenDeltaToSVG(state.dragEl, dxS, dyS);
          state.dragSvgDX = dx;
          state.dragSvgDY = dy;
          const prefix = `translate(${dx.toFixed(2)} ${dy.toFixed(2)})`;
          state.dragEl.setAttribute('transform', state.dragOrigTransform ? `${prefix} ${state.dragOrigTransform}` : prefix);
          updateOverlays();
          return;
        }
        if (state.mode === 'svg' && !state.streaming && !state.spaceDown) {
          const el = pickElement(e.target);
          const id = el ? el.getAttribute('data-trace-id') : '';
          if (id !== state.hoveredID) {
            state.hoveredID = id;
            updateOverlays();
            post({ type: 'hover', id });
          }
        }
      });

      window.addEventListener('pointerup', (e) => {
        if (state.draggingSplit) {
          state.draggingSplit = false;
          return;
        }
        if (state.panning) {
          state.panning = false;
          viewport.classList.remove('active');
          return;
        }
        if (state.dragEl) {
          const el = state.dragEl;
          const id = state.dragID;
          const moved = state.dragMoved;
          const dx = state.dragSvgDX;
          const dy = state.dragSvgDY;
          if (moved) {
            // Restore original attribute briefly; Swift will apply canonical transform
            if (state.dragOrigTransform) el.setAttribute('transform', state.dragOrigTransform);
            else el.removeAttribute('transform');
            post({ type: 'move', id, dx, dy });
          }
          state.dragEl = null;
          state.dragID = '';
          state.dragMoved = false;
          return;
        }
      });

      viewport.addEventListener('pointerdown', (e) => {
        if (e.button === 1 || state.spaceDown) {
          state.panning = true;
          state.panStartX = e.clientX;
          state.panStartY = e.clientY;
          state.panOriginX = state.panX;
          state.panOriginY = state.panY;
          viewport.classList.add('active');
          return;
        }
        if (e.button !== 0 || state.mode !== 'svg' || state.streaming) return;

        const el = pickElement(e.target);
        if (el) {
          const id = el.getAttribute('data-trace-id') || '';
          if (id !== state.selectedID) {
            state.selectedID = id;
            updateOverlays();
            post({ type: 'select', id });
          }
          state.dragEl = el;
          state.dragID = id;
          state.dragStartClientX = e.clientX;
          state.dragStartClientY = e.clientY;
          state.dragMoved = false;
          state.dragOrigTransform = el.getAttribute('transform') || '';
          state.dragSvgDX = 0;
          state.dragSvgDY = 0;
        } else {
          if (state.selectedID) {
            state.selectedID = '';
            updateOverlays();
            post({ type: 'select', id: '' });
          }
        }
      });

      viewport.addEventListener('wheel', (e) => {
        e.preventDefault();
        const vr = viewport.getBoundingClientRect();
        const cx = e.clientX - vr.left;
        const cy = e.clientY - vr.top;
        if (e.ctrlKey || e.metaKey) {
          const factor = Math.exp(-e.deltaY * 0.01);
          setZoomAt(state.zoom * factor, cx, cy);
        } else {
          state.panX -= e.deltaX;
          state.panY -= e.deltaY;
          state.isFitted = false;
          applyStageTransform();
        }
      }, { passive: false });

      viewport.addEventListener('dblclick', (e) => {
        if (!pickElement(e.target)) {
          fitToViewport();
        }
      });

      window.addEventListener('keydown', (e) => {
        if (e.code === 'Space' && !state.spaceDown) {
          state.spaceDown = true;
          viewport.classList.add('panning');
        }
      });
      window.addEventListener('keyup', (e) => {
        if (e.code === 'Space') {
          state.spaceDown = false;
          viewport.classList.remove('panning', 'active');
        }
      });

      const ro = new ResizeObserver(() => {
        const vw = viewport.clientWidth || 0;
        const vh = viewport.clientHeight || 0;
        if (vw < 40 || vh < 40) return;
        if (state.isFitted || state.lastVW === 0 || state.lastVH === 0) {
          fitToViewport();
        } else {
          state.panX += (vw - state.lastVW) / 2;
          state.panY += (vh - state.lastVH) / 2;
          state.lastVW = vw;
          state.lastVH = vh;
          applyStageTransform();
        }
      });
      ro.observe(viewport);

      // Bridge API
      window.TraceCanvas = {
        setTheme({ darkChrome, background, sourceLabel }) {
          document.body.classList.toggle('dark', !!darkChrome);
          artboard.classList.remove('bg-checkerboard', 'bg-light', 'bg-dark');
          artboard.classList.add(`bg-${background || 'checkerboard'}`);
          if (sourceLabel) {
            pillLeft.textContent = sourceLabel;
          }
        },
        setSourceImage({ dataURL, width, height }) {
          state.hasSource = !!dataURL;
          if (dataURL) sourceImg.src = dataURL;
          else sourceImg.removeAttribute('src');
          if (!state.hasSVG && width > 0 && height > 0) {
            state.width = width;
            state.height = height;
            artboard.style.width = `${width}px`;
            artboard.style.height = `${height}px`;
          }
          applyViewVisibility();
          if (state.hasSource && !state.hasSVG) fitToViewport();
        },
        setSVG({ svg, width, height, streaming, fit }) {
          const nextSVG = svg || '';
          const svgChanged = state.lastRenderedSVG !== nextSVG;
          state.streaming = !!streaming;
          state.hasSVG = nextSVG.trim().length > 0;
          if (width > 0 && height > 0) {
            state.width = width;
            state.height = height;
            artboard.style.width = `${width}px`;
            artboard.style.height = `${height}px`;
          }
          if (svgChanged) {
            state.lastRenderedSVG = nextSVG;
            svgLayer.innerHTML = nextSVG;
            const svgEl = svgLayer.querySelector('svg');
            if (svgEl) {
              svgEl.setAttribute('width', '100%');
              svgEl.setAttribute('height', '100%');
            }
          }
          applyViewVisibility();
          if (fit) fitToViewport();
          else updateOverlays();
        },
        setViewMode({ mode, compareStyle, overlayOpacity, refit }) {
          state.mode = mode || 'svg';
          state.compareStyle = compareStyle || 'split';
          state.overlayOpacity = typeof overlayOpacity === 'number' ? overlayOpacity : 0.65;
          applyViewVisibility();
          if (refit) fitToViewport();
        },
        setSelection({ id }) {
          state.selectedID = id || '';
          updateOverlays();
        },
        setHover({ id }) {
          state.hoveredID = id || '';
          updateOverlays();
        },
        fit() {
          fitToViewport();
        },
        zoomBy(factor) {
          const vw = viewport.clientWidth || 800;
          const vh = viewport.clientHeight || 600;
          setZoomAt(state.zoom * factor, vw / 2, vh / 2);
        },
        setZoom(z) {
          const vw = viewport.clientWidth || 800;
          const vh = viewport.clientHeight || 600;
          setZoomAt(z, vw / 2, vh / 2);
        },
        exportPNG({ svg, width, height }) {
          return new Promise((resolve) => {
            try {
              const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
              const url = URL.createObjectURL(blob);
              const img = new Image();
              img.onload = () => {
                const canvas = document.createElement('canvas');
                canvas.width = width;
                canvas.height = height;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(img, 0, 0, width, height);
                URL.revokeObjectURL(url);
                resolve(canvas.toDataURL('image/png'));
              };
              img.onerror = () => {
                URL.revokeObjectURL(url);
                resolve('');
              };
              img.src = url;
            } catch (e) {
              resolve('');
            }
          });
        }
      };
    })();
    </script>
    </body>
    </html>
    """
}
