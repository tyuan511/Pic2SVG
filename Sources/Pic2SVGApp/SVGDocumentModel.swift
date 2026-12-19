// SVGDocumentModel.swift — Lossless XMLDocument-backed SVG DOM model with
// layer tree projection, attribute & transform editing, palette extraction,
// layer reordering/grouping, and undo/redo history.

import AppKit
import Foundation
import SwiftUI

// MARK: - Color utilities

enum SVGColor {
    static let namedColors: [String: String] = [
        "black": "#000000", "white": "#FFFFFF", "red": "#FF0000", "green": "#008000",
        "blue": "#0000FF", "yellow": "#FFFF00", "cyan": "#00FFFF", "magenta": "#FF00FF",
        "gray": "#808080", "grey": "#808080", "silver": "#C0C0C0", "maroon": "#800000",
        "olive": "#808000", "lime": "#00FF00", "aqua": "#00FFFF", "teal": "#008080",
        "navy": "#000080", "fuchsia": "#FF00FF", "purple": "#800080", "orange": "#FFA500",
        "pink": "#FFC0CB", "brown": "#A52A2A", "gold": "#FFD700", "indigo": "#4B0082",
        "violet": "#EE82EE", "coral": "#FF7F50", "crimson": "#DC143C", "darkblue": "#00008B",
        "darkgreen": "#006400", "darkgray": "#A9A9A9", "darkgrey": "#A9A9A9",
        "lightgray": "#D3D3D3", "lightgrey": "#D3D3D3", "lightblue": "#ADD8E6",
        "lightgreen": "#90EE90", "skyblue": "#87CEEB", "steelblue": "#4682B4",
        "slategray": "#708090", "slategrey": "#708090", "whitesmoke": "#F5F5F5",
        "ivory": "#FFFFF0", "beige": "#F5F5DC", "tan": "#D2B48C", "khaki": "#F0E68C"
    ]

    /// Normalizes a CSS/SVG color value to `#RRGGBB` (uppercase) if it represents a solid color.
    static func normalizedHex(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let s = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if s.isEmpty || s == "none" || s == "transparent" || s == "currentcolor" || s.hasPrefix("url(") {
            return nil
        }
        if let named = namedColors[s] {
            return named
        }
        if s.hasPrefix("#") {
            let hex = String(s.dropFirst())
            if hex.count == 3, hex.allSatisfy(\.isHexDigit) {
                let chars = Array(hex)
                return "#\(chars[0])\(chars[0])\(chars[1])\(chars[1])\(chars[2])\(chars[2])".uppercased()
            }
            if hex.count == 6, hex.allSatisfy(\.isHexDigit) {
                return "#\(hex)".uppercased()
            }
            if hex.count == 8, hex.allSatisfy(\.isHexDigit) {
                return "#\(hex.prefix(6))".uppercased()
            }
        }
        if s.hasPrefix("rgb("), s.hasSuffix(")") {
            let inner = s.dropFirst(4).dropLast()
            let parts = inner.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
            if parts.count >= 3 {
                let r = max(0, min(255, parts[0]))
                let g = max(0, min(255, parts[1]))
                let b = max(0, min(255, parts[2]))
                return String(format: "#%02X%02X%02X", r, g, b)
            }
        }
        return nil
    }

    static func color(from raw: String?) -> Color? {
        guard let hex = normalizedHex(raw) else { return nil }
        let str = String(hex.dropFirst())
        guard let val = UInt64(str, radix: 16) else { return nil }
        let r = Double((val >> 16) & 0xFF) / 255.0
        let g = Double((val >> 8) & 0xFF) / 255.0
        let b = Double(val & 0xFF) / 255.0
        return Color(red: r, green: g, blue: b)
    }

    static func hex(from color: Color) -> String {
        let ns = NSColor(color).usingColorSpace(.sRGB) ?? NSColor(color)
        let r = Int(round(max(0, min(1, ns.redComponent)) * 255))
        let g = Int(round(max(0, min(1, ns.greenComponent)) * 255))
        let b = Int(round(max(0, min(1, ns.blueComponent)) * 255))
        return String(format: "#%02X%02X%02X", r, g, b)
    }
}

// MARK: - Transform helper

struct SVGTransform: Equatable {
    var dx: Double = 0
    var dy: Double = 0
    var rotate: Double = 0
    var scale: Double = 1
    var extraPrefix: String = ""

    var isIdentity: Bool {
        abs(dx) < 0.001 && abs(dy) < 0.001 && abs(rotate) < 0.001 && abs(scale - 1) < 0.0005 && extraPrefix.isEmpty
    }

    private static let transformRegex = try! NSRegularExpression(pattern: #"([a-zA-Z]+)\s*\(([^)]*)\)"#)

    static func parse(_ raw: String?) -> SVGTransform {
        guard let raw, !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return SVGTransform()
        }
        var result = SVGTransform()
        let ns = raw as NSString
        let matches = transformRegex.matches(in: raw, range: NSRange(location: 0, length: ns.length))
        var extras: [String] = []

        for m in matches {
            let fn = ns.substring(with: m.range(at: 1)).lowercased()
            let argsStr = ns.substring(with: m.range(at: 2))
            let nums = argsStr
                .replacingOccurrences(of: ",", with: " ")
                .split(whereSeparator: { $0.isWhitespace })
                .compactMap { Double($0) }

            switch fn {
            case "translate" where !nums.isEmpty:
                result.dx += nums[0]
                if nums.count >= 2 { result.dy += nums[1] }
            case "rotate" where !nums.isEmpty:
                result.rotate += nums[0]
            case "scale" where !nums.isEmpty:
                result.scale *= nums[0]
            default:
                extras.append(ns.substring(with: m.range))
            }
        }
        result.extraPrefix = extras.joined(separator: " ")
        return result
    }

    func formatted() -> String? {
        var parts: [String] = []
        if !extraPrefix.isEmpty {
            parts.append(extraPrefix)
        }
        if abs(dx) >= 0.01 || abs(dy) >= 0.01 {
            parts.append("translate(\(Self.fmt(dx)) \(Self.fmt(dy)))")
        }
        if abs(rotate) >= 0.01 {
            parts.append("rotate(\(Self.fmt(rotate)))")
        }
        if abs(scale - 1) >= 0.001 {
            parts.append("scale(\(Self.fmt(scale)))")
        }
        return parts.isEmpty ? nil : parts.joined(separator: " ")
    }

    private static func fmt(_ v: Double) -> String {
        let rounded = (v * 100).rounded() / 100
        if rounded == rounded.rounded() {
            return String(Int(rounded))
        }
        return String(format: "%.2f", rounded)
            .replacingOccurrences(of: #"0+$"#, with: "", options: .regularExpression)
            .replacingOccurrences(of: #"\.$"#, with: "", options: .regularExpression)
    }
}

// MARK: - Layer tree projection

enum SVGNewElementKind: String, CaseIterable, Identifiable {
    case rect
    case circle
    case ellipse
    case line
    case text

    var id: String { rawValue }

    var title: String {
        switch self {
        case .rect: return L10n.s("矩形", "Rectangle")
        case .circle: return L10n.s("圆形", "Circle")
        case .ellipse: return L10n.s("椭圆", "Ellipse")
        case .line: return L10n.s("直线", "Line")
        case .text: return L10n.s("文本", "Text")
        }
    }

    var symbolName: String {
        switch self {
        case .rect: return "rectangle"
        case .circle: return "circle"
        case .ellipse: return "oval"
        case .line: return "line.diagonal"
        case .text: return "textformat"
        }
    }
}

struct SVGNodeItem: Identifiable, Equatable {
    let id: String              // internal data-trace-id
    let parentID: String?
    let tag: String             // svg, g, path, rect, circle, text, ...
    let elementID: String?      // semantic id="..."
    let fill: String?
    let effectiveFill: String?
    let stroke: String?
    let effectiveStroke: String?
    let strokeWidth: Double?
    let opacity: Double
    let isHidden: Bool
    let textContent: String?
    let fontSize: Double?
    let fontWeight: String?
    let textAnchor: String?
    let pathData: String?
    let geomAttrs: [String: Double]
    let transform: SVGTransform
    let depth: Int
    let childCount: Int
    var children: [SVGNodeItem]

    var displayName: String {
        if let elementID, !elementID.isEmpty {
            return elementID
        }
        if let textContent {
            let trimmed = textContent.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                return trimmed.count > 24 ? String(trimmed.prefix(24)) + "…" : trimmed
            }
        }
        return tag
    }

    var isContainer: Bool {
        tag == "svg" || tag == "g" || tag == "defs" || tag == "clipPath" || tag == "mask"
    }

    var symbolName: String {
        switch tag {
        case "svg": return "doc.richtext"
        case "g": return "folder"
        case "path": return "scribble.variable"
        case "rect": return "rectangle"
        case "circle", "ellipse": return "circle"
        case "line", "polyline": return "line.diagonal"
        case "polygon": return "hexagon"
        case "text", "tspan": return "textformat"
        case "image": return "photo"
        case "defs", "linearGradient", "radialGradient", "clipPath", "mask": return "slider.horizontal.3"
        default: return "square.dashed"
        }
    }

    var swatchColor: Color? {
        if let c = SVGColor.color(from: effectiveFill) { return c }
        if let c = SVGColor.color(from: effectiveStroke) { return c }
        return nil
    }
}

struct PaletteSwatch: Identifiable, Equatable {
    let hex: String
    let count: Int
    var id: String { hex }
    var color: Color { SVGColor.color(from: hex) ?? .gray }
}

// MARK: - Document Model

@MainActor
final class SVGDocumentModel: ObservableObject {
    static let traceIDAttr = "data-trace-id"

    @Published private(set) var rootNode: SVGNodeItem?
    @Published private(set) var flatNodes: [SVGNodeItem] = []
    @Published private(set) var nodeIndex: [String: SVGNodeItem] = [:]
    @Published private(set) var palette: [PaletteSwatch] = []
    @Published private(set) var viewBox: String?
    @Published private(set) var canvasWidth: Double = 1024
    @Published private(set) var canvasHeight: Double = 1024
    @Published private(set) var elementCount: Int = 0
    @Published private(set) var groupCount: Int = 0
    @Published private(set) var instrumentedSVG: String = ""
    @Published private(set) var revision: Int = 0
    private var cleanSVGCache: String?

    /// Lazily serialized pretty-printed SVG without internal `data-trace-id` attributes.
    /// Avoids deep-copying and formatting the entire XML tree on every interactive edit.
    var cleanSVG: String {
        if let cached = cleanSVGCache { return cached }
        guard let root = xmlDoc?.rootElement() else { return "" }
        let formatted = makeCleanSVG(from: root)
        cleanSVGCache = formatted
        return formatted
    }

    @Published private(set) var selectedNodeIDs: Set<String> = []
    @Published private var primarySelectedID: String?
    @Published var hoveredNodeID: String?

    /// Primary selected node ID (for single-element editors).
    /// Setting this replaces the multi-selection with a single element (or clears it).
    var selectedNodeID: String? {
        get {
            if let p = primarySelectedID, selectedNodeIDs.contains(p) { return p }
            return selectedNodeIDs.first
        }
        set {
            if let id = newValue {
                selectedNodeIDs = [id]
                primarySelectedID = id
            } else {
                selectedNodeIDs = []
                primarySelectedID = nil
            }
        }
    }

    var selectedNodes: [SVGNodeItem] {
        flatNodes.filter { selectedNodeIDs.contains($0.id) }
    }

    var isMultiSelected: Bool { selectedNodeIDs.count > 1 }

    /// Toggles `nodeID` in the current selection (for Cmd-click).
    func toggleSelection(nodeID: String) {
        if selectedNodeIDs.contains(nodeID) {
            selectedNodeIDs.remove(nodeID)
            if primarySelectedID == nodeID {
                primarySelectedID = selectedNodeIDs.first
            }
        } else {
            selectedNodeIDs.insert(nodeID)
            primarySelectedID = nodeID
        }
    }

    /// Selects a contiguous range between the primary selected item and `nodeID` (for Shift-click).
    func selectRange(to nodeID: String, in orderedIDs: [String]) {
        guard let anchor = selectedNodeID,
              let a = orderedIDs.firstIndex(of: anchor),
              let b = orderedIDs.firstIndex(of: nodeID) else {
            selectedNodeID = nodeID
            return
        }
        let lo = min(a, b)
        let hi = max(a, b)
        selectedNodeIDs = Set(orderedIDs[lo...hi])
        primarySelectedID = nodeID
    }

    /// Replaces (or appends to) selection with a set of IDs (e.g., from canvas marquee drag).
    func setSelection(_ ids: [String], additive: Bool = false) {
        let valid = ids.filter { id in
            guard let el = elementMap[id] else { return false }
            return el !== xmlDoc?.rootElement()
        }
        if additive {
            var next = selectedNodeIDs
            for id in valid { next.insert(id) }
            selectedNodeIDs = next
            if let last = valid.last { primarySelectedID = last }
        } else {
            selectedNodeIDs = Set(valid)
            primarySelectedID = valid.last
        }
    }

    func selectAllTopLevel() {
        guard let root = rootNode else { return }
        let ids = root.children
            .filter { !$0.isHidden && $0.tag != "defs" && $0.tag != "style" && $0.tag != "title" && $0.tag != "desc" }
            .map(\.id)
        setSelection(ids, additive: false)
    }

    func clearSelection() {
        selectedNodeIDs = []
        primarySelectedID = nil
    }

    @Published private(set) var canUndo: Bool = false
    @Published private(set) var canRedo: Bool = false

    /// Called whenever the user mutates the document (used for debounced history auto-save).
    var onDocumentEdited: (() -> Void)?

    private var xmlDoc: XMLDocument?
    private var elementMap: [String: XMLElement] = [:]
    private var nextIDCounter = 1

    private struct Snapshot {
        let instrumentedXML: String
        let selectedNodeIDs: Set<String>
        let primarySelectedID: String?
    }
    private var undoStack: [Snapshot] = []
    private var redoStack: [Snapshot] = []
    private let maxUndoDepth = 60
    private var lastUndoCoalesceKey: String?
    private var lastUndoTime: Date = .distantPast

    var selectedNode: SVGNodeItem? {
        guard let id = selectedNodeID else { return nil }
        return nodeIndex[id]
    }

    var isEmpty: Bool { xmlDoc == nil }

    // MARK: - Loading

    func clear() {
        xmlDoc = nil
        elementMap = [:]
        rootNode = nil
        flatNodes = []
        nodeIndex = [:]
        palette = []
        viewBox = nil
        elementCount = 0
        groupCount = 0
        instrumentedSVG = ""
        cleanSVGCache = nil
        selectedNodeIDs = []
        primarySelectedID = nil
        hoveredNodeID = nil
        undoStack.removeAll()
        redoStack.removeAll()
        canUndo = false
        canRedo = false
        revision &+= 1
    }

    @discardableResult
    func load(svgString: String, resetHistory: Bool = true) -> Bool {
        guard let doc = try? XMLDocument(xmlString: svgString, options: [.nodePreserveWhitespace]) else {
            return false
        }
        guard let root = doc.rootElement(), root.name == "svg" else {
            return false
        }
        if resetHistory {
            undoStack.removeAll()
            redoStack.removeAll()
            canUndo = false
            canRedo = false
            selectedNodeIDs = []
            primarySelectedID = nil
            hoveredNodeID = nil
            nextIDCounter = 1
        }
        xmlDoc = doc
        assignMissingIDs(root)
        rebuildProjection(notifyEdit: false)
        return true
    }

    @discardableResult
    func applyRawCode(_ raw: String) -> String? {
        do {
            let doc = try XMLDocument(xmlString: raw, options: [.nodePreserveWhitespace])
            guard let root = doc.rootElement(), root.name == "svg" else {
                return L10n.s("根节点必须是 <svg>", "Root element must be <svg>")
            }
            pushUndoSnapshot()
            xmlDoc = doc
            assignMissingIDs(root)
            rebuildProjection(notifyEdit: true)
            selectedNodeIDs = selectedNodeIDs.filter { elementMap[$0] != nil }
            if let p = primarySelectedID, elementMap[p] == nil {
                primarySelectedID = selectedNodeIDs.first
            }
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    // MARK: - Undo / Redo

    private func pushUndoSnapshot(coalesceKey: String? = nil) {
        guard !instrumentedSVG.isEmpty else { return }
        let now = Date()
        if let key = coalesceKey,
           key == lastUndoCoalesceKey,
           now.timeIntervalSince(lastUndoTime) < 0.75,
           !undoStack.isEmpty {
            lastUndoTime = now
            return
        }
        lastUndoCoalesceKey = coalesceKey
        lastUndoTime = now
        undoStack.append(Snapshot(instrumentedXML: instrumentedSVG, selectedNodeIDs: selectedNodeIDs, primarySelectedID: primarySelectedID))
        if undoStack.count > maxUndoDepth {
            undoStack.removeFirst(undoStack.count - maxUndoDepth)
        }
        redoStack.removeAll()
        canUndo = !undoStack.isEmpty
        canRedo = false
    }

    func undo() {
        guard let snap = undoStack.popLast() else { return }
        redoStack.append(Snapshot(instrumentedXML: instrumentedSVG, selectedNodeIDs: selectedNodeIDs, primarySelectedID: primarySelectedID))
        restore(snap)
    }

    func redo() {
        guard let snap = redoStack.popLast() else { return }
        undoStack.append(Snapshot(instrumentedXML: instrumentedSVG, selectedNodeIDs: selectedNodeIDs, primarySelectedID: primarySelectedID))
        restore(snap)
    }

    private func restore(_ snap: Snapshot) {
        if let doc = try? XMLDocument(xmlString: snap.instrumentedXML, options: [.nodePreserveWhitespace]) {
            xmlDoc = doc
            if let root = doc.rootElement() {
                assignMissingIDs(root)
            }
            selectedNodeIDs = snap.selectedNodeIDs
            primarySelectedID = snap.primarySelectedID
            rebuildProjection(notifyEdit: true)
        }
        canUndo = !undoStack.isEmpty
        canRedo = !redoStack.isEmpty
    }

    // MARK: - Element Mutations

    func toggleVisibility(nodeID: String) {
        guard let el = elementMap[nodeID], el !== xmlDoc?.rootElement() else { return }
        pushUndoSnapshot()
        let hidden = el.attribute(forName: "display")?.stringValue == "none"
        if hidden {
            el.removeAttribute(forName: "display")
        } else {
            setAttr(el, name: "display", value: "none")
        }
        rebuildProjection(notifyEdit: true)
    }

    func renameNode(nodeID: String, newID: String) {
        guard let el = elementMap[nodeID] else { return }
        let cleaned = newID.trimmingCharacters(in: .whitespacesAndNewlines)
        if el.attribute(forName: "id")?.stringValue == cleaned { return }
        pushUndoSnapshot()
        if cleaned.isEmpty {
            el.removeAttribute(forName: "id")
        } else {
            setAttr(el, name: "id", value: cleaned)
        }
        rebuildProjection(notifyEdit: true)
    }

    func setFill(nodeID: String, hex: String?) {
        guard let el = elementMap[nodeID] else { return }
        pushUndoSnapshot(coalesceKey: "fill:\(nodeID)")
        if let hex, !hex.isEmpty {
            setAttr(el, name: "fill", value: hex)
        } else {
            setAttr(el, name: "fill", value: "none")
        }
        rebuildProjection(notifyEdit: true)
    }

    func setStroke(nodeID: String, hex: String?) {
        guard let el = elementMap[nodeID] else { return }
        pushUndoSnapshot(coalesceKey: "stroke:\(nodeID)")
        if let hex, !hex.isEmpty {
            setAttr(el, name: "stroke", value: hex)
            if el.attribute(forName: "stroke-width") == nil {
                setAttr(el, name: "stroke-width", value: "2")
            }
        } else {
            el.removeAttribute(forName: "stroke")
            el.removeAttribute(forName: "stroke-width")
        }
        rebuildProjection(notifyEdit: true)
    }

    func setStrokeWidth(nodeID: String, width: Double) {
        guard let el = elementMap[nodeID] else { return }
        pushUndoSnapshot(coalesceKey: "strokeWidth:\(nodeID)")
        setAttr(el, name: "stroke-width", value: formatNum(max(0, width)))
        rebuildProjection(notifyEdit: true)
    }

    func setOpacity(nodeID: String, opacity: Double) {
        guard let el = elementMap[nodeID] else { return }
        let clamped = max(0, min(1, opacity))
        pushUndoSnapshot(coalesceKey: "opacity:\(nodeID)")
        if abs(clamped - 1.0) < 0.005 {
            el.removeAttribute(forName: "opacity")
        } else {
            setAttr(el, name: "opacity", value: formatNum(clamped))
        }
        rebuildProjection(notifyEdit: true)
    }

    func setText(nodeID: String, text: String) {
        guard let el = elementMap[nodeID] else { return }
        pushUndoSnapshot()
        el.stringValue = text
        if el.attribute(forName: "data-ocr") != nil {
            setAttr(el, name: "data-ocr", value: text)
        }
        rebuildProjection(notifyEdit: true)
    }

    func setFontSize(nodeID: String, size: Double) {
        guard let el = elementMap[nodeID] else { return }
        pushUndoSnapshot()
        setAttr(el, name: "font-size", value: formatNum(max(1, size)))
        rebuildProjection(notifyEdit: true)
    }

    func setFontWeight(nodeID: String, weight: String) {
        guard let el = elementMap[nodeID] else { return }
        pushUndoSnapshot()
        if weight.isEmpty || weight == "400" || weight == "normal" {
            el.removeAttribute(forName: "font-weight")
        } else {
            setAttr(el, name: "font-weight", value: weight)
        }
        rebuildProjection(notifyEdit: true)
    }

    func setTextAnchor(nodeID: String, anchor: String) {
        guard let el = elementMap[nodeID] else { return }
        pushUndoSnapshot()
        if anchor.isEmpty || anchor == "start" {
            el.removeAttribute(forName: "text-anchor")
        } else {
            setAttr(el, name: "text-anchor", value: anchor)
        }
        rebuildProjection(notifyEdit: true)
    }

    func setAttribute(nodeID: String, name: String, value: String?, coalesceKey: String? = nil) {
        guard let el = elementMap[nodeID] else { return }
        pushUndoSnapshot(coalesceKey: coalesceKey)
        if let value, !value.isEmpty {
            setAttr(el, name: name, value: value)
        } else {
            el.removeAttribute(forName: name)
        }
        rebuildProjection(notifyEdit: true)
    }

    func setNumericAttribute(nodeID: String, name: String, value: Double, coalesceKey: String? = nil) {
        guard let el = elementMap[nodeID] else { return }
        pushUndoSnapshot(coalesceKey: coalesceKey ?? "attr:\(nodeID):\(name)")
        setAttr(el, name: name, value: formatNum(value))
        rebuildProjection(notifyEdit: true)
    }

    func setCanvasSize(width: Double, height: Double) {
        guard let root = xmlDoc?.rootElement() else { return }
        let w = max(16, width)
        let h = max(16, height)
        pushUndoSnapshot()
        setAttr(root, name: "width", value: formatNum(w))
        setAttr(root, name: "height", value: formatNum(h))
        if let vb = root.attribute(forName: "viewBox")?.stringValue {
            let nums = vb.replacingOccurrences(of: ",", with: " ")
                .split(whereSeparator: { $0.isWhitespace })
                .compactMap { Double($0) }
            if nums.count == 4 {
                setAttr(root, name: "viewBox", value: "\(formatNum(nums[0])) \(formatNum(nums[1])) \(formatNum(w)) \(formatNum(h))")
            } else {
                setAttr(root, name: "viewBox", value: "0 0 \(formatNum(w)) \(formatNum(h))")
            }
        } else {
            setAttr(root, name: "viewBox", value: "0 0 \(formatNum(w)) \(formatNum(h))")
        }
        rebuildProjection(notifyEdit: true)
    }

    func setPathData(nodeID: String, d: String) {
        guard let el = elementMap[nodeID] else { return }
        pushUndoSnapshot()
        setAttr(el, name: "d", value: d)
        rebuildProjection(notifyEdit: true)
    }

    func setTransform(nodeID: String, transform: SVGTransform) {
        guard let el = elementMap[nodeID] else { return }
        pushUndoSnapshot()
        if let formatted = transform.formatted() {
            setAttr(el, name: "transform", value: formatted)
        } else {
            el.removeAttribute(forName: "transform")
        }
        rebuildProjection(notifyEdit: true)
    }

    func translateNode(nodeID: String, deltaX: Double, deltaY: Double) {
        guard abs(deltaX) > 0.01 || abs(deltaY) > 0.01 else { return }
        guard let el = elementMap[nodeID], el !== xmlDoc?.rootElement() else { return }
        pushUndoSnapshot()
        var tf = SVGTransform.parse(el.attribute(forName: "transform")?.stringValue)
        tf.dx += deltaX
        tf.dy += deltaY
        if let formatted = tf.formatted() {
            setAttr(el, name: "transform", value: formatted)
        } else {
            el.removeAttribute(forName: "transform")
        }
        rebuildProjection(notifyEdit: true)
    }

    /// Applies an interactive transform delta (from canvas drag-resize or drag-rotate).
    func applyTransformDelta(nodeID: String, deltaX: Double, deltaY: Double, scaleFactor: Double, rotateDelta: Double) {
        guard let el = elementMap[nodeID], el !== xmlDoc?.rootElement() else { return }
        pushUndoSnapshot()
        var tf = SVGTransform.parse(el.attribute(forName: "transform")?.stringValue)
        tf.dx += deltaX
        tf.dy += deltaY
        if abs(scaleFactor - 1.0) > 0.0005 {
            tf.scale = max(0.05, min(20.0, tf.scale * scaleFactor))
        }
        if abs(rotateDelta) > 0.01 {
            var nextRot = tf.rotate + rotateDelta
            while nextRot > 180 { nextRot -= 360 }
            while nextRot <= -180 { nextRot += 360 }
            tf.rotate = nextRot
        }
        if let formatted = tf.formatted() {
            setAttr(el, name: "transform", value: formatted)
        } else {
            el.removeAttribute(forName: "transform")
        }
        rebuildProjection(notifyEdit: true)
    }

    /// Inserts a basic vector shape or text element centered in the current viewBox.
    func addElement(_ kind: SVGNewElementKind) {
        guard let root = xmlDoc?.rootElement() else { return }
        pushUndoSnapshot()

        let base = min(canvasWidth, canvasHeight)
        let cx = canvasWidth / 2
        let cy = canvasHeight / 2
        let el: XMLElement

        switch kind {
        case .rect:
            let w = max(24, (base * 0.18).rounded())
            let h = max(18, (base * 0.12).rounded())
            el = XMLElement(name: "rect")
            setAttr(el, name: "x", value: formatNum(cx - w / 2))
            setAttr(el, name: "y", value: formatNum(cy - h / 2))
            setAttr(el, name: "width", value: formatNum(w))
            setAttr(el, name: "height", value: formatNum(h))
            setAttr(el, name: "rx", value: formatNum(max(4, (base * 0.012).rounded())))
            setAttr(el, name: "fill", value: "#3B82F6")
            setAttr(el, name: "stroke", value: "#1D4ED8")
            setAttr(el, name: "stroke-width", value: formatNum(max(1, (base * 0.004).rounded())))
        case .circle:
            let r = max(12, (base * 0.08).rounded())
            el = XMLElement(name: "circle")
            setAttr(el, name: "cx", value: formatNum(cx))
            setAttr(el, name: "cy", value: formatNum(cy))
            setAttr(el, name: "r", value: formatNum(r))
            setAttr(el, name: "fill", value: "#10B981")
            setAttr(el, name: "stroke", value: "#047857")
            setAttr(el, name: "stroke-width", value: formatNum(max(1, (base * 0.004).rounded())))
        case .ellipse:
            let rx = max(18, (base * 0.11).rounded())
            let ry = max(12, (base * 0.065).rounded())
            el = XMLElement(name: "ellipse")
            setAttr(el, name: "cx", value: formatNum(cx))
            setAttr(el, name: "cy", value: formatNum(cy))
            setAttr(el, name: "rx", value: formatNum(rx))
            setAttr(el, name: "ry", value: formatNum(ry))
            setAttr(el, name: "fill", value: "#F59E0B")
            setAttr(el, name: "stroke", value: "#B45309")
            setAttr(el, name: "stroke-width", value: formatNum(max(1, (base * 0.004).rounded())))
        case .line:
            let half = max(24, (base * 0.14).rounded())
            el = XMLElement(name: "line")
            setAttr(el, name: "x1", value: formatNum(cx - half))
            setAttr(el, name: "y1", value: formatNum(cy))
            setAttr(el, name: "x2", value: formatNum(cx + half))
            setAttr(el, name: "y2", value: formatNum(cy))
            setAttr(el, name: "stroke", value: "#374151")
            setAttr(el, name: "stroke-width", value: formatNum(max(2, (base * 0.006).rounded())))
            setAttr(el, name: "stroke-linecap", value: "round")
        case .text:
            let fs = max(14, (base * 0.04).rounded())
            el = XMLElement(name: "text")
            setAttr(el, name: "x", value: formatNum(cx))
            setAttr(el, name: "y", value: formatNum(cy))
            setAttr(el, name: "fill", value: "#111827")
            setAttr(el, name: "font-family", value: "-apple-system, BlinkMacSystemFont, sans-serif")
            setAttr(el, name: "font-size", value: formatNum(fs))
            setAttr(el, name: "text-anchor", value: "middle")
            el.stringValue = L10n.s("新文本", "New Text")
        }

        assignMissingIDs(el)
        root.addChild(el)
        selectedNodeID = el.attribute(forName: Self.traceIDAttr)?.stringValue
        rebuildProjection(notifyEdit: true)
    }

    func deleteNode(nodeID: String) {
        guard let el = elementMap[nodeID], el !== xmlDoc?.rootElement() else { return }
        pushUndoSnapshot()
        el.detach()
        if selectedNodeID == nodeID {
            selectedNodeID = nil
        }
        rebuildProjection(notifyEdit: true)
    }

    func duplicateNode(nodeID: String) {
        guard let el = elementMap[nodeID],
              el !== xmlDoc?.rootElement(),
              let parent = el.parent as? XMLElement else { return }
        pushUndoSnapshot()
        guard let copy = el.copy() as? XMLElement else { return }
        stripTraceIDsRecursively(copy)
        if let oldID = copy.attribute(forName: "id")?.stringValue, !oldID.isEmpty {
            setAttr(copy, name: "id", value: "\(oldID)-copy")
        }
        // Slight offset so duplicate is immediately visible on canvas
        var tf = SVGTransform.parse(copy.attribute(forName: "transform")?.stringValue)
        tf.dx += 16
        tf.dy += 16
        if let f = tf.formatted() {
            setAttr(copy, name: "transform", value: f)
        }
        assignMissingIDs(copy)
        let idx = el.index
        parent.insertChild(copy, at: idx + 1)
        selectedNodeID = copy.attribute(forName: Self.traceIDAttr)?.stringValue
        rebuildProjection(notifyEdit: true)
    }

    func moveSibling(nodeID: String, delta: Int) {
        guard let el = elementMap[nodeID],
              el !== xmlDoc?.rootElement(),
              let parent = el.parent as? XMLElement else { return }
        let siblingElements = (parent.children ?? []).compactMap { $0 as? XMLElement }
        guard let currentPos = siblingElements.firstIndex(where: { $0 === el }) else { return }
        let targetPos = currentPos + delta
        guard targetPos >= 0 && targetPos < siblingElements.count else { return }
        pushUndoSnapshot()
        let targetEl = siblingElements[targetPos]
        let targetRawIdx = targetEl.index
        let srcRawIdx = el.index
        el.detach()
        // When moving forward (down in XML), detaching shifts targetRawIdx left by 1,
        // so inserting at targetRawIdx places `el` directly AFTER `targetEl`.
        let insertIdx = delta > 0 ? min(targetRawIdx, parent.childCount) : min(targetRawIdx, parent.childCount)
        _ = srcRawIdx
        parent.insertChild(el, at: insertIdx)
        rebuildProjection(notifyEdit: true)
    }

    func bringToFront(nodeID: String) {
        guard let el = elementMap[nodeID],
              el !== xmlDoc?.rootElement(),
              let parent = el.parent as? XMLElement else { return }
        let siblings = (parent.children ?? []).compactMap { $0 as? XMLElement }
        guard siblings.last !== el else { return }
        pushUndoSnapshot()
        el.detach()
        parent.addChild(el)
        rebuildProjection(notifyEdit: true)
    }

    func sendToBack(nodeID: String) {
        guard let el = elementMap[nodeID],
              el !== xmlDoc?.rootElement(),
              let parent = el.parent as? XMLElement else { return }
        let siblings = (parent.children ?? []).compactMap { $0 as? XMLElement }
        guard siblings.first !== el else { return }
        pushUndoSnapshot()
        el.detach()
        parent.insertChild(el, at: 0)
        rebuildProjection(notifyEdit: true)
    }

    /// Reorders `sourceID` relative to `targetID`.
    /// If `intoGroup` is true and `targetID` is `<g>`/`<svg>`, appends as child; otherwise inserts before `targetID`.
    func reorderNode(sourceID: String, targetID: String, intoGroup: Bool = false) {
        guard sourceID != targetID,
              let src = elementMap[sourceID],
              let dst = elementMap[targetID],
              src !== xmlDoc?.rootElement() else { return }
        // Prevent dropping a node into its own descendant
        var ancestor: XMLNode? = dst
        while let cur = ancestor {
            if cur === src { return }
            ancestor = cur.parent
        }

        pushUndoSnapshot()
        if intoGroup && (dst.name == "g" || dst.name == "svg") {
            src.detach()
            dst.addChild(src)
        } else if let dstParent = dst.parent as? XMLElement {
            let srcWasBefore = (src.parent === dstParent) && (src.index < dst.index)
            let dstIdx = dst.index
            src.detach()
            let adjusted = srcWasBefore ? max(0, dstIdx - 1) : dstIdx
            dstParent.insertChild(src, at: min(adjusted, dstParent.childCount))
        }
        rebuildProjection(notifyEdit: true)
    }

    func wrapInGroup(nodeID: String) {
        guard let el = elementMap[nodeID],
              el !== xmlDoc?.rootElement(),
              let parent = el.parent as? XMLElement else { return }
        pushUndoSnapshot()
        let idx = el.index
        let group = XMLElement(name: "g")
        let baseName = el.attribute(forName: "id")?.stringValue ?? "group"
        setAttr(group, name: "id", value: "\(baseName)-group")
        el.detach()
        group.addChild(el)
        assignMissingIDs(group)
        parent.insertChild(group, at: min(idx, parent.childCount))
        selectedNodeID = group.attribute(forName: Self.traceIDAttr)?.stringValue
        rebuildProjection(notifyEdit: true)
    }

    func ungroup(nodeID: String) {
        guard let el = elementMap[nodeID],
              el.name == "g",
              let parent = el.parent as? XMLElement else { return }
        pushUndoSnapshot()
        let idx = el.index
        let childElements = (el.children ?? []).compactMap { $0 as? XMLElement }
        let groupTransform = el.attribute(forName: "transform")?.stringValue
        el.detach()
        var insertAt = min(idx, parent.childCount)
        for child in childElements {
            child.detach()
            if let gt = groupTransform, !gt.isEmpty {
                let existing = child.attribute(forName: "transform")?.stringValue ?? ""
                setAttr(child, name: "transform", value: existing.isEmpty ? gt : "\(gt) \(existing)")
            }
            parent.insertChild(child, at: insertAt)
            insertAt += 1
        }
        selectedNodeID = childElements.first?.attribute(forName: Self.traceIDAttr)?.stringValue
        rebuildProjection(notifyEdit: true)
    }

    // MARK: - Document-level Tools (Phase 2)

    /// Batch-replaces a color across all elements in the document.
    func replaceColor(fromHex: String, toHex: String) {
        guard let root = xmlDoc?.rootElement() else { return }
        let targetNorm = SVGColor.normalizedHex(fromHex) ?? fromHex.uppercased()
        let newHex = SVGColor.normalizedHex(toHex) ?? toHex.uppercased()
        if targetNorm == newHex { return }

        pushUndoSnapshot()
        func walk(_ el: XMLElement) {
            for attrName in ["fill", "stroke", "stop-color"] {
                if let val = el.attribute(forName: attrName)?.stringValue,
                   SVGColor.normalizedHex(val) == targetNorm {
                    setAttr(el, name: attrName, value: newHex)
                }
            }
            for child in (el.children ?? []).compactMap({ $0 as? XMLElement }) {
                walk(child)
            }
        }
        walk(root)
        rebuildProjection(notifyEdit: true)
    }

    /// Removes empty `<g>` groups and hidden elements if desired.
    func removeEmptyGroups() -> Int {
        guard let root = xmlDoc?.rootElement() else { return 0 }
        var removed = 0
        func collectEmpty(_ el: XMLElement) -> [XMLElement] {
            var empties: [XMLElement] = []
            for child in (el.children ?? []).compactMap({ $0 as? XMLElement }) {
                empties.append(contentsOf: collectEmpty(child))
                if child.name == "g" && (child.children ?? []).compactMap({ $0 as? XMLElement }).isEmpty {
                    empties.append(child)
                }
            }
            return empties
        }
        let targets = collectEmpty(root)
        guard !targets.isEmpty else { return 0 }
        pushUndoSnapshot()
        for t in targets {
            t.detach()
            removed += 1
        }
        if let sel = selectedNodeID, elementMap[sel] == nil {
            selectedNodeID = nil
        }
        rebuildProjection(notifyEdit: true)
        return removed
    }

    // MARK: - Batch Multi-Selection Mutations

    /// Keeps only topmost selected elements (drops descendants whose ancestor is also selected)
    /// so batch move/group/delete never double-applies transforms or detaches already-moved children.
    private func topmostSelectedElements(from ids: Set<String>) -> [XMLElement] {
        let root = xmlDoc?.rootElement()
        var chosen: [XMLElement] = []
        for id in ids {
            guard let el = elementMap[id], el !== root else { continue }
            var cur = el.parent
            var hasSelectedAncestor = false
            while let anc = cur as? XMLElement {
                if let tid = anc.attribute(forName: Self.traceIDAttr)?.stringValue, ids.contains(tid) {
                    hasSelectedAncestor = true
                    break
                }
                cur = anc.parent
            }
            if !hasSelectedAncestor {
                chosen.append(el)
            }
        }
        return chosen
    }

    func applyBatchMoves(_ moves: [(id: String, dx: Double, dy: Double)]) {
        let valid = moves.filter { (abs($0.dx) > 0.01 || abs($0.dy) > 0.01) && elementMap[$0.id] != nil && elementMap[$0.id] !== xmlDoc?.rootElement() }
        guard !valid.isEmpty else { return }
        pushUndoSnapshot()
        for m in valid {
            guard let el = elementMap[m.id] else { continue }
            var tf = SVGTransform.parse(el.attribute(forName: "transform")?.stringValue)
            tf.dx += m.dx
            tf.dy += m.dy
            if let formatted = tf.formatted() {
                setAttr(el, name: "transform", value: formatted)
            } else {
                el.removeAttribute(forName: "transform")
            }
        }
        rebuildProjection(notifyEdit: true)
    }

    func translateNodes(nodeIDs: Set<String>, deltaX: Double, deltaY: Double) {
        guard abs(deltaX) > 0.01 || abs(deltaY) > 0.01 else { return }
        let els = topmostSelectedElements(from: nodeIDs)
        guard !els.isEmpty else { return }
        pushUndoSnapshot()
        for el in els {
            var tf = SVGTransform.parse(el.attribute(forName: "transform")?.stringValue)
            tf.dx += deltaX
            tf.dy += deltaY
            if let formatted = tf.formatted() {
                setAttr(el, name: "transform", value: formatted)
            } else {
                el.removeAttribute(forName: "transform")
            }
        }
        rebuildProjection(notifyEdit: true)
    }

    func setFill(nodeIDs: Set<String>, hex: String?) {
        let els = nodeIDs.compactMap { elementMap[$0] }.filter { $0 !== xmlDoc?.rootElement() }
        guard !els.isEmpty else { return }
        pushUndoSnapshot(coalesceKey: "batchFill")
        let val = (hex?.isEmpty == false) ? hex! : "none"
        for el in els { setAttr(el, name: "fill", value: val) }
        rebuildProjection(notifyEdit: true)
    }

    func setStroke(nodeIDs: Set<String>, hex: String?) {
        let els = nodeIDs.compactMap { elementMap[$0] }.filter { $0 !== xmlDoc?.rootElement() }
        guard !els.isEmpty else { return }
        pushUndoSnapshot(coalesceKey: "batchStroke")
        for el in els {
            if let hex, !hex.isEmpty {
                setAttr(el, name: "stroke", value: hex)
                if el.attribute(forName: "stroke-width") == nil {
                    setAttr(el, name: "stroke-width", value: "2")
                }
            } else {
                el.removeAttribute(forName: "stroke")
                el.removeAttribute(forName: "stroke-width")
            }
        }
        rebuildProjection(notifyEdit: true)
    }

    func setStrokeWidth(nodeIDs: Set<String>, width: Double) {
        let els = nodeIDs.compactMap { elementMap[$0] }.filter { $0 !== xmlDoc?.rootElement() }
        guard !els.isEmpty else { return }
        pushUndoSnapshot(coalesceKey: "batchStrokeWidth")
        let val = formatNum(max(0, width))
        for el in els { setAttr(el, name: "stroke-width", value: val) }
        rebuildProjection(notifyEdit: true)
    }

    func setOpacity(nodeIDs: Set<String>, opacity: Double) {
        let els = nodeIDs.compactMap { elementMap[$0] }.filter { $0 !== xmlDoc?.rootElement() }
        guard !els.isEmpty else { return }
        let clamped = max(0, min(1, opacity))
        pushUndoSnapshot(coalesceKey: "batchOpacity")
        for el in els {
            if abs(clamped - 1.0) < 0.005 {
                el.removeAttribute(forName: "opacity")
            } else {
                setAttr(el, name: "opacity", value: formatNum(clamped))
            }
        }
        rebuildProjection(notifyEdit: true)
    }

    func toggleVisibility(nodeIDs: Set<String>) {
        let els = topmostSelectedElements(from: nodeIDs)
        guard !els.isEmpty else { return }
        pushUndoSnapshot()
        let shouldShow = els.allSatisfy { $0.attribute(forName: "display")?.stringValue == "none" }
        for el in els {
            if shouldShow { el.removeAttribute(forName: "display") }
            else { setAttr(el, name: "display", value: "none") }
        }
        rebuildProjection(notifyEdit: true)
    }

    func deleteNodes(nodeIDs: Set<String>) {
        let els = topmostSelectedElements(from: nodeIDs)
        guard !els.isEmpty else { return }
        pushUndoSnapshot()
        for el in els { el.detach() }
        clearSelection()
        rebuildProjection(notifyEdit: true)
    }

    func duplicateNodes(nodeIDs: Set<String>) {
        let orderedIDs = flatNodes.map(\.id).filter { nodeIDs.contains($0) }
        let topmost = topmostSelectedElements(from: Set(orderedIDs))
        guard !topmost.isEmpty else { return }
        pushUndoSnapshot()
        var newIDs: [String] = []
        for el in topmost {
            guard let parent = el.parent as? XMLElement,
                  let copy = el.copy() as? XMLElement else { continue }
            stripTraceIDsRecursively(copy)
            if let oldID = copy.attribute(forName: "id")?.stringValue, !oldID.isEmpty {
                setAttr(copy, name: "id", value: "\(oldID)-copy")
            }
            var tf = SVGTransform.parse(copy.attribute(forName: "transform")?.stringValue)
            tf.dx += 16
            tf.dy += 16
            if let f = tf.formatted() {
                setAttr(copy, name: "transform", value: f)
            }
            assignMissingIDs(copy)
            parent.insertChild(copy, at: min(el.index + 1, parent.childCount))
            if let nid = copy.attribute(forName: Self.traceIDAttr)?.stringValue {
                newIDs.append(nid)
            }
        }
        setSelection(newIDs, additive: false)
        rebuildProjection(notifyEdit: true)
    }

    func groupNodes(nodeIDs: Set<String>) {
        let topmostSet = Set(topmostSelectedElements(from: nodeIDs).map { ObjectIdentifier($0) })
        let topmost = flatNodes.compactMap { item -> XMLElement? in
            guard nodeIDs.contains(item.id), let el = elementMap[item.id] else { return nil }
            return topmostSet.contains(ObjectIdentifier(el)) ? el : nil
        }
        guard !topmost.isEmpty else { return }
        if topmost.count == 1, let only = topmost.first?.attribute(forName: Self.traceIDAttr)?.stringValue {
            wrapInGroup(nodeID: only)
            return
        }
        guard let anchor = topmost.last, let parent = anchor.parent as? XMLElement else { return }
        pushUndoSnapshot()
        let insertAt = anchor.index
        let group = XMLElement(name: "g")
        setAttr(group, name: "id", value: "group-\(nextIDCounter)")
        for el in topmost {
            el.detach()
            group.addChild(el)
        }
        assignMissingIDs(group)
        parent.insertChild(group, at: min(insertAt, parent.childCount))
        selectedNodeID = group.attribute(forName: Self.traceIDAttr)?.stringValue
        rebuildProjection(notifyEdit: true)
    }

    func moveSiblings(nodeIDs: Set<String>, delta: Int) {
        let ordered = flatNodes.compactMap { item -> XMLElement? in
            guard nodeIDs.contains(item.id) else { return nil }
            return elementMap[item.id]
        }
        let topmost = topmostSelectedElements(from: nodeIDs)
        let topmostSet = Set(topmost.map { ObjectIdentifier($0) })
        let items = ordered.filter { topmostSet.contains(ObjectIdentifier($0)) }
        guard !items.isEmpty else { return }
        pushUndoSnapshot()
        let iter = delta > 0 ? items.reversed() : items
        for el in iter {
            guard let parent = el.parent as? XMLElement else { continue }
            let siblings = (parent.children ?? []).compactMap { $0 as? XMLElement }
            guard let cur = siblings.firstIndex(where: { $0 === el }) else { continue }
            let target = cur + delta
            guard target >= 0 && target < siblings.count else { continue }
            let targetRawIdx = siblings[target].index
            el.detach()
            parent.insertChild(el, at: min(targetRawIdx, parent.childCount))
        }
        rebuildProjection(notifyEdit: true)
    }

    func bringToFront(nodeIDs: Set<String>) {
        let ordered = flatNodes.compactMap { nodeIDs.contains($0.id) ? elementMap[$0.id] : nil }
        let topmost = Set(topmostSelectedElements(from: nodeIDs).map { ObjectIdentifier($0) })
        let items = ordered.filter { topmost.contains(ObjectIdentifier($0)) }
        guard !items.isEmpty else { return }
        pushUndoSnapshot()
        for el in items {
            guard let parent = el.parent as? XMLElement else { continue }
            el.detach()
            parent.addChild(el)
        }
        rebuildProjection(notifyEdit: true)
    }

    func sendToBack(nodeIDs: Set<String>) {
        let ordered = flatNodes.compactMap { nodeIDs.contains($0.id) ? elementMap[$0.id] : nil }
        let topmost = Set(topmostSelectedElements(from: nodeIDs).map { ObjectIdentifier($0) })
        let items = ordered.filter { topmost.contains(ObjectIdentifier($0)) }
        guard !items.isEmpty else { return }
        pushUndoSnapshot()
        for el in items.reversed() {
            guard let parent = el.parent as? XMLElement else { continue }
            el.detach()
            parent.insertChild(el, at: 0)
        }
        rebuildProjection(notifyEdit: true)
    }

    /// Exports a single node as a standalone SVG preserving the document viewBox.
    func standaloneSVG(for nodeID: String) -> String? {
        guard let root = xmlDoc?.rootElement(),
              let el = elementMap[nodeID],
              let copy = el.copy() as? XMLElement else { return nil }
        stripTraceIDsRecursively(copy)
        let wrapper = XMLElement(name: "svg")
        setAttr(wrapper, name: "xmlns", value: "http://www.w3.org/2000/svg")
        if let vb = root.attribute(forName: "viewBox")?.stringValue {
            setAttr(wrapper, name: "viewBox", value: vb)
        }
        if let w = root.attribute(forName: "width")?.stringValue {
            setAttr(wrapper, name: "width", value: w)
        }
        if let h = root.attribute(forName: "height")?.stringValue {
            setAttr(wrapper, name: "height", value: h)
        }
        if el !== root {
            wrapper.addChild(copy)
            return formatElement(wrapper, indent: 0)
        } else {
            return cleanSVG
        }
    }

    // MARK: - Projection & Serialization

    private func assignMissingIDs(_ el: XMLElement) {
        if let existing = el.attribute(forName: Self.traceIDAttr)?.stringValue, !existing.isEmpty {
            if let num = Int(existing.dropFirst()), num >= nextIDCounter {
                nextIDCounter = num + 1
            }
        } else {
            let newID = "n\(nextIDCounter)"
            nextIDCounter += 1
            setAttr(el, name: Self.traceIDAttr, value: newID)
        }
        for child in (el.children ?? []).compactMap({ $0 as? XMLElement }) {
            assignMissingIDs(child)
        }
    }

    private func rebuildProjection(notifyEdit: Bool) {
        guard let doc = xmlDoc, let root = doc.rootElement() else { return }

        elementMap.removeAll()
        var flat: [SVGNodeItem] = []
        var index: [String: SVGNodeItem] = [:]
        var colorCounts: [String: Int] = [:]
        var elemCount = 0
        var grpCount = 0

        func build(_ el: XMLElement, parentID: String?, depth: Int, inheritedFill: String?, inheritedStroke: String?) -> SVGNodeItem {
            let tid = el.attribute(forName: Self.traceIDAttr)?.stringValue ?? "n\(nextIDCounter)"
            elementMap[tid] = el

            let tag = el.name ?? "element"
            if tag != "svg" {
                elemCount += 1
                if tag == "g" { grpCount += 1 }
            }

            let ownFill = el.attribute(forName: "fill")?.stringValue
            let ownStroke = el.attribute(forName: "stroke")?.stringValue
            let effFill = ownFill ?? inheritedFill
            let effStroke = ownStroke ?? inheritedStroke

            for rawColor in [ownFill, ownStroke, el.attribute(forName: "stop-color")?.stringValue] {
                if let hex = SVGColor.normalizedHex(rawColor) {
                    colorCounts[hex, default: 0] += 1
                }
            }

            let sw = el.attribute(forName: "stroke-width")?.stringValue.flatMap(Double.init)
            let op = el.attribute(forName: "opacity")?.stringValue.flatMap(Double.init) ?? 1.0
            let hidden = el.attribute(forName: "display")?.stringValue == "none"
            let fontSize = el.attribute(forName: "font-size")?.stringValue.flatMap(Double.init)
            let fontWeight = el.attribute(forName: "font-weight")?.stringValue
            let textAnchor = el.attribute(forName: "text-anchor")?.stringValue
            let pathData = tag == "path" ? el.attribute(forName: "d")?.stringValue : nil
            var geomAttrs: [String: Double] = [:]
            for key in ["x", "y", "width", "height", "rx", "cx", "cy", "r", "ry", "x1", "y1", "x2", "y2"] {
                if let raw = el.attribute(forName: key)?.stringValue {
                    let cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                        .replacingOccurrences(of: "px", with: "")
                    if let num = Double(cleaned) {
                        geomAttrs[key] = num
                    }
                }
            }
            let tf = SVGTransform.parse(el.attribute(forName: "transform")?.stringValue)

            let childEls = (el.children ?? []).compactMap { $0 as? XMLElement }
            let textContent: String? = (tag == "text" || tag == "tspan") ? el.stringValue : nil

            let children = childEls.map {
                build($0, parentID: tid, depth: depth + 1, inheritedFill: effFill, inheritedStroke: effStroke)
            }

            let item = SVGNodeItem(
                id: tid,
                parentID: parentID,
                tag: tag,
                elementID: el.attribute(forName: "id")?.stringValue,
                fill: ownFill,
                effectiveFill: effFill,
                stroke: ownStroke,
                effectiveStroke: effStroke,
                strokeWidth: sw,
                opacity: op,
                isHidden: hidden,
                textContent: textContent,
                fontSize: fontSize,
                fontWeight: fontWeight,
                textAnchor: textAnchor,
                pathData: pathData,
                geomAttrs: geomAttrs,
                transform: tf,
                depth: depth,
                childCount: children.count,
                children: children
            )
            index[tid] = item
            return item
        }

        let builtRoot = build(root, parentID: nil, depth: 0, inheritedFill: nil, inheritedStroke: nil)

        func flatten(_ node: SVGNodeItem) {
            flat.append(node)
            for c in node.children { flatten(c) }
        }
        flatten(builtRoot)

        // Parse dimensions
        let vb = root.attribute(forName: "viewBox")?.stringValue
        viewBox = vb
        if let vb {
            let nums = vb.replacingOccurrences(of: ",", with: " ")
                .split(whereSeparator: { $0.isWhitespace })
                .compactMap { Double($0) }
            if nums.count == 4, nums[2] > 0, nums[3] > 0 {
                canvasWidth = nums[2]
                canvasHeight = nums[3]
            }
        } else {
            let w = root.attribute(forName: "width")?.stringValue.flatMap { Double($0.replacingOccurrences(of: "px", with: "")) }
            let h = root.attribute(forName: "height")?.stringValue.flatMap { Double($0.replacingOccurrences(of: "px", with: "")) }
            if let w, let h, w > 0, h > 0 {
                canvasWidth = w
                canvasHeight = h
            }
        }

        rootNode = builtRoot
        flatNodes = flat
        nodeIndex = index
        elementCount = elemCount
        groupCount = grpCount
        palette = colorCounts
            .map { PaletteSwatch(hex: $0.key, count: $0.value) }
            .sorted { $0.count > $1.count || ($0.count == $1.count && $0.hex < $1.hex) }

        instrumentedSVG = serializeElement(root, pretty: false)
        cleanSVGCache = nil
        revision &+= 1

        if notifyEdit {
            onDocumentEdited?()
        }
    }

    private func makeCleanSVG(from root: XMLElement) -> String {
        guard let copy = root.copy() as? XMLElement else { return instrumentedSVG }
        stripTraceIDsRecursively(copy)
        return serializeElement(copy, pretty: true)
    }

    private func stripTraceIDsRecursively(_ el: XMLElement) {
        el.removeAttribute(forName: Self.traceIDAttr)
        for child in (el.children ?? []).compactMap({ $0 as? XMLElement }) {
            stripTraceIDsRecursively(child)
        }
    }

    private func serializeElement(_ root: XMLElement, pretty: Bool) -> String {
        if pretty {
            return formatElement(root, indent: 0)
        }
        return root.xmlString(options: [])
    }

    /// Clean, deterministic pretty-printer that avoids XMLDocument's extra blank lines
    /// while preserving all XML namespaces (e.g. `xmlns="http://www.w3.org/2000/svg"`).
    private func formatElement(_ el: XMLElement, indent: Int) -> String {
        let pad = String(repeating: "  ", count: indent)
        let name = el.name ?? "element"
        var openTag = "<\(name)"

        var hasDefaultXMLNS = false
        if let namespaces = el.namespaces {
            for ns in namespaces {
                guard let uri = ns.stringValue, !uri.isEmpty else { continue }
                if let prefix = ns.name, !prefix.isEmpty {
                    openTag += " xmlns:\(prefix)=\"\(escapeXMLAttr(uri))\""
                } else {
                    hasDefaultXMLNS = true
                    openTag += " xmlns=\"\(escapeXMLAttr(uri))\""
                }
            }
        }
        if indent == 0 && name == "svg" && !hasDefaultXMLNS && el.attribute(forName: "xmlns") == nil {
            openTag += " xmlns=\"http://www.w3.org/2000/svg\""
        }

        if let attrs = el.attributes {
            for attr in attrs {
                if let attrName = attr.name, let val = attr.stringValue {
                    if attrName == "xmlns" && hasDefaultXMLNS { continue }
                    openTag += " \(attrName)=\"\(escapeXMLAttr(val))\""
                }
            }
        }
        let childEls = (el.children ?? []).compactMap { $0 as? XMLElement }
        if childEls.isEmpty {
            let text = el.stringValue ?? ""
            if text.isEmpty {
                return "\(pad)\(openTag)/>"
            } else {
                return "\(pad)\(openTag)>\(escapeXMLText(text))</\(name)>"
            }
        }
        var lines: [String] = ["\(pad)\(openTag)>"]
        for child in childEls {
            lines.append(formatElement(child, indent: indent + 1))
        }
        lines.append("\(pad)</\(name)>")
        return lines.joined(separator: "\n")
    }

    private func escapeXMLAttr(_ s: String) -> String {
        s.replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "\"", with: "&quot;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
    }

    private func escapeXMLText(_ s: String) -> String {
        s.replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
    }

    private func setAttr(_ el: XMLElement, name: String, value: String) {
        if let attr = el.attribute(forName: name) {
            attr.stringValue = value
        } else {
            el.addAttribute(XMLNode.attribute(withName: name, stringValue: value) as! XMLNode)
        }
    }

    private func formatNum(_ v: Double) -> String {
        let r = (v * 100).rounded() / 100
        if r == r.rounded() { return String(Int(r)) }
        return String(format: "%.2f", r)
            .replacingOccurrences(of: #"0+$"#, with: "", options: .regularExpression)
            .replacingOccurrences(of: #"\.$"#, with: "", options: .regularExpression)
    }
}
