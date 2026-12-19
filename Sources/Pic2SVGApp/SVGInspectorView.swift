// SVGInspectorView.swift — Element attribute inspector (appearance, typography,
// geometry, transform, z-order, path data) and document-wide palette editor.

import AppKit
import SwiftUI

struct SVGElementInspectorView: View {
    @ObservedObject var doc: SVGDocumentModel
    @ObservedObject private var l10n = L10n.shared
    let node: SVGNodeItem

    @State private var idDraft = ""
    @State private var textDraft = ""
    @State private var pathDraft = ""
    @State private var copiedElement = false

    private var isRoot: Bool { node.tag == "svg" }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                identitySection
                Divider()
                if !isRoot {
                    appearanceSection
                    if node.tag == "text" || node.tag == "tspan" {
                        Divider()
                        typographySection
                    }
                    if hasEditableGeometry {
                        Divider()
                        geometrySection
                    }
                    Divider()
                    transformSection
                    Divider()
                    orderAndActionsSection
                    if node.tag == "path" {
                        Divider()
                        pathDataSection
                    }
                } else {
                    SVGCanvasSizeSection(doc: doc)
                }
            }
            .padding(12)
        }
        .onAppear { syncDrafts() }
        .onChange(of: node.id) { syncDrafts() }
        .onChange(of: node.textContent) { textDraft = node.textContent ?? "" }
        .onChange(of: node.elementID) { idDraft = node.elementID ?? "" }
        .onChange(of: node.pathData) { pathDraft = node.pathData ?? "" }
    }

    private func syncDrafts() {
        idDraft = node.elementID ?? ""
        textDraft = node.textContent ?? ""
        pathDraft = node.pathData ?? ""
    }

    // MARK: - Identity

    private var identitySection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: node.symbolName)
                    .font(.system(size: 11.5))
                    .foregroundStyle(Color.accentColor)
                Text("<\(node.tag)>")
                    .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                Spacer()
                if !isRoot {
                    Button {
                        if let svg = doc.standaloneSVG(for: node.id) {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(svg, forType: .string)
                            copiedElement = true
                            DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { copiedElement = false }
                        }
                    } label: {
                        Image(systemName: copiedElement ? "checkmark" : "doc.on.doc")
                            .font(.system(size: 10.5))
                            .foregroundStyle(copiedElement ? .green : .secondary)
                    }
                    .buttonStyle(.plain)
                    .help(L10n.s("复制此元素 SVG", "Copy Element SVG"))
                }
            }

            if !isRoot {
                HStack(spacing: 6) {
                    Text("ID")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                        .frame(width: 24, alignment: .leading)
                    TextField(L10n.s("元素 id", "element id"), text: $idDraft)
                        .textFieldStyle(.roundedBorder)
                        .controlSize(.small)
                        .font(.system(size: 11.5, design: .monospaced))
                        .onSubmit { doc.renameNode(nodeID: node.id, newID: idDraft) }
                    Button(L10n.s("应用", "Set")) {
                        doc.renameNode(nodeID: node.id, newID: idDraft)
                    }
                    .controlSize(.mini)
                    .disabled(idDraft == (node.elementID ?? ""))
                }
            }
        }
    }

    // MARK: - Appearance

    private var hasFill: Bool {
        let f = node.effectiveFill?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return f != nil && f != "none" && f != "transparent"
    }

    private var hasStroke: Bool {
        let s = node.stroke?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return s != nil && s != "none" && s != "transparent"
    }

    private var appearanceSection: some View {
        VStack(alignment: .leading, spacing: 9) {
            sectionTitle(L10n.s("外观", "Appearance"))

            // Fill
            HStack(spacing: 8) {
                Text(L10n.s("填充", "Fill"))
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .frame(width: 34, alignment: .leading)
                CircularColorPicker(selection: Binding(
                    get: { SVGColor.color(from: node.effectiveFill) ?? .black },
                    set: { doc.setFill(nodeID: node.id, hex: SVGColor.hex(from: $0)) }
                ), size: 17)
                Text(SVGColor.normalizedHex(node.effectiveFill) ?? L10n.s("无", "None"))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(hasFill ? .primary : .tertiary)
                Spacer()
                Button {
                    doc.setFill(nodeID: node.id, hex: hasFill ? nil : "#3B82F6")
                } label: {
                    Text(hasFill ? L10n.s("清除", "None") : L10n.s("启用", "Add"))
                        .font(.system(size: 10.5))
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
            }

            // Stroke
            HStack(spacing: 8) {
                Text(L10n.s("描边", "Stroke"))
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .frame(width: 34, alignment: .leading)
                CircularColorPicker(selection: Binding(
                    get: { SVGColor.color(from: node.effectiveStroke) ?? .black },
                    set: { doc.setStroke(nodeID: node.id, hex: SVGColor.hex(from: $0)) }
                ), size: 17)
                Text(SVGColor.normalizedHex(node.stroke) ?? L10n.s("无", "None"))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(hasStroke ? .primary : .tertiary)
                Spacer()
                Button {
                    doc.setStroke(nodeID: node.id, hex: hasStroke ? nil : "#111827")
                } label: {
                    Text(hasStroke ? L10n.s("清除", "None") : L10n.s("启用", "Add"))
                        .font(.system(size: 10.5))
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
            }

            // Stroke width
            HStack(spacing: 8) {
                Text(L10n.s("线宽", "Width"))
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .frame(width: 34, alignment: .leading)
                Slider(
                    value: Binding(
                        get: { min(24, max(0, node.strokeWidth ?? 0)) },
                        set: { doc.setStrokeWidth(nodeID: node.id, width: $0) }
                    ),
                    in: 0...24,
                    step: 0.5
                )
                .controlSize(.mini)
                Text(String(format: "%.1f", node.strokeWidth ?? 0))
                    .font(.system(size: 10.5, design: .monospaced))
                    .frame(width: 30, alignment: .trailing)
            }

            // Opacity
            HStack(spacing: 8) {
                Text(L10n.s("透明", "Alpha"))
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .frame(width: 34, alignment: .leading)
                Slider(
                    value: Binding(
                        get: { node.opacity },
                        set: { doc.setOpacity(nodeID: node.id, opacity: $0) }
                    ),
                    in: 0...1,
                    step: 0.01
                )
                .controlSize(.mini)
                Text("\(Int(round(node.opacity * 100)))%")
                    .font(.system(size: 10.5, design: .monospaced))
                    .frame(width: 34, alignment: .trailing)
            }
        }
    }

    // MARK: - Typography

    private var typographySection: some View {
        VStack(alignment: .leading, spacing: 8) {
            sectionTitle(L10n.s("文本", "Typography"))

            HStack(spacing: 6) {
                TextField(L10n.s("文字内容", "Text"), text: $textDraft)
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.small)
                    .font(.system(size: 11.5))
                    .onSubmit { doc.setText(nodeID: node.id, text: textDraft) }
                Button(L10n.s("应用", "Set")) {
                    doc.setText(nodeID: node.id, text: textDraft)
                }
                .controlSize(.mini)
                .disabled(textDraft == (node.textContent ?? ""))
            }

            HStack(spacing: 8) {
                Text(L10n.s("字号", "Size"))
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .frame(width: 34, alignment: .leading)
                Stepper(
                    value: Binding(
                        get: { node.fontSize ?? 16 },
                        set: { doc.setFontSize(nodeID: node.id, size: $0) }
                    ),
                    in: 4...240,
                    step: 1
                ) {
                    Text("\(Int(round(node.fontSize ?? 16))) px")
                        .font(.system(size: 11, design: .monospaced))
                }
                .controlSize(.small)
            }

            HStack(spacing: 8) {
                Text(L10n.s("字重", "Weight"))
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .frame(width: 34, alignment: .leading)
                Picker("", selection: Binding(
                    get: {
                        let w = node.fontWeight ?? "400"
                        if w == "normal" { return "400" }
                        if w == "bold" { return "700" }
                        return w
                    },
                    set: { doc.setFontWeight(nodeID: node.id, weight: $0) }
                )) {
                    Text(L10n.s("常规", "Regular")).tag("400")
                    Text(L10n.s("中等", "Medium")).tag("500")
                    Text(L10n.s("半粗", "SemiBold")).tag("600")
                    Text(L10n.s("粗体", "Bold")).tag("700")
                }
                .labelsHidden()
                .controlSize(.small)
            }

            HStack(spacing: 8) {
                Text(L10n.s("对齐", "Align"))
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .frame(width: 34, alignment: .leading)
                Picker("", selection: Binding(
                    get: { node.textAnchor ?? "start" },
                    set: { doc.setTextAnchor(nodeID: node.id, anchor: $0) }
                )) {
                    Image(systemName: "text.alignleft").tag("start")
                    Image(systemName: "text.aligncenter").tag("middle")
                    Image(systemName: "text.alignright").tag("end")
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.small)
            }
        }
    }

    // MARK: - Basic Shape Geometry

    private var hasEditableGeometry: Bool {
        ["rect", "circle", "ellipse", "line"].contains(node.tag)
    }

    @ViewBuilder
    private var geometrySection: some View {
        VStack(alignment: .leading, spacing: 7) {
            sectionTitle(L10n.s("几何", "Geometry"))
            switch node.tag {
            case "rect":
                HStack(spacing: 6) {
                    numericField("X", key: "x")
                    numericField("Y", key: "y")
                }
                HStack(spacing: 6) {
                    numericField("W", key: "width", minVal: 1)
                    numericField("H", key: "height", minVal: 1)
                }
                HStack(spacing: 6) {
                    numericField("R", key: "rx", minVal: 0)
                    Spacer()
                }
            case "circle":
                HStack(spacing: 6) {
                    numericField("CX", key: "cx")
                    numericField("CY", key: "cy")
                }
                HStack(spacing: 6) {
                    numericField("R", key: "r", minVal: 0.5)
                    Spacer()
                }
            case "ellipse":
                HStack(spacing: 6) {
                    numericField("CX", key: "cx")
                    numericField("CY", key: "cy")
                }
                HStack(spacing: 6) {
                    numericField("RX", key: "rx", minVal: 0.5)
                    numericField("RY", key: "ry", minVal: 0.5)
                }
            case "line":
                HStack(spacing: 6) {
                    numericField("X1", key: "x1")
                    numericField("Y1", key: "y1")
                }
                HStack(spacing: 6) {
                    numericField("X2", key: "x2")
                    numericField("Y2", key: "y2")
                }
            default:
                EmptyView()
            }
        }
    }

    private func numericField(_ label: String, key: String, minVal: Double? = nil) -> some View {
        HStack(spacing: 4) {
            Text(label)
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .foregroundStyle(.secondary)
                .frame(width: 18, alignment: .leading)
            TextField(
                "0",
                value: Binding(
                    get: { node.geomAttrs[key] ?? 0 },
                    set: { v in
                        let clamped = minVal.map { max($0, v) } ?? v
                        doc.setNumericAttribute(nodeID: node.id, name: key, value: clamped)
                    }
                ),
                format: .number.precision(.fractionLength(0...2))
            )
            .textFieldStyle(.roundedBorder)
            .controlSize(.small)
            .font(.system(size: 11, design: .monospaced))
        }
    }

    // MARK: - Transform

    private var transformSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                sectionTitle(L10n.s("变换", "Transform"))
                Spacer()
                if !node.transform.isIdentity {
                    Button(L10n.s("重置", "Reset")) {
                        doc.setTransform(nodeID: node.id, transform: SVGTransform())
                    }
                    .font(.system(size: 10.5))
                    .buttonStyle(.plain)
                    .foregroundStyle(Color.accentColor)
                }
            }

            HStack(spacing: 6) {
                HStack(spacing: 4) {
                    Text("ΔX")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    TextField("0", value: Binding(
                        get: { node.transform.dx },
                        set: { var tf = node.transform; tf.dx = $0; doc.setTransform(nodeID: node.id, transform: tf) }
                    ), format: .number.precision(.fractionLength(0...2)))
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.small)
                    .font(.system(size: 11, design: .monospaced))
                }
                HStack(spacing: 4) {
                    Text("ΔY")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    TextField("0", value: Binding(
                        get: { node.transform.dy },
                        set: { var tf = node.transform; tf.dy = $0; doc.setTransform(nodeID: node.id, transform: tf) }
                    ), format: .number.precision(.fractionLength(0...2)))
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.small)
                    .font(.system(size: 11, design: .monospaced))
                }
            }

            HStack(spacing: 8) {
                Text(L10n.s("旋转", "Rot"))
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .frame(width: 34, alignment: .leading)
                Slider(value: Binding(
                    get: { node.transform.rotate },
                    set: { var tf = node.transform; tf.rotate = $0; doc.setTransform(nodeID: node.id, transform: tf) }
                ), in: -180...180, step: 1)
                .controlSize(.mini)
                Text("\(Int(round(node.transform.rotate)))°")
                    .font(.system(size: 10.5, design: .monospaced))
                    .frame(width: 36, alignment: .trailing)
            }

            HStack(spacing: 8) {
                Text(L10n.s("缩放", "Scale"))
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .frame(width: 34, alignment: .leading)
                Slider(value: Binding(
                    get: { min(4, max(0.1, node.transform.scale)) },
                    set: { var tf = node.transform; tf.scale = $0; doc.setTransform(nodeID: node.id, transform: tf) }
                ), in: 0.1...4.0, step: 0.05)
                .controlSize(.mini)
                Text(String(format: "%.2f×", node.transform.scale))
                    .font(.system(size: 10.5, design: .monospaced))
                    .frame(width: 38, alignment: .trailing)
            }
        }
    }

    // MARK: - Order & Actions

    private var orderAndActionsSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            sectionTitle(L10n.s("层级与操作", "Arrange"))

            HStack(spacing: 4) {
                Button { doc.sendToBack(nodeID: node.id) } label: {
                    Image(systemName: "square.2.layers.3d.bottom.filled")
                        .frame(maxWidth: .infinity)
                }
                .help(L10n.s("置于底层", "Send to Back"))
                Button { doc.moveSibling(nodeID: node.id, delta: -1) } label: {
                    Image(systemName: "arrow.down")
                        .frame(maxWidth: .infinity)
                }
                .help(L10n.s("下移一层 (⌘[)", "Send Backward (⌘[)"))
                Button { doc.moveSibling(nodeID: node.id, delta: 1) } label: {
                    Image(systemName: "arrow.up")
                        .frame(maxWidth: .infinity)
                }
                .help(L10n.s("上移一层 (⌘])", "Bring Forward (⌘])"))
                Button { doc.bringToFront(nodeID: node.id) } label: {
                    Image(systemName: "square.2.layers.3d.top.filled")
                        .frame(maxWidth: .infinity)
                }
                .help(L10n.s("置于顶层", "Bring to Front"))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)

            HStack(spacing: 4) {
                Button { doc.duplicateNode(nodeID: node.id) } label: {
                    Label(L10n.s("复制", "Dup"), systemImage: "plus.square.on.square")
                        .font(.system(size: 10.5))
                        .frame(maxWidth: .infinity)
                }
                .help(L10n.s("复制元素 (⌘D)", "Duplicate (⌘D)"))

                Button {
                    if node.tag == "g" { doc.ungroup(nodeID: node.id) }
                    else { doc.wrapInGroup(nodeID: node.id) }
                } label: {
                    Label(
                        node.tag == "g" ? L10n.s("解组", "Ungrp") : L10n.s("成组", "Group"),
                        systemImage: node.tag == "g" ? "rectangle.stack.badge.minus" : "folder.badge.plus"
                    )
                    .font(.system(size: 10.5))
                    .frame(maxWidth: .infinity)
                }
                .help(node.tag == "g" ? L10n.s("解散分组 (⌘⇧G)", "Ungroup (⌘⇧G)") : L10n.s("打包成组 (⌘G)", "Wrap in Group (⌘G)"))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
        }
    }

    // MARK: - Path Data

    private var pathDataSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                sectionTitle(L10n.s("路径数据 (d)", "Path Data (d)"))
                Spacer()
                Button(L10n.s("应用", "Apply")) {
                    doc.setPathData(nodeID: node.id, d: pathDraft)
                }
                .controlSize(.mini)
                .disabled(pathDraft == (node.pathData ?? ""))
            }
            TextEditor(text: $pathDraft)
                .font(.system(size: 10.5, design: .monospaced))
                .frame(height: 84)
                .scrollContentBackground(.hidden)
                .padding(4)
                .background(Color(nsColor: .textBackgroundColor).opacity(0.85), in: RoundedRectangle(cornerRadius: 6))
                .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
        }
    }

    private func sectionTitle(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 10.5, weight: .semibold))
            .foregroundStyle(.secondary)
            .textCase(.uppercase)
    }
}

// MARK: - Document Canvas Size & Palette

struct SVGMultiSelectionInspectorView: View {
    @ObservedObject var doc: SVGDocumentModel
    var onAlign: ((String) -> Void)? = nil
    @ObservedObject private var l10n = L10n.shared

    private var ids: Set<String> { doc.selectedNodeIDs }
    private var primary: SVGNodeItem? { doc.selectedNode }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 6) {
                    Image(systemName: "square.on.square.dashed")
                        .font(.system(size: 12))
                        .foregroundStyle(Color.accentColor)
                    Text(L10n.s("已选中 \(ids.count) 个元素", "\(ids.count) elements selected"))
                        .font(.system(size: 12, weight: .semibold))
                    Spacer()
                }

                Divider()

                // Batch Appearance
                VStack(alignment: .leading, spacing: 9) {
                    Text(L10n.s("批量外观", "Batch Appearance"))
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .textCase(.uppercase)

                    HStack(spacing: 8) {
                        Text(L10n.s("填充", "Fill"))
                            .font(.system(size: 11)).foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .leading)
                        CircularColorPicker(selection: Binding(
                            get: { SVGColor.color(from: primary?.effectiveFill) ?? .black },
                            set: { doc.setFill(nodeIDs: ids, hex: SVGColor.hex(from: $0)) }
                        ), size: 17)
                        Spacer()
                        Button(L10n.s("清除", "None")) { doc.setFill(nodeIDs: ids, hex: nil) }
                            .buttonStyle(.bordered).controlSize(.mini)
                    }

                    HStack(spacing: 8) {
                        Text(L10n.s("描边", "Stroke"))
                            .font(.system(size: 11)).foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .leading)
                        CircularColorPicker(selection: Binding(
                            get: { SVGColor.color(from: primary?.effectiveStroke) ?? .black },
                            set: { doc.setStroke(nodeIDs: ids, hex: SVGColor.hex(from: $0)) }
                        ), size: 17)
                        Spacer()
                        Button(L10n.s("清除", "None")) { doc.setStroke(nodeIDs: ids, hex: nil) }
                            .buttonStyle(.bordered).controlSize(.mini)
                    }

                    HStack(spacing: 8) {
                        Text(L10n.s("线宽", "Width"))
                            .font(.system(size: 11)).foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .leading)
                        Slider(
                            value: Binding(
                                get: { min(24, max(0, primary?.strokeWidth ?? 0)) },
                                set: { doc.setStrokeWidth(nodeIDs: ids, width: $0) }
                            ),
                            in: 0...24, step: 0.5
                        ).controlSize(.mini)
                        Text(String(format: "%.1f", primary?.strokeWidth ?? 0))
                            .font(.system(size: 10.5, design: .monospaced))
                            .frame(width: 30, alignment: .trailing)
                    }

                    HStack(spacing: 8) {
                        Text(L10n.s("透明", "Alpha"))
                            .font(.system(size: 11)).foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .leading)
                        Slider(
                            value: Binding(
                                get: { primary?.opacity ?? 1 },
                                set: { doc.setOpacity(nodeIDs: ids, opacity: $0) }
                            ),
                            in: 0...1, step: 0.01
                        ).controlSize(.mini)
                        Text("\(Int(round((primary?.opacity ?? 1) * 100)))%")
                            .font(.system(size: 10.5, design: .monospaced))
                            .frame(width: 34, alignment: .trailing)
                    }
                }

                if let onAlign {
                    Divider()
                    VStack(alignment: .leading, spacing: 8) {
                        Text(L10n.s("对齐", "Align"))
                            .font(.system(size: 10.5, weight: .semibold))
                            .foregroundStyle(.secondary)
                            .textCase(.uppercase)

                        HStack(spacing: 4) {
                            Button { onAlign("left") } label: { Image(systemName: "align.horizontal.left").frame(maxWidth: .infinity) }
                                .help(L10n.s("左对齐", "Align Left"))
                            Button { onAlign("centerX") } label: { Image(systemName: "align.horizontal.center").frame(maxWidth: .infinity) }
                                .help(L10n.s("水平居中", "Align Center H"))
                            Button { onAlign("right") } label: { Image(systemName: "align.horizontal.right").frame(maxWidth: .infinity) }
                                .help(L10n.s("右对齐", "Align Right"))
                            Button { onAlign("top") } label: { Image(systemName: "align.vertical.top").frame(maxWidth: .infinity) }
                                .help(L10n.s("顶对齐", "Align Top"))
                            Button { onAlign("centerY") } label: { Image(systemName: "align.vertical.center").frame(maxWidth: .infinity) }
                                .help(L10n.s("垂直居中", "Align Center V"))
                            Button { onAlign("bottom") } label: { Image(systemName: "align.vertical.bottom").frame(maxWidth: .infinity) }
                                .help(L10n.s("底对齐", "Align Bottom"))
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }

                Divider()

                VStack(alignment: .leading, spacing: 8) {
                    Text(L10n.s("层级与操作", "Arrange"))
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .textCase(.uppercase)

                    HStack(spacing: 4) {
                        Button { doc.sendToBack(nodeIDs: ids) } label: { Image(systemName: "square.2.layers.3d.bottom.filled").frame(maxWidth: .infinity) }
                        Button { doc.moveSiblings(nodeIDs: ids, delta: -1) } label: { Image(systemName: "arrow.down").frame(maxWidth: .infinity) }
                        Button { doc.moveSiblings(nodeIDs: ids, delta: 1) } label: { Image(systemName: "arrow.up").frame(maxWidth: .infinity) }
                        Button { doc.bringToFront(nodeIDs: ids) } label: { Image(systemName: "square.2.layers.3d.top.filled").frame(maxWidth: .infinity) }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    HStack(spacing: 4) {
                        Button { doc.groupNodes(nodeIDs: ids) } label: {
                            Label(L10n.s("成组", "Group"), systemImage: "folder.badge.plus")
                                .font(.system(size: 10.5)).frame(maxWidth: .infinity)
                        }
                        Button { doc.duplicateNodes(nodeIDs: ids) } label: {
                            Label(L10n.s("复制", "Dup"), systemImage: "plus.square.on.square")
                                .font(.system(size: 10.5)).frame(maxWidth: .infinity)
                        }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button(role: .destructive) {
                        doc.deleteNodes(nodeIDs: ids)
                    } label: {
                        Label(L10n.s("删除所选 (\(ids.count))", "Delete (\(ids.count))"), systemImage: "trash")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }
            .padding(12)
        }
    }
}

struct SVGCanvasSizeSection: View {
    @ObservedObject var doc: SVGDocumentModel
    @State private var wDraft = 1024.0
    @State private var hDraft = 1024.0

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(L10n.s("画布尺寸", "Canvas Size"))
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(.secondary)
                .textCase(.uppercase)

            HStack(spacing: 6) {
                HStack(spacing: 4) {
                    Text("W").font(.system(size: 10.5, design: .monospaced)).foregroundStyle(.secondary)
                    TextField("1024", value: $wDraft, format: .number.precision(.fractionLength(0)))
                        .textFieldStyle(.roundedBorder)
                        .controlSize(.small)
                        .font(.system(size: 11, design: .monospaced))
                }
                HStack(spacing: 4) {
                    Text("H").font(.system(size: 10.5, design: .monospaced)).foregroundStyle(.secondary)
                    TextField("1024", value: $hDraft, format: .number.precision(.fractionLength(0)))
                        .textFieldStyle(.roundedBorder)
                        .controlSize(.small)
                        .font(.system(size: 11, design: .monospaced))
                }
            }
            Button(L10n.s("更新画布与 viewBox", "Apply Canvas & viewBox")) {
                doc.setCanvasSize(width: wDraft, height: hDraft)
            }
            .controlSize(.small)
            .frame(maxWidth: .infinity)
        }
        .onAppear {
            wDraft = doc.canvasWidth
            hDraft = doc.canvasHeight
        }
        .onChange(of: doc.canvasWidth) { wDraft = doc.canvasWidth }
        .onChange(of: doc.canvasHeight) { hDraft = doc.canvasHeight }
    }
}

struct SVGPaletteView: View {
    @ObservedObject var doc: SVGDocumentModel
    @ObservedObject private var l10n = L10n.shared
    @State private var cleanupBanner: String?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                SVGCanvasSizeSection(doc: doc)

                Divider()

                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(L10n.s("全局配色替换", "Global Palette"))
                            .font(.system(size: 10.5, weight: .semibold))
                            .foregroundStyle(.secondary)
                            .textCase(.uppercase)
                        Spacer()
                        Text("\(doc.palette.count)")
                            .font(.system(size: 10.5))
                            .foregroundStyle(.tertiary)
                    }

                    if doc.palette.isEmpty {
                        Text(L10n.s("未检测到纯色填充或描边", "No solid colors detected"))
                            .font(.system(size: 11.5))
                            .foregroundStyle(.tertiary)
                    } else {
                        Text(L10n.s("点击任意色块，批量替换整张 SVG 中同色元素。", "Click any swatch to batch-replace matching colors."))
                            .font(.system(size: 10.5))
                            .foregroundStyle(.secondary)

                        LazyVStack(spacing: 5) {
                            ForEach(doc.palette) { swatch in
                                HStack(spacing: 8) {
                                    CircularColorPicker(selection: Binding(
                                        get: { swatch.color },
                                        set: { newColor in
                                            doc.replaceColor(fromHex: swatch.hex, toHex: SVGColor.hex(from: newColor))
                                        }
                                    ), size: 18)
                                    Text(swatch.hex)
                                        .font(.system(size: 11.5, design: .monospaced))
                                    Spacer()
                                    Text("×\(swatch.count)")
                                        .font(.system(size: 10.5, design: .monospaced))
                                        .foregroundStyle(.secondary)
                                }
                                .padding(.horizontal, 8)
                                .padding(.vertical, 5)
                                .background(Color(nsColor: .textBackgroundColor).opacity(0.6), in: RoundedRectangle(cornerRadius: 6))
                            }
                        }
                    }
                }

                Divider()

                VStack(alignment: .leading, spacing: 8) {
                    Text(L10n.s("文档清理", "Cleanup"))
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .textCase(.uppercase)

                    Button {
                        let count = doc.removeEmptyGroups()
                        cleanupBanner = count > 0
                            ? L10n.s("已清理 \(count) 个空分组", "Removed \(count) empty groups")
                            : L10n.s("没有可清理的空分组", "No empty groups found")
                        DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) { cleanupBanner = nil }
                    } label: {
                        Label(L10n.s("移除空 <g> 分组", "Remove Empty <g> Groups"), systemImage: "sparkles")
                            .frame(maxWidth: .infinity)
                    }
                    .controlSize(.small)

                    if let cleanupBanner {
                        Text(cleanupBanner)
                            .font(.system(size: 11))
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .padding(12)
        }
    }
}
