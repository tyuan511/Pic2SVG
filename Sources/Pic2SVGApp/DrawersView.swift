// DrawersView.swift — Clean, lightweight on-demand drawers for History (left)
// and SVG Layers (right). Both are collapsed by default to keep the converter
// uncluttered and focused on the canvas.

import AppKit
import SwiftUI

// MARK: - History Dropdown Popover

struct HistoryPopoverView: View {
    @EnvironmentObject var vm: ConverterViewModel
    @ObservedObject var history: HistoryStore
    @ObservedObject private var l10n = L10n.shared
    let onDismiss: () -> Void

    @State private var renamingRecord: HistoryRecord?
    @State private var renameDraft = ""

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(L10n.s("历史记录", "History"))
                    .font(.system(size: 12.5, weight: .semibold))
                if !history.records.isEmpty {
                    Text("\(history.records.count)")
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Color.primary.opacity(0.06), in: Capsule())
                }
                Spacer()
                if history.records.contains(where: { !$0.isPinned }) {
                    Button(L10n.s("清空", "Clear")) {
                        let currentPinned = history.records.first(where: { $0.id == vm.currentRecordID })?.isPinned ?? false
                        history.clearUnpinned()
                        if !currentPinned { vm.currentRecordID = nil }
                    }
                    .font(.system(size: 11))
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)

            Divider()

            if history.records.isEmpty {
                VStack(spacing: 8) {
                    Image(systemName: "clock")
                        .font(.system(size: 22, weight: .light))
                        .foregroundStyle(.tertiary)
                    Text(L10n.s("暂无历史记录", "No history yet"))
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 36)
            } else {
                ScrollView {
                    LazyVStack(spacing: 3) {
                        ForEach(history.sortedRecords) { record in
                            historyRow(record)
                        }
                    }
                    .padding(6)
                }
                .frame(maxHeight: 340)
            }
        }
        .frame(width: 276)
        .alert(L10n.s("重命名", "Rename"), isPresented: Binding(get: { renamingRecord != nil }, set: { if !$0 { renamingRecord = nil } })) {
            TextField(L10n.s("名称", "Name"), text: $renameDraft)
            Button(L10n.s("取消", "Cancel"), role: .cancel) { renamingRecord = nil }
            Button(L10n.s("确定", "OK")) {
                if let rec = renamingRecord {
                    history.rename(id: rec.id, title: renameDraft)
                    if vm.currentRecordID == rec.id {
                        vm.documentTitle = renameDraft
                    }
                }
                renamingRecord = nil
            }
        }
    }

    private func historyRow(_ record: HistoryRecord) -> some View {
        let isCurrent = vm.currentRecordID == record.id
        return HStack(spacing: 10) {
            ZStack {
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(Color(nsColor: .textBackgroundColor))
                if let thumb = history.thumbnail(for: record) {
                    Image(nsImage: thumb)
                        .resizable()
                        .scaledToFit()
                        .padding(2)
                } else {
                    Image(systemName: "doc.richtext")
                        .font(.system(size: 14, weight: .light))
                        .foregroundStyle(.secondary)
                }
            }
            .frame(width: 44, height: 34)
            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(isCurrent ? Color.white.opacity(0.35) : Color.primary.opacity(0.1), lineWidth: 0.75)
            )

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 4) {
                    if record.isPinned {
                        Image(systemName: "pin.fill")
                            .font(.system(size: 8.5))
                            .foregroundStyle(isCurrent ? .white : .orange)
                    }
                    Text(record.title)
                        .font(.system(size: 12, weight: .medium))
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .foregroundStyle(isCurrent ? .white : .primary)
                }
                HStack(spacing: 4) {
                    Text(L10n.s("\(record.elementCount) 图层", "\(record.elementCount) layers"))
                    Text("·")
                    Text(record.updatedAt, style: .relative)
                }
                .font(.system(size: 10.5))
                .foregroundStyle(isCurrent ? .white.opacity(0.8) : .secondary)
                .lineLimit(1)
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .contentShape(Rectangle())
        .background(
            RoundedRectangle(cornerRadius: 7, style: .continuous)
                .fill(isCurrent ? Color.accentColor : Color.clear)
        )
        .onTapGesture {
            vm.openHistoryRecord(record)
            onDismiss()
        }
        .contextMenu {
            Button(record.isPinned ? L10n.s("取消置顶", "Unpin") : L10n.s("置顶", "Pin")) { history.togglePin(id: record.id) }
            Button(L10n.s("重命名…", "Rename…")) {
                renameDraft = record.title
                renamingRecord = record
            }
            if history.imageURL(for: record) != nil {
                Button(L10n.s("重新转换", "Re-vectorize")) {
                    vm.openHistoryRecord(record)
                    onDismiss()
                    vm.convert()
                }
            }
            Button(L10n.s("在访达中显示", "Reveal in Finder")) {
                NSWorkspace.shared.activateFileViewerSelecting([history.svgURL(for: record)])
            }
            Divider()
            Button(L10n.s("删除", "Delete"), role: .destructive) {
                if vm.currentRecordID == record.id { vm.currentRecordID = nil }
                history.delete(id: record.id)
            }
        }
    }
}

// MARK: - Right SVG Studio Drawer (Layers / Inspector / Palette)

struct LayersDrawerView: View {
    @ObservedObject var doc: SVGDocumentModel
    @Binding var selectedTab: InspectorTab
    var onAlign: ((String) -> Void)? = nil
    @ObservedObject private var l10n = L10n.shared
    let onClose: () -> Void

    @State private var searchText = ""
    @State private var collapsedIDs: Set<String> = []
    @State private var draggingNodeID: String?
    @State private var renamingNode: SVGNodeItem?
    @State private var renameDraft = ""

    private var visibleRows: [SVGNodeItem] {
        guard let root = doc.rootNode else { return [] }
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if !q.isEmpty {
            return doc.flatNodes.filter { node in
                node.tag != "svg" && (
                    node.displayName.lowercased().contains(q) ||
                    node.tag.lowercased().contains(q) ||
                    (node.textContent?.lowercased().contains(q) ?? false)
                )
            }
        }
        var rows: [SVGNodeItem] = []
        func walk(_ node: SVGNodeItem) {
            rows.append(node)
            if !collapsedIDs.contains(node.id) {
                for c in node.children { walk(c) }
            }
        }
        for c in root.children { walk(c) }
        return rows
    }

    var body: some View {
        VStack(spacing: 0) {
            // Top bar: tabs + add element + close
            HStack(spacing: 6) {
                Picker("", selection: $selectedTab) {
                    ForEach(InspectorTab.allCases) { tab in
                        Text(tab.title).tag(tab)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.small)

                Button(action: onClose) {
                    Image(systemName: "xmark")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help(L10n.s("收起侧栏", "Hide Inspector"))
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 9)

            Divider()

            if doc.isEmpty {
                VStack(spacing: 8) {
                    Image(systemName: "square.3.layers.3d")
                        .font(.system(size: 24, weight: .light))
                        .foregroundStyle(.tertiary)
                    Text(L10n.s("转换后可在这里编辑图层与属性", "Vectorized layers and properties appear here"))
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }
                .padding()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                switch selectedTab {
                case .layers:
                    layersTabContent
                case .inspector:
                    if doc.isMultiSelected {
                        SVGMultiSelectionInspectorView(doc: doc, onAlign: onAlign)
                    } else if let selected = doc.selectedNode {
                        SVGElementInspectorView(doc: doc, node: selected)
                    } else if let root = doc.rootNode {
                        VStack(spacing: 0) {
                            Text(L10n.s("在画布或图层中点击元素以编辑属性", "Select an element on the canvas or in Layers to inspect"))
                                .font(.system(size: 11.5))
                                .foregroundStyle(.secondary)
                                .multilineTextAlignment(.center)
                                .padding(.horizontal, 14)
                                .padding(.top, 14)
                            SVGElementInspectorView(doc: doc, node: root)
                        }
                    }
                case .palette:
                    SVGPaletteView(doc: doc)
                }
            }
        }
        .background(Color(nsColor: .controlBackgroundColor).opacity(0.55))
        .alert(L10n.s("重命名元素 ID", "Rename Element ID"), isPresented: Binding(get: { renamingNode != nil }, set: { if !$0 { renamingNode = nil } })) {
            TextField(L10n.s("元素 id", "element id"), text: $renameDraft)
            Button(L10n.s("取消", "Cancel"), role: .cancel) { renamingNode = nil }
            Button(L10n.s("确定", "OK")) {
                if let n = renamingNode { doc.renameNode(nodeID: n.id, newID: renameDraft) }
                renamingNode = nil
            }
        }
    }

    private var layersTabContent: some View {
        VStack(spacing: 0) {
            HStack(spacing: 6) {
                Text("\(doc.elementCount) " + L10n.s("元素", "items"))
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
                Spacer()
                Menu {
                    ForEach(SVGNewElementKind.allCases) { kind in
                        Button {
                            doc.addElement(kind)
                        } label: {
                            Label(kind.title, systemImage: kind.symbolName)
                        }
                    }
                } label: {
                    Label(L10n.s("添加", "Add"), systemImage: "plus")
                        .font(.system(size: 10.5, weight: .medium))
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                .help(L10n.s("添加基本图形或文本", "Add Shape or Text"))
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)

            if doc.elementCount > 12 {
                HStack(spacing: 5) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 10.5))
                        .foregroundStyle(.tertiary)
                    TextField(L10n.s("筛选图层…", "Filter layers…"), text: $searchText)
                        .textFieldStyle(.plain)
                        .font(.system(size: 11.5))
                    if !searchText.isEmpty {
                        Button { searchText = "" } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.system(size: 10.5))
                                .foregroundStyle(.tertiary)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(Color(nsColor: .textBackgroundColor).opacity(0.75), in: RoundedRectangle(cornerRadius: 6))
                .padding(.horizontal, 10)
                .padding(.bottom, 6)
            }

            Divider()

            ScrollView {
                LazyVStack(spacing: 1) {
                    ForEach(visibleRows) { node in
                        let activeIDs: Set<String> = doc.selectedNodeIDs.contains(node.id) ? doc.selectedNodeIDs : [node.id]
                        let isMulti = activeIDs.count > 1
                        SimpleLayerRow(
                            node: node,
                            isSelected: doc.selectedNodeIDs.contains(node.id),
                            isHovered: doc.hoveredNodeID == node.id,
                            isCollapsed: collapsedIDs.contains(node.id),
                            showIndent: searchText.isEmpty,
                            onToggleCollapse: {
                                if collapsedIDs.contains(node.id) { collapsedIDs.remove(node.id) }
                                else { collapsedIDs.insert(node.id) }
                            },
                            onSelect: {
                                let flags = NSApp.currentEvent?.modifierFlags ?? []
                                if flags.contains(.command) {
                                    doc.toggleSelection(nodeID: node.id)
                                } else if flags.contains(.shift) {
                                    doc.selectRange(to: node.id, in: visibleRows.map(\.id))
                                } else {
                                    doc.selectedNodeID = node.id
                                }
                            },
                            onInspect: {
                                if !doc.selectedNodeIDs.contains(node.id) {
                                    doc.selectedNodeID = node.id
                                }
                                selectedTab = .inspector
                            },
                            onHover: { hovering in
                                if hovering { doc.hoveredNodeID = node.id }
                                else if doc.hoveredNodeID == node.id { doc.hoveredNodeID = nil }
                            },
                            onToggleVisibility: { doc.toggleVisibility(nodeIDs: activeIDs) },
                            onDelete: { doc.deleteNodes(nodeIDs: activeIDs) }
                        )
                        .contextMenu {
                            Button(L10n.s("编辑属性…", "Inspect…")) {
                                if !doc.selectedNodeIDs.contains(node.id) { doc.selectedNodeID = node.id }
                                selectedTab = .inspector
                            }
                            if !isMulti {
                                Button(L10n.s("重命名 ID…", "Rename ID…")) {
                                    renameDraft = node.elementID ?? ""
                                    renamingNode = node
                                }
                            }
                            Button(isMulti ? L10n.s("复制所选 (\(activeIDs.count)) (⌘D)", "Duplicate (\(activeIDs.count)) (⌘D)") : L10n.s("复制 (⌘D)", "Duplicate (⌘D)")) {
                                doc.duplicateNodes(nodeIDs: activeIDs)
                            }
                            Divider()
                            Button(L10n.s("置于顶层", "Bring to Front")) { doc.bringToFront(nodeIDs: activeIDs) }
                            Button(L10n.s("上移一层 (⌘])", "Bring Forward (⌘])")) { doc.moveSiblings(nodeIDs: activeIDs, delta: 1) }
                            Button(L10n.s("下移一层 (⌘[)", "Send Backward (⌘[)")) { doc.moveSiblings(nodeIDs: activeIDs, delta: -1) }
                            Button(L10n.s("置于底层", "Send to Back")) { doc.sendToBack(nodeIDs: activeIDs) }
                            Divider()
                            if !isMulti && node.tag == "g" {
                                Button(L10n.s("解散分组 (⌘⇧G)", "Ungroup (⌘⇧G)")) { doc.ungroup(nodeID: node.id) }
                            } else {
                                Button(isMulti ? L10n.s("合并成组 (\(activeIDs.count)) (⌘G)", "Group (\(activeIDs.count)) (⌘G)") : L10n.s("打包成组 (⌘G)", "Wrap in Group (⌘G)")) {
                                    doc.groupNodes(nodeIDs: activeIDs)
                                }
                            }
                            if isMulti, let onAlign {
                                Menu(L10n.s("对齐", "Align")) {
                                    Button(L10n.s("左对齐", "Align Left")) { onAlign("left") }
                                    Button(L10n.s("水平居中", "Align Center H")) { onAlign("centerX") }
                                    Button(L10n.s("右对齐", "Align Right")) { onAlign("right") }
                                    Divider()
                                    Button(L10n.s("顶对齐", "Align Top")) { onAlign("top") }
                                    Button(L10n.s("垂直居中", "Align Center V")) { onAlign("centerY") }
                                    Button(L10n.s("底对齐", "Align Bottom")) { onAlign("bottom") }
                                }
                            }
                            Button(node.isHidden ? L10n.s("显示", "Show") : L10n.s("隐藏", "Hide")) {
                                doc.toggleVisibility(nodeIDs: activeIDs)
                            }
                            if !isMulti {
                                Button(L10n.s("复制元素 SVG", "Copy Element SVG")) {
                                    if let svg = doc.standaloneSVG(for: node.id) {
                                        NSPasteboard.general.clearContents()
                                        NSPasteboard.general.setString(svg, forType: .string)
                                    }
                                }
                            }
                            Divider()
                            Button(isMulti ? L10n.s("删除所选 (\(activeIDs.count))", "Delete (\(activeIDs.count))") : L10n.s("删除", "Delete"), role: .destructive) {
                                doc.deleteNodes(nodeIDs: activeIDs)
                            }
                        }
                        .onDrag {
                            draggingNodeID = node.id
                            return NSItemProvider(object: node.id as NSString)
                        }
                        .onDrop(of: [.plainText], isTargeted: nil) { _ in
                            guard let src = draggingNodeID, src != node.id else { return false }
                            doc.reorderNode(sourceID: src, targetID: node.id, intoGroup: node.tag == "g")
                            draggingNodeID = nil
                            return true
                        }
                    }
                }
                .padding(6)
            }
            .onTapGesture {
                doc.selectedNodeID = nil
            }
        }
    }
}

private struct SimpleLayerRow: View {
    let node: SVGNodeItem
    let isSelected: Bool
    let isHovered: Bool
    let isCollapsed: Bool
    let showIndent: Bool
    let onToggleCollapse: () -> Void
    let onSelect: () -> Void
    let onInspect: () -> Void
    let onHover: (Bool) -> Void
    let onToggleVisibility: () -> Void
    let onDelete: () -> Void

    private var indent: CGFloat {
        showIndent ? CGFloat(max(0, node.depth - 1)) * 13 : 0
    }

    var body: some View {
        HStack(spacing: 5) {
            Spacer().frame(width: indent)

            if node.childCount > 0 && showIndent {
                Button(action: onToggleCollapse) {
                    Image(systemName: isCollapsed ? "chevron.right" : "chevron.down")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(isSelected ? Color.white.opacity(0.85) : Color.secondary)
                        .frame(width: 14, height: 14)
                }
                .buttonStyle(.plain)
            } else {
                Spacer().frame(width: 14)
            }

            if let swatch = node.swatchColor, !node.isContainer {
                Circle()
                    .fill(swatch)
                    .frame(width: 8, height: 8)
                    .overlay(Circle().strokeBorder(isSelected ? Color.white.opacity(0.75) : Color.primary.opacity(0.2), lineWidth: 0.75))
            } else {
                Image(systemName: node.symbolName)
                    .font(.system(size: 10.5))
                    .foregroundStyle(isSelected ? Color.white : Color.secondary)
                    .frame(width: 12)
            }

            Text(node.displayName)
                .font(.system(size: 12, weight: node.isContainer ? .medium : .regular))
                .lineLimit(1)
                .truncationMode(.tail)
                .foregroundStyle(isSelected ? Color.white : (node.isHidden ? Color.secondary.opacity(0.55) : Color.primary))

            Spacer(minLength: 4)

            if node.isHidden || isHovered || isSelected {
                HStack(spacing: 4) {
                    Button(action: onToggleVisibility) {
                        Image(systemName: node.isHidden ? "eye.slash" : "eye")
                            .font(.system(size: 11))
                            .foregroundStyle(isSelected ? Color.white.opacity(0.9) : (node.isHidden ? Color.orange : Color.secondary))
                    }
                    .buttonStyle(.plain)
                    .help(node.isHidden ? L10n.s("显示", "Show") : L10n.s("隐藏", "Hide"))

                    if isHovered || isSelected {
                        Button(action: onDelete) {
                            Image(systemName: "trash")
                                .font(.system(size: 10.5))
                                .foregroundStyle(isSelected ? Color.white.opacity(0.85) : Color.secondary)
                        }
                        .buttonStyle(.plain)
                        .help(L10n.s("删除", "Delete"))
                    }
                }
            }
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 5)
        .contentShape(Rectangle())
        .background(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .fill(isSelected ? Color.accentColor : (isHovered ? Color.primary.opacity(0.05) : Color.clear))
        )
        .opacity(node.isHidden && !isSelected ? 0.55 : 1)
        .onTapGesture(count: 2, perform: onInspect)
        .onTapGesture(count: 1, perform: onSelect)
        .onHover(perform: onHover)
    }
}
