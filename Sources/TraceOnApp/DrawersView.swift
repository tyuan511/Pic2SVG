// DrawersView.swift — Clean, lightweight on-demand drawers for History (left)
// and SVG Layers (right). Both are collapsed by default to keep the converter
// uncluttered and focused on the canvas.

import AppKit
import SwiftUI

// MARK: - History Dropdown Popover

struct HistoryPopoverView: View {
    @EnvironmentObject var vm: ConverterViewModel
    @ObservedObject var history: HistoryStore
    let onDismiss: () -> Void

    @State private var renamingRecord: HistoryRecord?
    @State private var renameDraft = ""

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("历史记录")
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
                    Button("清空") {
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
                    Text("暂无历史记录")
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
        .alert("重命名", isPresented: Binding(get: { renamingRecord != nil }, set: { if !$0 { renamingRecord = nil } })) {
            TextField("名称", text: $renameDraft)
            Button("取消", role: .cancel) { renamingRecord = nil }
            Button("确定") {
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
                    Text("\(record.elementCount) 图层")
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
            Button(record.isPinned ? "取消置顶" : "置顶") { history.togglePin(id: record.id) }
            Button("重命名…") {
                renameDraft = record.title
                renamingRecord = record
            }
            if history.imageURL(for: record) != nil {
                Button("重新转换") {
                    vm.openHistoryRecord(record)
                    onDismiss()
                    vm.convert()
                }
            }
            Button("在访达中显示") {
                NSWorkspace.shared.activateFileViewerSelecting([history.svgURL(for: record)])
            }
            Divider()
            Button("删除", role: .destructive) {
                if vm.currentRecordID == record.id { vm.currentRecordID = nil }
                history.delete(id: record.id)
            }
        }
    }
}

// MARK: - Right SVG Layers Drawer

struct LayersDrawerView: View {
    @ObservedObject var doc: SVGDocumentModel
    let onClose: () -> Void

    @State private var searchText = ""
    @State private var collapsedIDs: Set<String> = []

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
            HStack {
                Text("图层")
                    .font(.system(size: 12.5, weight: .semibold))
                if doc.elementCount > 0 {
                    Text("\(doc.elementCount)")
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Color.primary.opacity(0.06), in: Capsule())
                }
                Spacer()
                Button(action: onClose) {
                    Image(systemName: "xmark")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help("收起图层")
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)

            if doc.elementCount > 12 {
                HStack(spacing: 5) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 10.5))
                        .foregroundStyle(.tertiary)
                    TextField("筛选图层…", text: $searchText)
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
                .padding(.bottom, 8)
            }

            Divider()

            if doc.isEmpty {
                VStack(spacing: 8) {
                    Image(systemName: "square.3.layers.3d")
                        .font(.system(size: 24, weight: .light))
                        .foregroundStyle(.tertiary)
                    Text("转换后可在这里查看分层")
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollView {
                    LazyVStack(spacing: 1) {
                        ForEach(visibleRows) { node in
                            SimpleLayerRow(
                                node: node,
                                isSelected: doc.selectedNodeID == node.id,
                                isHovered: doc.hoveredNodeID == node.id,
                                isCollapsed: collapsedIDs.contains(node.id),
                                showIndent: searchText.isEmpty,
                                onToggleCollapse: {
                                    if collapsedIDs.contains(node.id) { collapsedIDs.remove(node.id) }
                                    else { collapsedIDs.insert(node.id) }
                                },
                                onSelect: { doc.selectedNodeID = node.id },
                                onHover: { hovering in
                                    if hovering { doc.hoveredNodeID = node.id }
                                    else if doc.hoveredNodeID == node.id { doc.hoveredNodeID = nil }
                                },
                                onToggleVisibility: { doc.toggleVisibility(nodeID: node.id) },
                                onDelete: { doc.deleteNode(nodeID: node.id) }
                            )
                        }
                    }
                    .padding(6)
                }
                .onTapGesture {
                    doc.selectedNodeID = nil
                }
            }
        }
        .background(Color(nsColor: .controlBackgroundColor).opacity(0.55))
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
                    .help(node.isHidden ? "显示" : "隐藏")

                    if isHovered || isSelected {
                        Button(action: onDelete) {
                            Image(systemName: "trash")
                                .font(.system(size: 10.5))
                                .foregroundStyle(isSelected ? Color.white.opacity(0.85) : Color.secondary)
                        }
                        .buttonStyle(.plain)
                        .help("删除")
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
        .onTapGesture(perform: onSelect)
        .onHover(perform: onHover)
    }
}
