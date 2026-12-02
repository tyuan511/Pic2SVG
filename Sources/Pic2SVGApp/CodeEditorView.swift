// CodeEditorView.swift — Clean native monospaced SVG XML source editor with
// smart-quotes disabled, live XML validation, formatting, and one-click apply.

import AppKit
import SwiftUI

struct CodeEditorView: View {
    @ObservedObject var doc: SVGDocumentModel
    @ObservedObject private var l10n = L10n.shared

    @State private var draft = ""
    @State private var errorMessage: String?
    @State private var isDirty = false
    @State private var copied = false

    var body: some View {
        VStack(spacing: 0) {
            // Toolbar strip
            HStack(spacing: 10) {
                HStack(spacing: 5) {
                    Circle()
                        .fill(errorMessage == nil ? Color.green : Color.red)
                        .frame(width: 7, height: 7)
                    if let err = errorMessage {
                        Text(err)
                            .font(.system(size: 11.5))
                            .foregroundStyle(.red)
                            .lineLimit(1)
                    } else {
                        Text(isDirty ? L10n.s("未应用修改", "Unsaved edits") : L10n.s("XML 有效", "Valid XML"))
                            .font(.system(size: 11.5))
                            .foregroundStyle(.secondary)
                    }
                }

                Spacer()

                let lineCount = draft.components(separatedBy: "\n").count
                let byteStr = ByteCountFormatter.string(fromByteCount: Int64(draft.utf8.count), countStyle: .file)
                Text(L10n.s("\(lineCount) 行 · \(byteStr)", "\(lineCount) lines · \(byteStr)"))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.tertiary)

                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(draft, forType: .string)
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
                } label: {
                    Label(copied ? L10n.s("已复制", "Copied") : L10n.s("复制", "Copy"), systemImage: copied ? "checkmark" : "doc.on.doc")
                }
                .controlSize(.small)

                if isDirty {
                    Button(L10n.s("还原", "Revert")) {
                        draft = doc.cleanSVG
                        errorMessage = nil
                        isDirty = false
                    }
                    .controlSize(.small)
                }

                Button(L10n.s("应用到画布", "Apply to Canvas")) {
                    applyChanges()
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .disabled(!isDirty)
                .keyboardShortcut("s", modifiers: [.command])
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(Color(nsColor: .controlBackgroundColor))

            Divider()

            MonospacedTextView(text: $draft) { newValue in
                isDirty = (newValue != doc.cleanSVG)
                validateQuick(newValue)
            }
        }
        .onAppear {
            draft = doc.cleanSVG
            isDirty = false
            errorMessage = nil
        }
        .onChange(of: doc.revision) {
            if !isDirty {
                draft = doc.cleanSVG
            }
        }
    }

    private func validateQuick(_ xml: String) {
        guard !xml.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            errorMessage = L10n.s("SVG 内容不能为空", "SVG content cannot be empty")
            return
        }
        do {
            let parsed = try XMLDocument(xmlString: xml, options: [])
            if parsed.rootElement()?.name != "svg" {
                errorMessage = L10n.s("根节点必须是 <svg>", "Root element must be <svg>")
            } else {
                errorMessage = nil
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func applyChanges() {
        if let err = doc.applyRawCode(draft) {
            errorMessage = err
        } else {
            errorMessage = nil
            draft = doc.cleanSVG
            isDirty = false
        }
    }
}

private struct MonospacedTextView: NSViewRepresentable {
    @Binding var text: String
    var onEdit: (String) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(parent: self) }

    func makeNSView(context: Context) -> NSScrollView {
        let scrollView = NSTextView.scrollableTextView()
        scrollView.hasVerticalScroller = true
        scrollView.hasHorizontalScroller = true
        scrollView.borderType = .noBorder

        guard let tv = scrollView.documentView as? NSTextView else { return scrollView }
        tv.delegate = context.coordinator
        tv.isEditable = true
        tv.isSelectable = true
        tv.isRichText = false
        tv.allowsUndo = true
        tv.usesFontPanel = false
        tv.isAutomaticQuoteSubstitutionEnabled = false
        tv.isAutomaticDashSubstitutionEnabled = false
        tv.isAutomaticTextReplacementEnabled = false
        tv.isAutomaticSpellingCorrectionEnabled = false
        tv.font = NSFont.monospacedSystemFont(ofSize: 12.5, weight: .regular)
        tv.textContainerInset = NSSize(width: 14, height: 14)
        tv.backgroundColor = NSColor.textBackgroundColor
        tv.textColor = NSColor.labelColor
        tv.isHorizontallyResizable = true
        tv.textContainer?.widthTracksTextView = false
        tv.textContainer?.containerSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        tv.string = text
        return scrollView
    }

    func updateNSView(_ scrollView: NSScrollView, context: Context) {
        context.coordinator.parent = self
        guard let tv = scrollView.documentView as? NSTextView else { return }
        if tv.string != text {
            let sel = tv.selectedRange()
            tv.string = text
            let clamped = NSRange(location: min(sel.location, (text as NSString).length), length: 0)
            tv.setSelectedRange(clamped)
        }
    }

    final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: MonospacedTextView
        init(parent: MonospacedTextView) { self.parent = parent }

        func textDidChange(_ notification: Notification) {
            guard let tv = notification.object as? NSTextView else { return }
            let val = tv.string
            parent.text = val
            parent.onEdit(val)
        }
    }
}
