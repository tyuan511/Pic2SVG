// SVGExtract.swift — pull the SVG document out of the raw model output and
// validate it with XMLParser.

import Foundation

public enum SVGExtract {
    /// Extract `<svg ...>...</svg>`; returns nil if no closed document is present.
    public static func extract(from raw: String) -> String? {
        guard let open = raw.range(of: "<svg", options: .regularExpression) else { return nil }
        guard let close = raw.range(of: "</svg>", options: .regularExpression, range: open.upperBound..<raw.endIndex) else { return nil }
        let svg = String(raw[open.lowerBound..<close.upperBound])
        return isValidXML(svg) ? svg : nil
    }

    /// Best-effort partial document for live preview: truncates at the last
    /// complete tag boundary and closes any still-open ancestor tags so WebKit
    /// receives well-formed XML instead of a broken mid-attribute fragment.
    public static func partialPreview(from raw: String) -> String? {
        guard let open = raw.range(of: "<svg", options: .regularExpression) else { return nil }
        if let close = raw.range(of: "</svg>", range: open.upperBound..<raw.endIndex) {
            return String(raw[open.lowerBound..<close.upperBound])
        }
        let slice = raw[open.lowerBound...]
        // Wait until the opening <svg ...> tag itself is closed.
        guard let svgTagEnd = slice.firstIndex(of: ">") else { return nil }
        // Trim back to the last complete tag boundary '>'.
        guard let lastClose = slice.lastIndex(of: ">"), lastClose >= svgTagEnd else { return nil }
        let safePrefix = slice[...lastClose]

        // Track unclosed container tags (skipping self-closing, comments, and processing instructions).
        var stack: [String] = []
        var idx = safePrefix.startIndex
        while idx < safePrefix.endIndex {
            guard let lt = safePrefix[idx...].firstIndex(of: "<") else { break }
            guard let gt = safePrefix[lt...].firstIndex(of: ">") else { break }
            let inner = safePrefix[safePrefix.index(after: lt)..<gt]
            idx = safePrefix.index(after: gt)
            if inner.isEmpty || inner.hasPrefix("!") || inner.hasPrefix("?") { continue }
            if inner.hasPrefix("/") {
                let name = inner.dropFirst().prefix(while: { !$0.isWhitespace })
                if let match = stack.lastIndex(where: { $0 == name }) {
                    stack.removeSubrange(match...)
                }
            } else if !inner.hasSuffix("/") {
                let name = inner.prefix(while: { !$0.isWhitespace && $0 != "/" })
                if !name.isEmpty {
                    stack.append(String(name))
                }
            }
        }

        var result = String(safePrefix)
        for tag in stack.reversed() {
            result += "</\(tag)>"
        }
        return result
    }

    static func isValidXML(_ s: String) -> Bool {
        guard let data = s.data(using: .utf8) else { return false }
        let parser = XMLParser(data: data)
        return parser.parse()
    }
}
