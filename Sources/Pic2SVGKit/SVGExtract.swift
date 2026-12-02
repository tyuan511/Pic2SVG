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

    /// Best-effort partial document for live preview: everything from `<svg`,
    /// closed with `</svg>` so browsers render the fragment.
    public static func partialPreview(from raw: String) -> String? {
        guard let open = raw.range(of: "<svg", options: .regularExpression) else { return nil }
        var partial = String(raw[open.lowerBound...])
        if !partial.contains("</svg>") {
            partial += "</svg>"
        }
        return partial
    }

    static func isValidXML(_ s: String) -> Bool {
        guard let data = s.data(using: .utf8) else { return false }
        let parser = XMLParser(data: data)
        return parser.parse()
    }
}
