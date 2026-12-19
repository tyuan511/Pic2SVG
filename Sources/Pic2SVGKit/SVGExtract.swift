// SVGExtract.swift — pull the SVG document out of the raw model output and
// validate it with XMLParser.

import Foundation

public enum SVGExtract {
    /// Extract `<svg ...>...</svg>`; returns nil if no closed document is present.
    public static func extract(from raw: String) -> String? {
        guard let open = raw.range(of: "<svg") else { return nil }
        guard let close = raw.range(of: "</svg>", range: open.upperBound..<raw.endIndex) else { return nil }
        let svg = String(raw[open.lowerBound..<close.upperBound])
        return isValidXML(svg) ? svg : nil
    }

    /// Best-effort partial document for live preview: truncates at the last
    /// complete tag boundary and closes any still-open ancestor tags so WebKit
    /// receives well-formed XML instead of a broken mid-attribute fragment.
    public static func partialPreview(from raw: String) -> String? {
        var previewer = PartialPreviewer()
        return previewer.update(raw: raw)
    }

    /// Stateful streaming helper that scans only newly completed tags on each
    /// update, turning repeated preview generation from O(N²) into O(N).
    public struct PartialPreviewer: Sendable {
        private var startUTF8Offset: Int?
        private var svgTagClosed = false
        private var scannedUTF8Offset = 0
        private var lastSafeUTF8Offset = 0
        private var stack: [String] = []
        private var lastResult: String?

        public init() {}

        public mutating func reset() {
            startUTF8Offset = nil
            svgTagClosed = false
            scannedUTF8Offset = 0
            lastSafeUTF8Offset = 0
            stack.removeAll(keepingCapacity: true)
            lastResult = nil
        }

        public mutating func update(raw: String) -> String? {
            var copy = raw
            return copy.withUTF8 { bytes -> String? in
                let total = bytes.count
                if total < scannedUTF8Offset { reset() }
                if let open = startUTF8Offset, total < open { reset() }

                let openOffset: Int
                if let open = startUTF8Offset {
                    openOffset = open
                } else {
                    guard let found = Self.findBytes(bytes, needle: Self.openSVG, from: 0) else { return nil }
                    openOffset = found
                    startUTF8Offset = found
                    scannedUTF8Offset = found
                    lastSafeUTF8Offset = found
                }

                // Check for a closing </svg> starting just before the last scanned position
                // so a tag split across chunks is still caught.
                let closeSearchStart = max(openOffset, scannedUTF8Offset - Self.closeSVG.count)
                if let closePos = Self.findBytes(bytes, needle: Self.closeSVG, from: closeSearchStart) {
                    let end = closePos + Self.closeSVG.count
                    let res = String(decoding: bytes[openOffset..<end], as: UTF8.self)
                    lastResult = res
                    return res
                }

                var i = scannedUTF8Offset
                var changed = false

                while i < total {
                    // Find '<'
                    var lt = i
                    while lt < total && bytes[lt] != 0x3C { lt += 1 }
                    if lt >= total {
                        i = total
                        break
                    }

                    // Find matching '>' outside quotes so attribute values containing '>' never split tags.
                    var scan = lt + 1
                    var quote: UInt8 = 0
                    var gt = -1
                    while scan < total {
                        let b = bytes[scan]
                        if quote != 0 {
                            if b == quote { quote = 0 }
                        } else if b == 0x22 || b == 0x27 { // '"' or '\''
                            quote = b
                        } else if b == 0x3E { // '>'
                            gt = scan
                            break
                        }
                        scan += 1
                    }
                    if gt < 0 {
                        // Incomplete tag; resume from '<' next update.
                        i = lt
                        break
                    }

                    let innerStart = lt + 1
                    i = gt + 1
                    svgTagClosed = true
                    lastSafeUTF8Offset = i
                    changed = true

                    if innerStart < gt {
                        let first = bytes[innerStart]
                        if first == 0x21 || first == 0x3F { continue } // '!' or '?'
                        if first == 0x2F { // '/'
                            let nameStart = innerStart + 1
                            var p = nameStart
                            while p < gt && !Self.isASCIIWhitespace(bytes[p]) { p += 1 }
                            if nameStart < p {
                                let name = String(decoding: bytes[nameStart..<p], as: UTF8.self)
                                if let match = stack.lastIndex(where: { $0 == name }) {
                                    stack.removeSubrange(match...)
                                }
                            }
                        } else if bytes[gt - 1] != 0x2F { // not self-closing "/>"
                            var p = innerStart
                            while p < gt {
                                let b = bytes[p]
                                if Self.isASCIIWhitespace(b) || b == 0x2F { break }
                                p += 1
                            }
                            if innerStart < p {
                                stack.append(String(decoding: bytes[innerStart..<p], as: UTF8.self))
                            }
                        }
                    }
                }

                scannedUTF8Offset = i
                guard svgTagClosed else { return nil }
                if !changed, let cached = lastResult {
                    return cached
                }

                var result = String(decoding: bytes[openOffset..<lastSafeUTF8Offset], as: UTF8.self)
                if !stack.isEmpty {
                    var suffix = ""
                    suffix.reserveCapacity(stack.count * 6)
                    for tag in stack.reversed() {
                        suffix += "</\(tag)>"
                    }
                    result += suffix
                }
                lastResult = result
                return result
            }
        }

        private static let openSVG: [UInt8] = Array("<svg".utf8)
        private static let closeSVG: [UInt8] = Array("</svg>".utf8)

        private static func findBytes(_ hay: UnsafeBufferPointer<UInt8>, needle: [UInt8], from start: Int) -> Int? {
            let nLen = needle.count
            guard start + nLen <= hay.count else { return nil }
            let limit = hay.count - nLen
            let first = needle[0]
            var idx = start
            while idx <= limit {
                if hay[idx] == first {
                    var ok = true
                    for j in 1..<nLen {
                        if hay[idx + j] != needle[j] { ok = false; break }
                    }
                    if ok { return idx }
                }
                idx += 1
            }
            return nil
        }

        @inline(__always)
        private static func isASCIIWhitespace(_ b: UInt8) -> Bool {
            b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D
        }
    }

    static func isValidXML(_ s: String) -> Bool {
        guard let data = s.data(using: .utf8) else { return false }
        let parser = XMLParser(data: data)
        return parser.parse()
    }
}
