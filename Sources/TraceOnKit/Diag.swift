// Diag.swift — stage-level tensor dumps (.npy Float32) for parity debugging
// against the reference MLX implementation.

import Foundation
import MLX

public enum NPY {
    /// Write an MLXArray as a little-endian Float32 .npy v1.0 file.
    public static func save(_ array: MLXArray, to url: URL) throws {
        let a = array.asType(.float32)
        MLX.eval(a)
        let shape = (0..<a.ndim).map { a.dim($0) }
        let shapeStr = "(" + shape.map(String.init).joined(separator: ",") + (shape.count == 1 ? ",)" : ")")
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': \(shapeStr)}"
        let base = 6 + 2 + header.utf8.count
        let pad = (64 - base % 64) % 64
        let padded = header + String(repeating: " ", count: max(pad, 1) - 1) + "\n"
        var data = Data()
        data.append(contentsOf: [0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59])
        data.append(contentsOf: [0x01, 0x00])
        let len = UInt16(padded.utf8.count)
        data.append(contentsOf: [UInt8(len & 0xFF), UInt8(len >> 8)])
        data.append(padded.data(using: .ascii)!)
        data.append(a.asData(access: .copy).data)
        try data.write(to: url)
    }
}
