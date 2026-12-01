// ImagePreprocess.swift — input pipeline matching the official scripts exactly:
//   1. EXIF orientation (via explicit index remap — no CG matrix guesswork)
//   2. alpha composited onto white
//   3. long edge -> 2048 with Pillow-BICUBIC, center on a gray (127,127,127) 2048x2048 canvas
//   4. normalize to [-1, 1]  ( (v/255 - 0.5) / 0.5 — NOT ImageNet stats )

import CoreGraphics
import ImageIO
import Foundation
import MLX

public enum ImagePreprocessError: Error, CustomStringConvertible {
    case unreadable(String)
    public var description: String { switch self { case .unreadable(let p): return "无法读取图片: \(p)" } }
}

public struct PreparedImage {
    /// interleaved RGB, size*size*3, range [-1, 1]
    public let pixels: [Float]
    public let size: Int

    /// NHWC MLXArray shaped (1, size, size, 3)
    public func mlxArray() -> MLXArray {
        MLXArray(pixels, [size, size, 3])[.newAxis, 0..., 0..., 0...]
    }
}

public enum ImagePreprocess {
    public static func prepare(at url: URL, resolution: Int = SVGModelConfig.inputResolution) throws -> PreparedImage {
        let rgba = try loadOrientedRGBA(url)                    // (w, h)
        let pxCount = rgba.width * rgba.height
        var rgb = [Float](repeating: 0, count: pxCount * 3)
        for i in 0..<pxCount {
            let base = i * 4
            let a = Float(rgba.bytes[base + 3])
            let af = a / 255.0
            for c in 0..<3 {
                let v = Float(rgba.bytes[base + c])
                rgb[i * 3 + c] = v * af + 255.0 * (1.0 - af)
            }
        }

        let scale = Float(resolution) / Float(max(rgba.width, rgba.height))
        let rw = max(1, Int((Float(rgba.width) * scale).rounded()))
        let rh = max(1, Int((Float(rgba.height) * scale).rounded()))
        let resized = PILResize.resize(rgb, width: rgba.width, height: rgba.height,
                                       toWidth: rw, toHeight: rh)

        let padValue = ((Float(127) / 255.0) - 0.5) / 0.5
        var out = [Float](repeating: padValue, count: resolution * resolution * 3)
        let offX = (resolution - rw) / 2
        let offY = (resolution - rh) / 2
        for y in 0..<rh {
            let srcRow = y * rw * 3
            let dstRow = ((y + offY) * resolution + offX) * 3
            for x in 0..<(rw * 3) {
                out[dstRow + x] = ((resized[srcRow + x] / 255.0) - 0.5) / 0.5
            }
        }
        return PreparedImage(pixels: out, size: resolution)
    }

    /// Decode an image, apply EXIF orientation by index remap. Returns RGBA8 (unpremultiplied
    /// against white happens later) plus oriented dimensions.
    static func loadOrientedRGBA(_ url: URL) throws -> (bytes: [UInt8], width: Int, height: Int) {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
            throw ImagePreprocessError.unreadable(url.path)
        }
        let index = 0
        guard let cg = CGImageSourceCreateImageAtIndex(source, index, [kCGImageSourceShouldCache: false] as CFDictionary) else {
            throw ImagePreprocessError.unreadable(url.path)
        }
        var exifOrientation: UInt32 = 1
        if let props = CGImageSourceCopyPropertiesAtIndex(source, index, nil) as? [CFString: Any],
           let raw = props[kCGImagePropertyOrientation] as? UInt32, (1...8).contains(raw) {
            exifOrientation = raw
        }

        let iw = cg.width, ih = cg.height
        // Draw in stored orientation, RGBA8. Row 0 of the buffer = top scanline.
        // Use the image's own color space so CoreGraphics does not color-match
        // (the reference pipeline's PIL decode keeps raw values).
        var raw = [UInt8](repeating: 0, count: iw * ih * 4)
        raw.withUnsafeMutableBytes { ptr in
            guard let ctx = CGContext(
                data: ptr.baseAddress, width: iw, height: ih,
                bitsPerComponent: 8, bytesPerRow: iw * 4,
                space: cg.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else { return }
            ctx.interpolationQuality = .none
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: iw, height: ih))
        }

        // Un-premultiply (CG premultipliedLast) so white-compositing math is exact.
        for i in 0..<(iw * ih) {
            let a = Int(raw[i * 4 + 3])
            if a > 0, a < 255 {
                for c in 0..<3 {
                    let v = Int(raw[i * 4 + c])
                    raw[i * 4 + c] = UInt8(min(255, (v * 255 + a / 2) / a))
                }
            }
        }

        // Oriented dimensions.
        let rotated = exifOrientation >= 5          // 5..8 swap width/height
        let (w, h) = rotated ? (ih, iw) : (iw, ih)

        var out = [UInt8](repeating: 255, count: w * h * 4)
        for v in 0..<h {
            for u in 0..<w {
                // (sx, sy) = stored-orientation coords for oriented pixel (u, v)
                var sx: Int, sy: Int
                switch exifOrientation {
                case 1: (sx, sy) = (u, v)                          // up
                case 2: (sx, sy) = (iw - 1 - u, v)                 // upMirrored
                case 3: (sx, sy) = (iw - 1 - u, ih - 1 - v)        // down
                case 4: (sx, sy) = (u, ih - 1 - v)                 // downMirrored
                case 5: (sx, sy) = (v, u)                          // leftMirrored (transpose)
                case 6: (sx, sy) = (v, ih - 1 - u)                 // right (90° CW display)
                case 7: (sx, sy) = (iw - 1 - v, ih - 1 - u)        // rightMirrored (transverse)
                case 8: (sx, sy) = (iw - 1 - v, u)                 // left (90° CCW display)
                default: (sx, sy) = (u, v)
                }
                // CGBitmapContext memory row 0 is the top scanline: index directly.
                let src = (sy * iw + sx) * 4
                let dst = (v * w + u) * 4
                out[dst + 0] = raw[src + 0]
                out[dst + 1] = raw[src + 1]
                out[dst + 2] = raw[src + 2]
                out[dst + 3] = raw[src + 3]
            }
        }
        return (out, w, h)
    }
}
