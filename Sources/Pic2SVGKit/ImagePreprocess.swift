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
        rgba.bytes.withUnsafeBufferPointer { srcBuf in
            rgb.withUnsafeMutableBufferPointer { dstBuf in
                let src = srcBuf.baseAddress!
                let dst = dstBuf.baseAddress!
                let rows = rgba.height
                let cols = rgba.width
                DispatchQueue.concurrentPerform(iterations: rows) { y in
                    let rowPx = y * cols
                    for x in 0..<cols {
                        let i = rowPx + x
                        let base = i * 4
                        let outBase = i * 3
                        let a = src[base + 3]
                        if a == 255 {
                            dst[outBase + 0] = Float(src[base + 0])
                            dst[outBase + 1] = Float(src[base + 1])
                            dst[outBase + 2] = Float(src[base + 2])
                        } else if a == 0 {
                            dst[outBase + 0] = 255.0
                            dst[outBase + 1] = 255.0
                            dst[outBase + 2] = 255.0
                        } else {
                            let af = Float(a) / 255.0
                            let inv = 255.0 * (1.0 - af)
                            dst[outBase + 0] = Float(src[base + 0]) * af + inv
                            dst[outBase + 1] = Float(src[base + 1]) * af + inv
                            dst[outBase + 2] = Float(src[base + 2]) * af + inv
                        }
                    }
                }
            }
        }

        let scale = Float(resolution) / Float(max(rgba.width, rgba.height))
        let rw = max(1, Int((Float(rgba.width) * scale).rounded()))
        let rh = max(1, Int((Float(rgba.height) * scale).rounded()))
        let resized = PILResize.resize(rgb, width: rgba.width, height: rgba.height,
                                       toWidth: rw, toHeight: rh)

        let padValue = ((Float(127) / 255.0) - 0.5) / 0.5
        let offX = (resolution - rw) / 2
        let offY = (resolution - rh) / 2
        let rowElems = rw * 3
        let outRowStride = resolution * 3
        let invScale: Float = 2.0 / 255.0
        let out = [Float](unsafeUninitializedCapacity: resolution * outRowStride) { buf, initializedCount in
            initializedCount = resolution * outRowStride
            guard let dst = buf.baseAddress else { return }
            resized.withUnsafeBufferPointer { srcBuf in
                let src = srcBuf.baseAddress!
                DispatchQueue.concurrentPerform(iterations: resolution) { y in
                    let dstRow = dst + y * outRowStride
                    if y < offY || y >= offY + rh {
                        for x in 0..<outRowStride { dstRow[x] = padValue }
                    } else {
                        let leftElems = offX * 3
                        let rightStart = leftElems + rowElems
                        for x in 0..<leftElems { dstRow[x] = padValue }
                        let srcRow = src + (y - offY) * rowElems
                        for x in 0..<rowElems {
                            dstRow[leftElems + x] = srcRow[x] * invScale - 1.0
                        }
                        for x in rightStart..<outRowStride { dstRow[x] = padValue }
                    }
                }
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
        // Keep the image's own RGB color space so CoreGraphics does not color-match
        // (matching PIL raw decode), but fall back to sRGB for non-RGB images
        // (grayscale, CMYK, indexed) so RGBA CGContext creation never fails.
        let colorSpace: CGColorSpace
        if let cs = cg.colorSpace, cs.model == .rgb {
            colorSpace = cs
        } else {
            colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        }
        var raw = [UInt8](repeating: 0, count: iw * ih * 4)
        raw.withUnsafeMutableBytes { ptr in
            guard let ctx = CGContext(
                data: ptr.baseAddress, width: iw, height: ih,
                bitsPerComponent: 8, bytesPerRow: iw * 4,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else { return }
            ctx.interpolationQuality = .none
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: iw, height: ih))
        }

        // Un-premultiply (CG premultipliedLast) so white-compositing math is exact.
        let hasAlpha: Bool
        switch cg.alphaInfo {
        case .none, .noneSkipLast, .noneSkipFirst: hasAlpha = false
        default: hasAlpha = true
        }
        if hasAlpha {
            raw.withUnsafeMutableBufferPointer { buf in
                let ptr = buf.baseAddress!
                DispatchQueue.concurrentPerform(iterations: ih) { y in
                    let rowStart = y * iw
                    for x in 0..<iw {
                        let base = (rowStart + x) * 4
                        let a = Int(ptr[base + 3])
                        if a > 0, a < 255 {
                            let half = a / 2
                            ptr[base + 0] = UInt8(min(255, (Int(ptr[base + 0]) * 255 + half) / a))
                            ptr[base + 1] = UInt8(min(255, (Int(ptr[base + 1]) * 255 + half) / a))
                            ptr[base + 2] = UInt8(min(255, (Int(ptr[base + 2]) * 255 + half) / a))
                        }
                    }
                }
            }
        }

        if exifOrientation == 1 {
            return (raw, iw, ih)
        }

        // Oriented dimensions.
        let rotated = exifOrientation >= 5          // 5..8 swap width/height
        let (w, h) = rotated ? (ih, iw) : (iw, ih)

        let out = [UInt8](unsafeUninitializedCapacity: w * h * 4) { buf, initializedCount in
            initializedCount = w * h * 4
            guard let dstPtr = buf.baseAddress else { return }
            raw.withUnsafeBufferPointer { srcBuf in
                let srcPtr = srcBuf.baseAddress!
                DispatchQueue.concurrentPerform(iterations: h) { v in
                    for u in 0..<w {
                        // (sx, sy) = stored-orientation coords for oriented pixel (u, v)
                        let sx: Int, sy: Int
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
                        dstPtr[dst + 0] = srcPtr[src + 0]
                        dstPtr[dst + 1] = srcPtr[src + 1]
                        dstPtr[dst + 2] = srcPtr[src + 2]
                        dstPtr[dst + 3] = srcPtr[src + 3]
                    }
                }
            }
        }
        return (out, w, h)
    }
}
