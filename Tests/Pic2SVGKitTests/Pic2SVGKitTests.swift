import Foundation
import MLX
import MLXRandom
import XCTest
@testable import Pic2SVGKit

final class Pic2SVGKitTests: XCTestCase {
    func testSVGExtractClosedValidDocument() {
        let raw = "prefix text <svg viewBox=\"0 0 100 100\"><rect width=\"10\" height=\"10\"/></svg> trailing"
        XCTAssertEqual(
            SVGExtract.extract(from: raw),
            "<svg viewBox=\"0 0 100 100\"><rect width=\"10\" height=\"10\"/></svg>"
        )
    }

    func testSVGExtractRejectsInvalidOrUnclosed() {
        XCTAssertNil(SVGExtract.extract(from: "<svg><rect>"))
        XCTAssertNil(SVGExtract.extract(from: "<svg><rect></g></svg>"))
        XCTAssertNil(SVGExtract.extract(from: "plain text only"))
    }

    func testPartialPreviewClosesOpenContainers() {
        let raw = "```xml\n<svg viewBox=\"0 0 10 10\"><g id=\"a\"><rect width=\"5\" height=\"5\"/><text>hel"
        XCTAssertEqual(
            SVGExtract.partialPreview(from: raw),
            "<svg viewBox=\"0 0 10 10\"><g id=\"a\"><rect width=\"5\" height=\"5\"/><text></text></g></svg>"
        )
    }

    func testPartialPreviewHandlesQuotedAngleBracket() {
        let raw = "<svg viewBox=\"0 0 10 10\"><g data-label=\"a > b\"><path d=\"M0 0\"/>"
        XCTAssertEqual(
            SVGExtract.partialPreview(from: raw),
            "<svg viewBox=\"0 0 10 10\"><g data-label=\"a > b\"><path d=\"M0 0\"/></g></svg>"
        )
    }

    func testPartialPreviewerIncrementalMatchesOneShot() {
        let chunks = [
            "lead ",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 200 100\">",
            "<g id=\"layer1\"><rect x=\"0\" y=\"0\" width=\"10\" height=\"10\" data-hint=\"x>0\"/>",
            "<text x=\"1\" y=\"2\">Hi</te",
            "xt>",
            "</g>",
            "</sv",
            "g> extra"
        ]
        var previewer = SVGExtract.PartialPreviewer()
        var acc = ""
        for chunk in chunks {
            acc += chunk
            let inc = previewer.update(raw: acc)
            let oneShot = SVGExtract.partialPreview(from: acc)
            XCTAssertEqual(inc, oneShot, "Mismatch at: \(acc)")
        }
        XCTAssertEqual(
            previewer.update(raw: acc),
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 200 100\"><g id=\"layer1\"><rect x=\"0\" y=\"0\" width=\"10\" height=\"10\" data-hint=\"x>0\"/><text x=\"1\" y=\"2\">Hi</text></g></svg>"
        )
    }

    func testWeightBagThrowsOnMissingWeight() {
        let bag = WeightBag([:])
        XCTAssertThrowsError(try bag.get("nonexistent.weight")) { error in
            guard case Pic2SVGError.badCheckpoint = error else {
                return XCTFail("Expected Pic2SVGError.badCheckpoint, got \(error)")
            }
        }
    }

    func testKVCacheGeometricGrowthAndRollback() {
        let cache = KVCache()
        let k0 = MLX.ones([1, 2, 1000, 4], dtype: .float32)
        let v0 = MLX.ones([1, 2, 1000, 4], dtype: .float32)
        let (outK0, _) = cache.update(keys: k0, values: v0)
        XCTAssertEqual(outK0.dim(2), 1000)
        XCTAssertEqual(cache.offset, 1000)

        let k1 = MLX.ones([1, 2, 1500, 4], dtype: .float32)
        let v1 = MLX.ones([1, 2, 1500, 4], dtype: .float32)
        let (outK1, _) = cache.update(keys: k1, values: v1)
        XCTAssertEqual(outK1.dim(2), 2500)
        XCTAssertEqual(cache.offset, 2500)

        cache.rollback(to: 1200)
        XCTAssertEqual(cache.offset, 1200)
        cache.reset()
        XCTAssertEqual(cache.offset, 0)
    }

    func testPILResizeDimensionsAndRange() {
        let w = 64, h = 48
        var src = [Float](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            src[i * 3 + 0] = Float(i % 256)
            src[i * 3 + 1] = 128
            src[i * 3 + 2] = 255
        }
        let dst = PILResize.resize(src, width: w, height: h, toWidth: 32, toHeight: 24)
        XCTAssertEqual(dst.count, 32 * 24 * 3)
        XCTAssertTrue(dst.allSatisfy { $0 >= 0 && $0 <= 255 })
        XCTAssertEqual(dst[1], 128, accuracy: 1.0)
        XCTAssertEqual(dst[2], 255, accuracy: 1.0)
    }

    func testPILResizeConstantImageExact() {
        let w = 40, h = 30
        let src = [Float](repeating: 137, count: w * h * 3)
        let up = PILResize.resize(src, width: w, height: h, toWidth: 80, toHeight: 60)
        XCTAssertTrue(up.allSatisfy { $0 == 137 })
        let down = PILResize.resize(src, width: w, height: h, toWidth: 20, toHeight: 15)
        XCTAssertTrue(down.allSatisfy { $0 == 137 })
    }

    func testFloorDividePreservesInt32DType() {
        let o = MLXArray([0, 1, 5, 6, 7, 11].map(Int32.init))
        let rows = MLX.floorDivide(o.asType(.int32), Int32(6))
        XCTAssertEqual(rows.dtype, .int32)
        XCTAssertEqual(rows.asArray(Int32.self), [0, 0, 0, 1, 1, 1])
    }

    func testQuantizedKVCacheAppendAndRollback() {
        for bits in [8, 4] {
            let cache = KVCache(bits: bits)
            let k0 = MLX.ones([1, 2, 100, 128], dtype: .bfloat16)
            let v0 = MLX.ones([1, 2, 100, 128], dtype: .bfloat16)
            let (qk0, qv0) = cache.updateQuantized(keys: k0, values: v0)
            XCTAssertEqual(qk0.weight.dim(2), 100)
            XCTAssertEqual(qv0.weight.dim(2), 100)
            XCTAssertEqual(cache.offset, 100)

            let k1 = MLX.ones([1, 2, 1, 128], dtype: .bfloat16) * 2
            let v1 = MLX.ones([1, 2, 1, 128], dtype: .bfloat16) * 2
            let (qk1, _) = cache.updateQuantized(keys: k1, values: v1)
            XCTAssertEqual(qk1.weight.dim(2), 101)
            XCTAssertEqual(cache.offset, 101)

            cache.rollback(to: 50)
            XCTAssertEqual(cache.offset, 50)
            cache.reset()
            XCTAssertEqual(cache.offset, 0)
        }
    }

    func testSwitchGLUSortedNoLHSMatchesUnsorted() {
        MLXRandom.seed(7)
        let n = 64, k = 6, e = 8, d = 128, inter = 64
        let x = MLXRandom.normal([n, d], dtype: .bfloat16)
        let w = MLXRandom.normal([e, inter, d], dtype: .bfloat16)
        let (wq, sc, bi) = MLX.quantized(w, groupSize: 64, bits: 8, mode: .affine)
        let idx = MLXRandom.randInt(0..<e, [n, k]).asType(.uint32)

        // Unsorted reference
        let xaRef = x.expandedDimensions(axis: 1)
        let lhsRef = MLX.broadcast(MLX.arange(0, n, dtype: .uint32)[0..., .newAxis], to: [n, k])
        let outRef = MLX.gatherQuantizedMM(
            xaRef, wq, scales: sc, biases: bi,
            lhsIndices: lhsRef, rhsIndices: idx,
            transpose: true, groupSize: 64, bits: 8, mode: .affine, sortedIndices: false
        )

        // Sorted fast path (lhsIndices = nil, 1-D rhsIndices)
        let flat = idx.reshaped(n * k)
        let order = MLX.argSort(flat)
        let sortedRhs = MLX.take(flat, order)
        let rows = MLX.floorDivide(order.asType(.int32), Int32(k)).reshaped(n * k)
        let xaSorted = MLX.take(x, rows, axis: 0).expandedDimensions(axis: 1)
        let outSorted = MLX.gatherQuantizedMM(
            xaSorted, wq, scales: sc, biases: bi,
            lhsIndices: nil, rhsIndices: sortedRhs,
            transpose: true, groupSize: 64, bits: 8, mode: .affine, sortedIndices: true
        )
        let restored = MLX.take(outSorted.reshaped(n * k, inter), MLX.argSort(order), axis: 0).reshaped(n, k, inter)
        let ref3d = outRef.reshaped(n, k, inter)
        MLX.eval(ref3d, restored)
        let maxDiff = MLX.max(MLX.abs(ref3d.asType(.float32) - restored.asType(.float32))).item(Float.self)
        let refStd = MLX.std(ref3d.asType(.float32)).item(Float.self)
        XCTAssertLessThan(maxDiff / max(refStd, 1e-5), 0.05, "maxDiff=\(maxDiff) refStd=\(refStd)")
    }
}
