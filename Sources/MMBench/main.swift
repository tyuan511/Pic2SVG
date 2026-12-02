import Foundation
import MLX
import MLXFast
import MLXRandom
func now() -> Double { CFAbsoluteTimeGetCurrent() }
func bench(_ name: String, iters: Int = 8, _ f: () -> [MLXArray]) {
    _ = f(); let t = now()
    for _ in 0..<iters { let r = f(); MLX.eval(r) }
    print(name.padding(toLength: 50, withPad: " ", startingAt: 0) + String(format: "%.1f ms/call", (now() - t) / Double(iters) * 1000))
}
let a = MLXRandom.normal([1, 12, 1024, 16384]).asType(.bfloat16)
let b = MLXRandom.normal([1, 12, 1024, 16384]).asType(.bfloat16)
let h = MLXRandom.normal([12, 16384, 128, 1]).asType(.bfloat16)
let w = MLXRandom.normal([12, 16384, 1, 128]).asType(.bfloat16)
MLX.eval(a, b, h, w)
print("dense add 400MB+400MB→400MB (1.2GB traffic; ~12ms at 100GB/s):")
bench("  a + b") { [a + b] }
print("broadcast add → (12,1024,128,128) 400MB write:")
bench("  h[chunk] + w[chunk] (12,1024,128,1)+(12,1024,1,128)") { [h[0..., 0..<1024] + w[0..., 0..<1024]] }
bench("  broadcast_to both then add") { [MLX.broadcast(h[0..., 0..<1024], to: [12, 1024, 128, 128]) + MLX.broadcast(w[0..., 0..<1024], to: [12, 1024, 128, 128])] }
bench("  expandedDimensions + add") { [h[0..., 0..<1024].expandedDimensions(axis: 3) + w[0..., 0..<1024].expandedDimensions(axis: 2)] }
// does compile help?
let compiled = MLX.compile { (x: MLXArray, y: MLXArray) -> MLXArray in x + y }
bench("  compiled broadcast add") { [compiled(h[0..., 0..<1024], w[0..., 0..<1024])] }
// copy bandwidth reference
bench("  astype bf16→bf16 copy of 400MB (800MB traffic)") { [a.asType(.bfloat16)] }
bench("  reshaped(1,12,1024,16384) of contiguous") { [(h[0..., 0..<1024] + w[0..., 0..<1024]).reshaped(1, 12, 1024, 16384)] }
