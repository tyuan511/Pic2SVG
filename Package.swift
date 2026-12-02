// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "TraceOn",
    platforms: [
        .macOS("15.0")
    ],
    products: [
        .library(name: "TraceOnKit", targets: ["TraceOnKit"]),
        .executable(name: "svgtrace", targets: ["TraceOnCLI"]),
        .executable(name: "TraceOnApp", targets: ["TraceOnApp"]),
    ],
    dependencies: [
        // MLX Swift (Metal inference)
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.33.0"),
        // Hugging Face tokenizers (tokenizer.json)
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
        // Pin: latest swift-collections uses experimental BorrowingSequence not enabled in this toolchain
        .package(url: "https://github.com/apple/swift-collections.git", exact: "1.2.1"),
    ],
    targets: [
        .target(
            name: "TraceOnKit",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .executableTarget(
            name: "TraceOnCLI",
            dependencies: ["TraceOnKit"]
        ),
        .executableTarget(
            name: "TraceOnApp",
            dependencies: ["TraceOnKit"]
        ),
        .executableTarget(
            name: "MMBench",
            dependencies: [.product(name: "MLX", package: "mlx-swift"), .product(name: "MLXFast", package: "mlx-swift"), .product(name: "MLXRandom", package: "mlx-swift")]
        ),
        .executableTarget(
            name: "TraceOnCheck",
            dependencies: ["TraceOnKit"]
        ),
    ]
)
