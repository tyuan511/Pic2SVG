// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "Pic2SVG",
    platforms: [
        .macOS("15.0")
    ],
    products: [
        .library(name: "Pic2SVGKit", targets: ["Pic2SVGKit"]),
        .executable(name: "pic2svg", targets: ["Pic2SVGCLI"]),
        .executable(name: "Pic2SVGApp", targets: ["Pic2SVGApp"]),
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
            name: "Pic2SVGKit",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .executableTarget(
            name: "Pic2SVGCLI",
            dependencies: ["Pic2SVGKit"]
        ),
        .executableTarget(
            name: "Pic2SVGApp",
            dependencies: ["Pic2SVGKit"]
        ),
        .executableTarget(
            name: "MMBench",
            dependencies: [.product(name: "MLX", package: "mlx-swift"), .product(name: "MLXFast", package: "mlx-swift"), .product(name: "MLXRandom", package: "mlx-swift")]
        ),
        .executableTarget(
            name: "Pic2SVGCheck",
            dependencies: ["Pic2SVGKit"]
        ),
        .testTarget(
            name: "Pic2SVGKitTests",
            dependencies: ["Pic2SVGKit"]
        ),
    ]
)
