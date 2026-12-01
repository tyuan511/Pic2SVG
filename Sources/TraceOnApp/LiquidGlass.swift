// LiquidGlass.swift — native Liquid Glass (macOS 26+) with a material fallback
// for older systems, plus the animated backdrop and streaming effects used
// throughout the app.

import SwiftUI

// MARK: - Glass kinds

enum GlassKind {
    case regular
    case clear
    case tinted(Color)
}

/// Rounded "card" shape shared by the glass surfaces.
struct CardShape: Shape {
    var radius: CGFloat = 22
    func path(in rect: CGRect) -> Path {
        Path(roundedRect: rect, cornerRadius: radius, style: .continuous)
    }
}

extension View {
    /// Liquid Glass surface behind the view (macOS 26+); ultra-thin material otherwise.
    @ViewBuilder
    func liquidGlass(_ kind: GlassKind = .regular, in shape: some Shape = CardShape()) -> some View {
        if #available(macOS 26.0, *) {
            switch kind {
            case .regular:
                self.glassEffect(.regular.interactive(), in: shape)
            case .clear:
                self.glassEffect(.clear.interactive(), in: shape)
            case .tinted(let color):
                self.glassEffect(.regular.tint(color).interactive(), in: shape)
            }
        } else {
            self.background(.ultraThinMaterial, in: shape)
        }
    }

    /// Capsule glass pill (status chips, counters).
    func glassPill(_ kind: GlassKind = .regular) -> some View {
        liquidGlass(kind, in: .capsule)
    }

    /// Native glass buttons on macOS 26+, bordered on earlier systems.
    @ViewBuilder
    func glassButtonStyle(prominent: Bool = false) -> some View {
        if #available(macOS 26.0, *) {
            if prominent {
                self.buttonStyle(GlassProminentButtonStyle())
            } else {
                self.buttonStyle(GlassButtonStyle())
            }
        } else if prominent {
            self.buttonStyle(BorderedProminentButtonStyle())
        } else {
            self.buttonStyle(BorderedButtonStyle())
        }
    }

    /// Groups several glass elements into one blended island.
    @ViewBuilder
    func glassUnion(id: String, namespace: Namespace.ID) -> some View {
        if #available(macOS 26.0, *) {
            self.glassEffectUnion(id: id, namespace: namespace)
        } else {
            self
        }
    }

    @ViewBuilder
    func glassElement(id: String, namespace: Namespace.ID) -> some View {
        if #available(macOS 26.0, *) {
            self.glassEffectID(id, in: namespace)
        } else {
            self
        }
    }

    @ViewBuilder
    func materializeTransition() -> some View {
        if #available(macOS 26.0, *) {
            self.glassEffectTransition(.materialize)
        } else {
            self
        }
    }
}

// MARK: - Animated aurora backdrop

/// Slow-moving mesh gradient the glass surfaces can refract.
struct AuroraBackground: View {
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 24.0)) { context in
            let t = context.date.timeIntervalSinceReferenceDate
            MeshGradient(
                width: 3, height: 3,
                points: points(at: t),
                colors: colors
            )
            .ignoresSafeArea()
        }
        .background(base)
        .overlay {
            // Soft top vignette so the toolbar area stays legible.
            LinearGradient(colors: [.black.opacity(0.18), .clear], startPoint: .top, endPoint: .center)
                .ignoresSafeArea()
                .blendMode(.multiply)
        }
    }

    private var base: Color {
        scheme == .dark ? Color(red: 0.05, green: 0.07, blue: 0.13) : Color(red: 0.93, green: 0.95, blue: 0.99)
    }

    private var colors: [Color] {
        scheme == .dark
            ? [Color(red: 0.10, green: 0.16, blue: 0.36), Color(red: 0.30, green: 0.18, blue: 0.52), Color(red: 0.06, green: 0.28, blue: 0.34),
               Color(red: 0.24, green: 0.14, blue: 0.40), Color(red: 0.08, green: 0.20, blue: 0.30), Color(red: 0.40, green: 0.22, blue: 0.46),
               Color(red: 0.05, green: 0.12, blue: 0.24), Color(red: 0.16, green: 0.30, blue: 0.50), Color(red: 0.12, green: 0.10, blue: 0.28)]
            : [Color(red: 0.80, green: 0.88, blue: 1.00), Color(red: 0.92, green: 0.84, blue: 1.00), Color(red: 0.80, green: 0.94, blue: 0.96),
               Color(red: 0.96, green: 0.88, blue: 0.98), Color(red: 0.86, green: 0.90, blue: 0.98), Color(red: 0.92, green: 0.82, blue: 0.96),
               Color(red: 0.84, green: 0.90, blue: 0.96), Color(red: 0.90, green: 0.86, blue: 1.00), Color(red: 0.86, green: 0.92, blue: 0.94)]
    }

    private func points(at t: TimeInterval) -> [SIMD2<Float>] {
        func p(_ x: Float, _ y: Float, _ phase: Float, _ ax: Float = 0.08, _ ay: Float = 0.08) -> SIMD2<Float> {
            let s = Float(t) * 0.11
            return SIMD2(x + ax * sin(s + phase), y + ay * cos(s * 0.8 + phase * 1.3))
        }
        return [SIMD2(0, 0), p(0.5, 0, 0.3), SIMD2(1, 0),
                p(0, 0.5, 1.7, 0.06, 0.10), p(0.5, 0.5, 3.1, 0.14, 0.14), p(1, 0.5, 4.2, 0.06, 0.10),
                SIMD2(0, 1), p(0.5, 1, 2.2), SIMD2(1, 1)]
    }
}

// MARK: - Streaming effects

/// Highlight that sweeps across the view while the GPU is working.
struct Shimmer: View {
    var active: Bool
    var body: some View {
        if active {
            TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { context in
                let t = context.date.timeIntervalSinceReferenceDate
                let phase = CGFloat((t.truncatingRemainder(dividingBy: 1.8)) / 1.8)
                LinearGradient(colors: [.white.opacity(0), .white.opacity(0.35), .white.opacity(0)],
                               startPoint: .leading, endPoint: .trailing)
                    .frame(width: 140)
                    .offset(x: -140 + phase * 900)
                    .blendMode(.screen)
            }
            .allowsHitTesting(false)
        }
    }
}

/// Rotating conic glow drawn around the preview while tokens stream in.
struct StreamingGlow: View {
    var active: Bool
    @State private var on = false

    var body: some View {
        RoundedRectangle(cornerRadius: 22, style: .continuous)
            .strokeBorder(
                AngularGradient(colors: [.cyan, .indigo, .pink, .purple, .cyan],
                                center: .center, angle: .degrees(on ? 360 : 0)),
                lineWidth: 2.5
            )
            .opacity(active ? 0.9 : 0)
            .animation(.linear(duration: 6).repeatForever(autoreverses: false), value: on)
            .onAppear { on = true }
            .allowsHitTesting(false)
    }
}

/// Thin liquid progress bar (determinate or indeterminate).
struct LiquidProgress: View {
    var value: Double?          // nil = indeterminate
    var active: Bool

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            ZStack(alignment: .leading) {
                Capsule().fill(.primary.opacity(0.08))
                if let value {
                    Capsule()
                        .fill(LinearGradient(colors: [.cyan, .indigo, .purple], startPoint: .leading, endPoint: .trailing))
                        .frame(width: max(0, w * value))
                        .animation(.spring(duration: 0.5), value: value)
                } else if active {
                    TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { context in
                        let t = context.date.timeIntervalSinceReferenceDate
                        let phase = CGFloat((t.truncatingRemainder(dividingBy: 1.4)) / 1.4)
                        Capsule()
                            .fill(LinearGradient(colors: [.cyan, .indigo, .purple], startPoint: .leading, endPoint: .trailing))
                            .frame(width: 90)
                            .offset(x: -90 + phase * (w + 180))
                            .mask(Capsule())
                    }
                }
            }
            .frame(height: 3)
            .clipShape(Capsule())
        }
        .frame(height: 3)
    }
}
