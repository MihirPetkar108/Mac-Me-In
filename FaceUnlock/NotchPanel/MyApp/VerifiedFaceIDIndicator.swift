import SwiftUI

struct VerifiedFaceIDIndicator: View {

    let size: CGFloat
    let onAnimationComplete: () -> Void

    @State private var orbitAngleX = 0.0
    @State private var orbitAngleY = 0.0
    @State private var orbitAngleDiagonal = 0.0
    @State private var showsSuccess = false
    @State private var successRingProgress: CGFloat = 0
    @State private var checkmarkProgress: CGFloat = 0
    @State private var ringsReveal = 0.0

    private let ringColor = Color(red: 0.30, green: 0.57, blue: 1.0)
    private let checkmarkColor = Color(red: 0.20, green: 0.88, blue: 0.48)

    var body: some View {
        ZStack {
            if showsSuccess {
                ZStack {
                    Circle()
                        .trim(from: 0, to: successRingProgress)
                        .stroke(
                            checkmarkColor,
                            style: StrokeStyle(lineWidth: 4, lineCap: .round)
                        )
                        .rotationEffect(.degrees(-90))

                    CheckmarkShape()
                        .trim(from: 0, to: checkmarkProgress)
                        .stroke(
                            checkmarkColor,
                            style: StrokeStyle(
                                lineWidth: max(4, size * 0.095),
                                lineCap: .round,
                                lineJoin: .round
                            )
                        )
                        .frame(width: size * 0.62, height: size * 0.62)
                }
                .transition(.opacity.combined(with: .scale(scale: 0.9)))
            } else {
                orbitingRings
                    .transition(.opacity)
            }
        }
        .frame(width: size, height: size)
        .onAppear {
            withAnimation(.easeOut(duration: 0.24)) {
                ringsReveal = 1
            }
            withAnimation(.linear(duration: 0.53).repeatForever(autoreverses: false)) {
                orbitAngleX = 360
            }
            withAnimation(.linear(duration: 0.53).repeatForever(autoreverses: false)) {
                orbitAngleY = -360
            }
            withAnimation(.linear(duration: 0.53).repeatForever(autoreverses: false)) {
                orbitAngleDiagonal = 360
            }

            DispatchQueue.main.asyncAfter(deadline: .now() + 0.53) {
                withAnimation(.easeOut(duration: 0.22)) {
                    showsSuccess = true
                    successRingProgress = 1
                }

                DispatchQueue.main.asyncAfter(deadline: .now() + 0.22) {
                    withAnimation(.easeInOut(duration: 0.48)) {
                        checkmarkProgress = 1
                    }
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.50) {
                        onAnimationComplete()
                    }
                }
            }
        }
    }

    private var orbitingRings: some View {
        ZStack {
            orbitRing(angle: orbitAngleX, axis: (x: 1, y: 0, z: 0), opacity: 0.95)
            orbitRing(angle: orbitAngleY, axis: (x: 0, y: 1, z: 0), opacity: 0.78)
            orbitRing(angle: orbitAngleDiagonal, axis: (x: 1, y: 1, z: 0), opacity: 0.62)
        }
    }

    private func orbitRing(
        angle: Double,
        axis: (x: CGFloat, y: CGFloat, z: CGFloat),
        opacity: Double
    ) -> some View {
        Circle()
            .stroke(
                AngularGradient(
                    colors: [ringColor.opacity(0.25), ringColor, .white.opacity(0.9), ringColor],
                    center: .center
                ),
                style: StrokeStyle(lineWidth: 3, lineCap: .round)
            )
            .frame(width: size, height: size)
            .rotation3DEffect(
                .degrees(angle),
                axis: axis,
                perspective: 0.55
            )
            .opacity(opacity * ringsReveal)
    }
}

private struct CheckmarkShape: Shape {

    func path(in rect: CGRect) -> Path {
        var path = Path()
        path.move(to: CGPoint(x: rect.width * 0.12, y: rect.height * 0.52))
        path.addLine(to: CGPoint(x: rect.width * 0.40, y: rect.height * 0.78))
        path.addLine(to: CGPoint(x: rect.width * 0.88, y: rect.height * 0.20))
        return path
    }
}
