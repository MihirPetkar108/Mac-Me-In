import SwiftUI

struct FaceIDIndicator: View {

    let size: CGFloat

    @State private var scale: CGFloat = 0.98
    @State private var opacity: Double = 0.65
    @State private var eyeOpenScale: CGFloat = 1

    private let blue = Color(red: 0.30, green: 0.57, blue: 1.0)

    var body: some View {
        ZStack {
            Image(systemName: "faceid")
                .font(.system(size: size, weight: .regular))
                .frame(width: size, height: size)
                .foregroundStyle(blue)

            GeometryReader { geometry in
                let iconWidth = geometry.size.width
                let eyeCenters: [CGFloat] = [0.305, 0.695]
                let eyeY = geometry.size.height * 0.39

                ForEach(eyeCenters.indices, id: \.self) { index in
                    let centerX = iconWidth * eyeCenters[index]

                    // Cover the static SF Symbol eyes, then redraw them with
                    // an animated height to create a brief blink.
                    Capsule()
                        .fill(.black)
                        .frame(width: size * 0.12, height: size * 0.19)
                        .position(x: centerX, y: eyeY)

                    Capsule()
                        .fill(blue)
                        .frame(
                            width: size * 0.078,
                            height: size * 0.15 * eyeOpenScale
                        )
                        .position(x: centerX, y: eyeY)
                }
            }
        }
        .frame(width: size, height: size)
        .scaleEffect(scale, anchor: .center)
        .opacity(opacity)
        .onAppear {
            withAnimation(.easeInOut(duration: 0.7).repeatForever(autoreverses: true)) {
                scale = 1.02
                opacity = 1.0
            }
        }
        .task {
            while !Task.isCancelled {
                do {
                    try await Task.sleep(nanoseconds: 2_800_000_000)
                } catch {
                    break
                }
                guard !Task.isCancelled else { break }

                withAnimation(.easeInOut(duration: 0.14)) {
                    eyeOpenScale = 0
                }

                do {
                    try await Task.sleep(nanoseconds: 140_000_000)
                } catch {
                    break
                }
                withAnimation(.easeInOut(duration: 0.16)) {
                    eyeOpenScale = 1
                }
            }
        }
        .accessibilityLabel("Face ID scanning")
    }
}
