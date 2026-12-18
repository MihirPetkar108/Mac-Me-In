import SwiftUI

struct FaceIDIndicator: View {

    static let blueTint = Color(red: 0.30, green: 0.57, blue: 1.0)

    let size: CGFloat
    var tint: Color = FaceIDIndicator.blueTint
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var scale: CGFloat = 0.98
    @State private var opacity: Double = 0.65

    var body: some View {
        Image(systemName: "faceid")
            .font(.system(size: size, weight: .regular))
        .frame(width: size, height: size)
        .foregroundStyle(tint)
        .scaleEffect(scale, anchor: .center)
        .opacity(opacity)
        .onAppear {
            guard !reduceMotion else {
                scale = 1
                opacity = 1
                return
            }
            withAnimation(.easeInOut(duration: 0.7).repeatForever(autoreverses: true)) {
                scale = 1.02
                opacity = 1.0
            }
        }
        .accessibilityLabel("Face ID scanning")
    }
}
