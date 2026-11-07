import SwiftUI

struct ContentView: View {

    @ObservedObject var viewModel: RecognitionViewModel
    let onGreetingFinished: () -> Void
    @State private var isHidingVerifiedContent = false

    var body: some View {

        GeometryReader { geometry in

            let width = geometry.size.width
            let height = geometry.size.height
            let indicatorSize = min(width * 0.56, height * 0.56)

            ZStack {

                // Black notch background
                Color(.sRGB, red: 0, green: 0, blue: 0, opacity: 1)

                VStack(spacing: 10) {
                    if let username = viewModel.verifiedUsername {
                        VerifiedFaceIDIndicator(size: min(indicatorSize, 66)) {
                            hideVerifiedContentThenClose()
                        }
                            .id(username)
                            .transition(.opacity.combined(with: .scale(scale: 0.92)))

                        Text("Welcome, \(username)!")
                            .font(.system(size: 18, weight: .medium, design: .rounded))
                            .foregroundStyle(.white)
                            .transition(.opacity.combined(with: .move(edge: .bottom)))
                    } else {
                        FaceIDIndicator(size: indicatorSize)
                            .transition(.identity)

                        Text(viewModel.status)
                            .font(.system(size: 13, weight: .medium, design: .rounded))
                            .foregroundStyle(viewModel.errorMessage == nil ? .white.opacity(0.82) : .red.opacity(0.92))
                            .lineLimit(2)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 18)
                            .transition(.opacity)

                        if let errorMessage = viewModel.errorMessage {
                            Text(errorMessage)
                                .font(.system(size: 10, weight: .regular, design: .rounded))
                                .foregroundStyle(.white.opacity(0.68))
                                .lineLimit(3)
                                .multilineTextAlignment(.center)
                                .padding(.horizontal, 22)
                        }
                    }
                }
                .offset(y: height * 0.05)
                .animation(.easeInOut(duration: 0.25), value: viewModel.verifiedUsername)
                .opacity(isHidingVerifiedContent ? 0 : 1)
                .scaleEffect(isHidingVerifiedContent ? 0.94 : 1)
            }
            .clipShape(NotchShape())
        }
    }

    private func hideVerifiedContentThenClose() {
        withAnimation(.easeInOut(duration: 0.16)) {
            isHidingVerifiedContent = true
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.16) {
            onGreetingFinished()
        }
    }
}
