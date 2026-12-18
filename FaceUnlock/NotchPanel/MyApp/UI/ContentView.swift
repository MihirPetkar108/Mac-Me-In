import Combine
import Foundation
import OSLog
import SwiftUI

/// Minimal content for the collapsed, physical-notch-sized window. Keeping
/// text out of this view prevents status labels from being clipped at idle.
struct CompactNotchView: View {
    var body: some View {
        GeometryReader { geometry in
            ZStack(alignment: .center) {
                Color.black
            }
            .frame(width: geometry.size.width, height: geometry.size.height)
            .clipShape(NotchShape())
        }
        .background(Color.clear)
    }
}
struct LockScreenNotchView: View {
    static let indicatorSize: CGFloat = 136
    static let preferredSize = CGSize(width: 244, height: 224)
    @ObservedObject var viewModel: RecognitionViewModel
    @AppStorage(AppSettings.showAnimation) private var showAnimation = true
    @AppStorage(AppSettings.animationStyle) private var animationStyle = UnlockAnimationStyle.original.rawValue
    let previewStyle: UnlockAnimationStyle?
    let onHover: (Bool) -> Void

    init(
        viewModel: RecognitionViewModel,
        previewStyle: UnlockAnimationStyle? = nil,
        onHover: @escaping (Bool) -> Void = { _ in }
    ) {
        self.viewModel = viewModel
        self.previewStyle = previewStyle
        self.onHover = onHover
    }

    private var displayedAnimationStyle: UnlockAnimationStyle {
        previewStyle ?? UnlockAnimationStyle(rawValue: animationStyle) ?? .original
    }

    var body: some View {
        GeometryReader { geometry in
            ZStack {
                if showAnimation {
                    switch displayedAnimationStyle {
                    case .original:
                        ZStack {
                            Color.black
                            RecognitionAnimationView(
                                size: min(Self.indicatorSize, geometry.size.height * 0.76),
                                viewModel: viewModel
                            )
                            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
                        }
                    case .minimal:
                        ZStack {
                            Color.black
                            MinimalUnlockAnimationView(viewModel: viewModel)
                                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
                        }
                    }
                }
            }
            .frame(width: geometry.size.width, height: geometry.size.height)
            .clipShape(NotchShape(
                bottomCornerRadius: displayedAnimationStyle == .minimal ? 18 : nil,
                topFlare: displayedAnimationStyle == .minimal
                    ? CGSize(width: 7, height: 10)
                    : nil
            ))
        }
        .background(Color.clear)
        .accessibilityLabel("Mac Me In face recognition")
        .onHover(perform: onHover)
        .onChange(of: showAnimation) { _, isShown in
            if !isShown && (previewStyle != nil || viewModel.state == .success) {
                viewModel.unlockAnimationCompleted()
            }
        }
    }
}

private struct RecognitionAnimationView: View {
    private static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "Mac-Me-In", category: "RecognitionAnimationView")
    private enum Phase: Equatable {
        case idle
        case matchedFace
        case timedOut
        case success
        case failure
        case contracting
    }

    let size: CGFloat
    @ObservedObject var viewModel: RecognitionViewModel
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @AppStorage(AppSettings.showGreeting) private var showGreeting = true

    @State private var faceOpacity = 1.0
    @State private var ringsAreVisible = false
    @State private var successIsVisible = false
    @State private var circleProgress: CGFloat = 0
    @State private var tickProgress: CGFloat = 0
    @State private var successOpacity = 1.0
    @State private var faceShakeOffset: CGFloat = 0
    @State private var scanOrbRunID = 0
    @State private var scanOrbStartedAt: Date?

    private var phase: Phase {
        switch viewModel.state {
        case .faceDetected, .faceConfirmed, .authorizing, .authenticating, .unlocking:
            return .matchedFace
        case .success, .unlocked:
            return .success
        case .timeout:
            return .timedOut
        case .failure, .unlockUnavailable, .permissionUnavailable, .retry:
            return .failure
        case .notchContracting:
            return .contracting
        default:
            return .idle
        }
    }

    var body: some View {
        ZStack {
            FaceIDIndicator(size: size)
                .opacity(faceOpacity)
                .scaleEffect(faceOpacity == 0 ? 0.90 : 1)
                .offset(x: faceShakeOffset)

            if ringsAreVisible {
                FaceScanOrbView(size: size, reduceMotion: reduceMotion)
                    .id(scanOrbRunID)
                    .transition(.opacity)
            }

            if successIsVisible {
                VStack(spacing: 10) {
                    ZStack {
                        Circle()
                            .trim(from: 0, to: circleProgress)
                            .stroke(
                                Color.green,
                                style: StrokeStyle(lineWidth: max(3, size * 0.045), lineCap: .round)
                            )
                            .rotationEffect(.degrees(-90))

                        CheckmarkShape()
                            .trim(from: 0, to: tickProgress)
                            .stroke(
                                Color.green,
                                style: StrokeStyle(lineWidth: max(4, size * 0.065), lineCap: .round, lineJoin: .round)
                            )
                    }
                    .frame(width: size * 0.78, height: size * 0.78)
                    if showGreeting, let username = viewModel.recognizedUsername {
                        Text("Welcome, \(username)")
                            .font(.system(size: 19, weight: .semibold, design: .rounded))
                            .foregroundStyle(.white)
                            .padding(.top, 12)
                            .lineLimit(1)
                    }
                }
                .opacity(successOpacity)
                .scaleEffect(successOpacity == 0 ? 0.92 : 1)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
        .accessibilityLabel("Mac Me In Face ID")
        .onChange(of: viewModel.state) { _, state in
            Self.logger.info("[\(self.viewModel.authenticationAttemptID, privacy: .public)] RecognitionAnimationView received state: \(String(describing: state), privacy: .public), phase: \(String(describing: self.phase), privacy: .public)")
        }
        .onChange(of: viewModel.passwordSubmissionStartedAt) { _, startedAt in
            guard startedAt != nil else {
                scanOrbStartedAt = nil
                return
            }
            scanOrbStartedAt = Date()
            scanOrbRunID &+= 1
            withAnimation(.easeInOut(duration: reduceMotion ? 0.18 : 0.50)) {
                ringsAreVisible = true
            }
        }
        .task(id: phase) {
            switch phase {
            case .idle:
                faceOpacity = 1
                ringsAreVisible = false
                successIsVisible = false
                circleProgress = 0
                tickProgress = 0
                successOpacity = 1

            case .matchedFace:
                successIsVisible = false
                circleProgress = 0
                tickProgress = 0
                successOpacity = 1
                withAnimation(.easeInOut(duration: reduceMotion ? 0.18 : 0.50)) {
                    faceOpacity = 0
                    ringsAreVisible = true
                }

            case .success:
                Self.logger.info("[\(self.viewModel.authenticationAttemptID, privacy: .public)] RecognitionAnimationView phase: success; rotating orb stopped")
                faceOpacity = 0
                if viewModel.passwordSubmissionStartedAt != nil {
                    ringsAreVisible = true
                }
                try? await Task.sleep(nanoseconds: reduceMotion ? 240_000_000 : 300_000_000)
                guard !Task.isCancelled else { return }
                await waitForPasswordSubmissionOrb(since: scanOrbStartedAt ?? viewModel.passwordSubmissionStartedAt)
                guard !Task.isCancelled else { return }
                withAnimation(.easeOut(duration: reduceMotion ? 0.16 : 0.28)) {
                    ringsAreVisible = false
                }
                try? await Task.sleep(nanoseconds: reduceMotion ? 160_000_000 : 280_000_000)
                guard !Task.isCancelled else { return }

                successIsVisible = true
                Self.logger.info("[\(self.viewModel.authenticationAttemptID, privacy: .public)] Green checkmark displayed")
                circleProgress = 0
                tickProgress = 0
                successOpacity = 1

                withAnimation(.easeInOut(duration: reduceMotion ? 0.20 : 0.38)) {
                    circleProgress = 1
                }
                try? await Task.sleep(nanoseconds: reduceMotion ? 200_000_000 : 380_000_000)
                guard !Task.isCancelled else { return }

                withAnimation(.easeOut(duration: reduceMotion ? 0.08 : 0.18)) {
                    tickProgress = 1
                }
                try? await Task.sleep(nanoseconds: reduceMotion ? 260_000_000 : 700_000_000)
                guard !Task.isCancelled else { return }

                withAnimation(.easeInOut(duration: reduceMotion ? 0.16 : 0.24)) {
                    successOpacity = 0
                }
                try? await Task.sleep(nanoseconds: reduceMotion ? 160_000_000 : 240_000_000)
                guard !Task.isCancelled else { return }
                viewModel.unlockAnimationCompleted()

            case .failure:
                faceOpacity = 1
                ringsAreVisible = false
                successIsVisible = false
                successOpacity = 1
                circleProgress = 0
                tickProgress = 0

            case .timedOut:
                faceOpacity = 0.24
                ringsAreVisible = false
                successIsVisible = false
                successOpacity = 1
                circleProgress = 0
                tickProgress = 0

            case .contracting:
                withAnimation(.easeOut(duration: reduceMotion ? 0.10 : 0.16)) {
                    faceOpacity = 0
                    ringsAreVisible = false
                    successOpacity = 0
                }
                successIsVisible = false
            }
        }
        .task(id: viewModel.faceFeedbackID) {
            guard viewModel.faceFeedbackID > 0, phase == .idle else { return }
            let amplitude: CGFloat = reduceMotion ? 2 : 6
            let offsets: [CGFloat] = [-amplitude, amplitude, -amplitude * 0.55, amplitude * 0.55, 0]
            for offset in offsets {
                withAnimation(.easeInOut(duration: reduceMotion ? 0.045 : 0.065)) {
                    faceShakeOffset = offset
                }
                try? await Task.sleep(nanoseconds: reduceMotion ? 45_000_000 : 65_000_000)
                guard !Task.isCancelled else { return }
            }
        }
    }
}

private struct MinimalUnlockAnimationView: View {
    private enum Phase: Equatable {
        case idle
        case scanning
        case processing
        case success
        case failure
        case contracting
    }

    @ObservedObject var viewModel: RecognitionViewModel
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var isPresented = false
    @State private var isUnlocked = false
    @State private var shakeOffset: CGFloat = 0
    @State private var isSubmissionOrbVisible = false
    @State private var scanOrbRunID = 0
    @State private var scanOrbStartedAt: Date?

    private var phase: Phase {
        switch viewModel.state {
        case .idle:
            return .idle
        case .locked, .wakeDetected, .cameraInitializing, .scanning, .verifying:
            return .scanning
        case .faceDetected, .faceConfirmed, .authorizing, .authenticating, .unlocking:
            return .processing
        case .success, .unlocked:
            return .success
        case .failure, .timeout, .retry, .permissionUnavailable, .unlockUnavailable:
            return .failure
        case .notchContracting:
            return .contracting
        }
    }

    var body: some View {
        HStack(spacing: 0) {
            Image(systemName: isUnlocked ? "lock.open.fill" : "lock.fill")
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(.white)
                .contentTransition(.symbolEffect(.replace))

            Spacer(minLength: 0)

            statusIndicator
        }
        .padding(.horizontal, 16)
        .frame(maxWidth: .infinity, alignment: .center)
        .offset(x: shakeOffset)
        .scaleEffect(isPresented ? 1 : 0.92)
        .opacity(isPresented ? 1 : 0)
        .accessibilityLabel("Minimal Face ID unlock animation")
        .animation(.easeInOut(duration: reduceMotion ? 0.12 : 0.22), value: phase)
        .task(id: phase) {
            switch phase {
            case .idle:
                isUnlocked = false
                withAnimation(.easeOut(duration: reduceMotion ? 0.08 : 0.16)) {
                    isPresented = false
                }

            case .scanning:
                isUnlocked = false
                shakeOffset = 0
                withAnimation(.spring(response: reduceMotion ? 0.18 : 0.42, dampingFraction: 0.78)) {
                    isPresented = true
                }

            case .processing:
                withAnimation(.spring(response: reduceMotion ? 0.18 : 0.36, dampingFraction: 0.78)) {
                    isPresented = true
                    isUnlocked = true
                }

            case .success:
                withAnimation(.spring(response: reduceMotion ? 0.18 : 0.36, dampingFraction: 0.76)) {
                    isPresented = true
                    isUnlocked = true
                }
                try? await Task.sleep(nanoseconds: reduceMotion ? 420_000_000 : 650_000_000)
                guard !Task.isCancelled else { return }
                await waitForPasswordSubmissionOrb(since: scanOrbStartedAt ?? viewModel.passwordSubmissionStartedAt)
                guard !Task.isCancelled else { return }
                withAnimation(.easeInOut(duration: reduceMotion ? 0.12 : 0.22)) {
                    isPresented = false
                }
                try? await Task.sleep(nanoseconds: reduceMotion ? 120_000_000 : 220_000_000)
                guard !Task.isCancelled else { return }
                viewModel.unlockAnimationCompleted()

            case .failure:
                isUnlocked = false
                shakeOffset = 0
                withAnimation(.spring(response: reduceMotion ? 0.18 : 0.32, dampingFraction: 0.72)) {
                    isPresented = true
                }
                let amplitude: CGFloat = reduceMotion ? 2 : 6
                for offset in [-amplitude, amplitude, -amplitude * 0.55, amplitude * 0.55, 0] {
                    guard !Task.isCancelled else { return }
                    withAnimation(.easeInOut(duration: reduceMotion ? 0.04 : 0.035)) {
                        shakeOffset = offset
                    }
                    try? await Task.sleep(nanoseconds: reduceMotion ? 40_000_000 : 35_000_000)
                }

            case .contracting:
                withAnimation(.easeInOut(duration: reduceMotion ? 0.10 : 0.18)) {
                    isPresented = false
                }
            }
        }
        .task(id: viewModel.faceFeedbackID) {
            guard viewModel.faceFeedbackID > 0, phase == .scanning else { return }
            for offset in [-4, 4, 0] {
                guard !Task.isCancelled else { return }
                withAnimation(.easeInOut(duration: reduceMotion ? 0.04 : 0.06)) {
                    shakeOffset = CGFloat(offset)
                }
                try? await Task.sleep(nanoseconds: reduceMotion ? 40_000_000 : 60_000_000)
            }
        }
        .task(id: viewModel.passwordSubmissionStartedAt) {
            guard let startedAt = viewModel.passwordSubmissionStartedAt else {
                scanOrbStartedAt = nil
                isSubmissionOrbVisible = false
                return
            }
            scanOrbStartedAt = Date()
            scanOrbRunID &+= 1
            isSubmissionOrbVisible = true
            await waitForPasswordSubmissionOrb(since: scanOrbStartedAt ?? startedAt)
            guard !Task.isCancelled else { return }
            withAnimation(.easeInOut(duration: reduceMotion ? 0.12 : 0.22)) {
                isSubmissionOrbVisible = false
            }
        }
    }

    @ViewBuilder
    private var statusIndicator: some View {
        if isSubmissionOrbVisible {
            FaceScanOrbView(size: 24, reduceMotion: reduceMotion)
                .id(scanOrbRunID)
                .transition(.scale(scale: 0.72).combined(with: .opacity))
        } else {
            switch phase {
            case .idle, .contracting:
                EmptyView()
            case .scanning:
                FaceIDIndicator(size: 22, tint: FaceIDIndicator.blueTint)
                    .transition(.scale(scale: 0.72).combined(with: .opacity))
            case .processing:
                FaceScanOrbView(size: 24, reduceMotion: reduceMotion)
                    .id(scanOrbRunID)
                    .transition(.scale(scale: 0.72).combined(with: .opacity))
            case .success:
                Image(systemName: "checkmark.circle")
                    .font(.system(size: 22, weight: .regular))
                    .foregroundStyle(.green)
                    .transition(.scale(scale: 0.72).combined(with: .opacity))
            case .failure:
                FaceIDIndicator(size: 22, tint: FaceIDIndicator.blueTint)
                    .opacity(0.30)
                    .transition(.scale(scale: 0.72).combined(with: .opacity))
            }
        }
    }
}

private func waitForPasswordSubmissionOrb(since startedAt: Date?) async {
    guard let startedAt else { return }
    let remaining = 0.5 - Date().timeIntervalSince(startedAt)
    guard remaining > 0 else { return }
    try? await Task.sleep(nanoseconds: UInt64(remaining * 1_000_000_000))
}

struct FaceScanOrbView: View {
    let size: CGFloat
    let reduceMotion: Bool

    @State private var rotationX = 0.0
    @State private var rotationY = 0.0
    @State private var rotationZ = 0.0
    @State private var pulse = 0.96

    private let green = Color(red: 0.47, green: 0.94, blue: 0.54)

    var body: some View {
        ZStack {
            orbitRing(opacity: 0.48)
                .rotation3DEffect(.degrees(rotationX), axis: (x: 1, y: 0, z: 0), perspective: 0.62)
                .shadow(color: green.opacity(0.52), radius: size * 0.055)

            orbitRing(opacity: 0.72)
                .rotation3DEffect(.degrees(rotationY), axis: (x: 0, y: 1, z: 0), perspective: 0.62)
                .shadow(color: green.opacity(0.68), radius: size * 0.065)

            orbitRing(opacity: 1)
                .rotation3DEffect(.degrees(rotationZ), axis: (x: 0, y: 0, z: 1), perspective: 0.62)
                .shadow(color: green.opacity(0.9), radius: size * 0.08)
        }
        .frame(width: size * 0.74, height: size * 0.74)
        .scaleEffect(pulse)
        .frame(width: size, height: size)
        .task {
            guard !reduceMotion else {
                pulse = 1
                return
            }
            withAnimation(.linear(duration: 1.30).repeatForever(autoreverses: false)) {
                rotationX = 360
            }
            withAnimation(.linear(duration: 1.75).repeatForever(autoreverses: false)) {
                rotationY = -360
            }
            withAnimation(.linear(duration: 2.20).repeatForever(autoreverses: false)) {
                rotationZ = 360
            }
            withAnimation(.easeInOut(duration: 0.62).repeatForever(autoreverses: true)) {
                pulse = 1.04
            }
        }
        .accessibilityHidden(true)
    }

    private func orbitRing(opacity: Double) -> some View {
        Circle()
        .trim(from: 0, to: 1)
            .stroke(
                LinearGradient(
                    colors: [green.opacity(0.5), green, Color(red: 0.76, green: 1.0, blue: 0.79)],
                    startPoint: .bottomLeading,
                    endPoint: .topTrailing
                ),
                style: StrokeStyle(lineWidth: max(3, size * 0.036), lineCap: .round)
            )
            .frame(width: size * 0.70, height: size * 0.70)
            .opacity(opacity)
    }
}

private struct CheckmarkShape: Shape {
    func path(in rect: CGRect) -> Path {
        var path = Path()
        path.move(to: CGPoint(x: rect.width * 0.25, y: rect.height * 0.52))
        path.addLine(to: CGPoint(x: rect.width * 0.43, y: rect.height * 0.69))
        path.addLine(to: CGPoint(x: rect.width * 0.76, y: rect.height * 0.33))
        return path
    }
}
