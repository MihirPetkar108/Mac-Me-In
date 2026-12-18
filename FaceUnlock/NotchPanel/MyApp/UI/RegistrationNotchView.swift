import AVFoundation
import AppKit
import SwiftUI

struct RegistrationNotchView: View {
    @ObservedObject var viewModel: RegistrationViewModel
    @FocusState private var nameFieldFocused: Bool
    @State private var expansionProgress: CGFloat

    private let progressTickCount = 72
    private let radialSectionCount = 8
    private let expandsFromNotch: Bool
    private let compactSize: CGSize

    init(
        viewModel: RegistrationViewModel,
        expandsFromNotch: Bool = false,
        compactSize: CGSize = .zero
    ) {
        self.viewModel = viewModel
        self.expandsFromNotch = expandsFromNotch
        self.compactSize = compactSize
        _expansionProgress = State(initialValue: expandsFromNotch ? 0 : 1)
    }

    // Pose index 0 is Straight and intentionally has no radial section.
    // The remaining indices follow the registration sequence and map to
    // clockwise octants: top, top-right, right, bottom-right, bottom,
    // bottom-left, left, top-left.
    private let radialSectionByPoseIndex = [1: 6, 2: 7, 3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5]

    var body: some View {
        ZStack {
            Color.black
            VStack(spacing: 0) {
                switch viewModel.step {
                case .welcome:
                    nameEntry
                case .capturing:
                    liveCapture
                case .complete:
                    completion
                }
            }
            .padding(.horizontal, 25)
            .padding(.top, 40)
            .padding(.bottom, 14)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .clipShape(RegistrationExpansionShape(
            progress: expansionProgress,
            compactSize: compactSize
        ))
        .frame(width: 356, height: 424)
        .animation(.easeInOut(duration: 0.28), value: viewModel.step)
        .task {
            guard expandsFromNotch else { return }
            withAnimation(.timingCurve(0.22, 1, 0.36, 1, duration: 0.48)) {
                expansionProgress = 1
            }
        }
        .task(id: viewModel.step) {
            guard viewModel.step == .complete else { return }
            try? await Task.sleep(nanoseconds: 1_250_000_000)
            guard !Task.isCancelled else { return }
            viewModel.finishSetup()
        }
    }

    private var nameEntry: some View {
        VStack(spacing: 18) {
            Spacer(minLength: 20)
            Text(viewModel.registrationTitle)
                .font(.system(size: 21, weight: .semibold, design: .rounded))
                .foregroundStyle(.white)
                .multilineTextAlignment(.center)
            Text(viewModel.registrationDescription)
                .font(.system(size: 13, weight: .regular, design: .rounded))
                .foregroundStyle(.white.opacity(0.62))
            VStack(alignment: .leading, spacing: 8) {
                Text("NAME")
                    .font(.system(size: 10, weight: .semibold, design: .rounded))
                    .tracking(1.2)
                    .foregroundStyle(.white.opacity(0.48))
                TextField("Your name", text: $viewModel.username)
                    .textFieldStyle(.plain)
                    .focused($nameFieldFocused)
                    .onHover { hovering in
                        (hovering ? NSCursor.iBeam : NSCursor.arrow).set()
                    }
                    .onSubmit {
                        guard viewModel.isUsernameValid, !viewModel.isRunning else { return }
                        viewModel.requestCameraPermission()
                    }
                    .font(.system(size: 15, weight: .medium, design: .rounded))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 14)
                    .frame(height: 44)
                    .background(.white.opacity(0.085), in: RoundedRectangle(cornerRadius: 13))
                    .overlay {
                        RoundedRectangle(cornerRadius: 13)
                            .stroke(.white.opacity(0.11), lineWidth: 1)
                    }
            }
            .padding(.top, 6)
            Button {
                viewModel.requestCameraPermission()
            } label: {
                HStack(spacing: 8) {
                    Text("Continue")
                    Image(systemName: "arrow.right")
                        .font(.system(size: 12, weight: .semibold))
                }
                .font(.system(size: 14, weight: .semibold, design: .rounded))
                .foregroundStyle(.black)
                .frame(maxWidth: .infinity)
                .frame(height: 44)
                .background(.white, in: Capsule())
            }
            .buttonStyle(.plain)
            .onHover { hovering in
                let isInteractive = viewModel.isUsernameValid && !viewModel.isRunning
                (hovering && isInteractive ? NSCursor.pointingHand : NSCursor.arrow).set()
            }
            .disabled(!viewModel.isUsernameValid || viewModel.isRunning)
            .opacity(viewModel.isUsernameValid ? 1 : 0.52)
            Text("Your face profile stays on this Mac. Camera access is requested only to capture your registration poses.")
                .font(.system(size: 11, weight: .regular, design: .rounded))
                .foregroundStyle(.white.opacity(0.46))
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
            if let error = viewModel.errorMessage {
                Text(error)
                    .font(.system(size: 11, weight: .medium, design: .rounded))
                    .foregroundStyle(.red.opacity(0.9))
                    .multilineTextAlignment(.center)
                    .lineLimit(3)
            }
            Spacer(minLength: 18)
        }
        .onAppear {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.72) {
                nameFieldFocused = true
            }
        }
    }

    private var liveCapture: some View {
        VStack(spacing: 8) {
            Text("Face Registration")
                .font(.system(size: 18, weight: .semibold, design: .rounded))
                .foregroundStyle(.white)
            Text("POSE \(min(viewModel.poseIndex + 1, 9)) OF 9")
                .font(.system(size: 10, weight: .semibold, design: .rounded))
                .tracking(1.5)
                .foregroundStyle(.white.opacity(0.55))

            ZStack {
                CameraPreview(session: viewModel.previewSession)
                    .frame(width: 188, height: 188)
                    .clipShape(Circle())
                    .overlay(Circle().stroke(.white.opacity(0.22), lineWidth: 1))
                    .scaleEffect(x: -1, y: 1)

                ForEach(0..<progressTickCount, id: \.self) { tick in
                    let isConfirmed = isConfirmedSection(tick: tick)
                    let isActive = liveDirectionDistance(from: tick).map { $0 <= 4 } ?? false
                    let angle = Double(tick) * 5
                    // Keep each tick's inner edge fixed. A confirmed pose grows
                    // outward, while the live direction stays normal-sized.
                    let lineLength: CGFloat = isConfirmed ? 10 : 6
                    // Keep the inner end of every tick fixed just outside the
                    // preview circle; only confirmed marks extend outward.
                    let radius = 100 + lineLength / 2
                    Capsule()
                        .fill(isConfirmed || isActive ? Color.green : Color.white.opacity(0.34))
                        .frame(width: 2.5, height: lineLength)
                        .rotationEffect(.degrees(angle))
                        .offset(
                            x: CGFloat(sin(angle * .pi / 180)) * radius,
                            y: -CGFloat(cos(angle * .pi / 180)) * radius
                        )
                        .shadow(
                            color: (isActive || isConfirmed) ? Color.green.opacity(isActive && !isConfirmed ? 0.48 : 0.24) : .clear,
                            radius: isActive && !isConfirmed ? 4 : (isConfirmed ? 2 : 0)
                        )
                        .animation(.spring(response: 0.38, dampingFraction: 0.76), value: isConfirmed)
                        .animation(.easeInOut(duration: 0.16), value: isActive)
                }

                if !viewModel.isCameraReady {
                    Circle()
                        .fill(.black.opacity(0.56))
                        .frame(width: 208, height: 208)
                        .overlay {
                            ProgressView()
                                .tint(.white)
                                .controlSize(.small)
                        }
                }
            }
            .frame(width: 248, height: 248)

            Text(viewModel.targetPrompt)
                .font(.system(size: 14, weight: .medium, design: .rounded))
                .foregroundStyle(.white.opacity(0.94))
                .lineLimit(1)
                .minimumScaleFactor(0.8)
            Text(viewModel.instruction)
                .font(.system(size: 11, weight: .regular, design: .rounded))
                .foregroundStyle(.white.opacity(0.54))
                .lineLimit(2)
                .multilineTextAlignment(.center)
                .frame(height: 28)
            Button("Cancel", role: .cancel) {
                viewModel.cancelRegistration()
            }
            .font(.system(size: 12, weight: .medium, design: .rounded))
            .foregroundStyle(.white.opacity(0.55))
            .buttonStyle(.plain)
            .onHover { hovering in
                (hovering && !viewModel.isShowingFinalConfirmation ? NSCursor.pointingHand : NSCursor.arrow).set()
            }
            .disabled(viewModel.isShowingFinalConfirmation)
        }
        .overlay(alignment: .topTrailing) {
            if let error = viewModel.errorMessage {
                Text(error)
                    .font(.system(size: 10, weight: .medium, design: .rounded))
                    .foregroundStyle(.red)
                    .lineLimit(2)
                    .frame(maxWidth: 150)
            }
        }
    }

    private func liveDirectionDistance(from tick: Int) -> Double? {
        let yaw = Double(viewModel.headYaw)
        let pitch = Double(viewModel.headPitch)
        // Ignore the neutral dead zone: Straight is a reference only and must
        // never light a radial section, whether or not it has been captured.
        guard abs(yaw) > 0.10 || abs(pitch) > 0.10 else { return nil }

        // Apple Vision supplies angles from the unmirrored frame. Reflect yaw
        // to match the user's left/right direction in the mirrored preview.
        let angle = atan2(-yaw, -pitch) * 180 / .pi
        let normalized = (angle + 360).truncatingRemainder(dividingBy: 360)
        let sectionAngle = 360.0 / Double(radialSectionCount)
        let section = Int(floor((normalized + sectionAngle / 2) / sectionAngle)) % radialSectionCount
        return sectionTickDistance(section: section, from: tick)
    }

    private func isConfirmedSection(tick: Int) -> Bool {
        let ticksPerSection = progressTickCount / radialSectionCount
        return viewModel.capturedPoseIndices.contains { poseIndex in
            guard let section = radialSectionByPoseIndex[poseIndex] else { return false }
            return sectionTickDistance(section: section, from: tick) <= Double(ticksPerSection / 2)
        }
    }

    private func sectionTickDistance(section: Int, from tick: Int) -> Double {
        let ticksPerSection = progressTickCount / radialSectionCount
        let centerTick = section * ticksPerSection
        let difference = abs(centerTick - tick)
        return Double(min(difference, progressTickCount - difference))
    }

    private var completion: some View {
        VStack(spacing: 18) {
            Spacer()
            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: 42, weight: .regular))
                .foregroundStyle(.green)
            Text("Setup complete")
                .font(.system(size: 21, weight: .semibold, design: .rounded))
                .foregroundStyle(.white)
            Text("Face registration is complete. Your profile stays on this Mac.")
                .font(.system(size: 13, weight: .regular, design: .rounded))
                .foregroundStyle(.white.opacity(0.62))
                .multilineTextAlignment(.center)
            Text("Face Unlock is ready")
                .font(.system(size: 14, weight: .semibold, design: .rounded))
                .foregroundStyle(.green)
            Spacer()
        }
        .padding(.horizontal, 4)
    }

}

private struct RegistrationExpansionShape: Shape {
    var progress: CGFloat
    let compactSize: CGSize

    var animatableData: CGFloat {
        get { progress }
        set { progress = newValue }
    }

    func path(in rect: CGRect) -> Path {
        let progress = min(max(progress, 0), 1)
        let width = compactSize.width + (rect.width - compactSize.width) * progress
        let height = compactSize.height + (rect.height - compactSize.height) * progress
        let expandedRect = CGRect(
            x: rect.midX - width / 2,
            y: rect.minY,
            width: width,
            height: height
        )
        return NotchShape().path(in: expandedRect)
    }
}

private struct CameraPreview: NSViewRepresentable {
    let session: AVCaptureSession?

    func makeNSView(context: Context) -> CameraPreviewContainer {
        let view = CameraPreviewContainer()
        view.setSession(session)
        return view
    }

    func updateNSView(_ nsView: CameraPreviewContainer, context: Context) {
        nsView.setSession(session)
    }
}

private final class CameraPreviewContainer: NSView {
    private let cameraLayer = AVCaptureVideoPreviewLayer()

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer = cameraLayer
        cameraLayer.videoGravity = .resizeAspectFill
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        wantsLayer = true
        layer = cameraLayer
        cameraLayer.videoGravity = .resizeAspectFill
    }

    func setSession(_ session: AVCaptureSession?) {
        guard cameraLayer.session !== session else { return }
        cameraLayer.session = session
        updateMirroring()
    }

    private func updateMirroring() {
        if let connection = cameraLayer.connection,
           connection.isVideoMirroringSupported {
            connection.automaticallyAdjustsVideoMirroring = false
            connection.isVideoMirrored = false
        }
    }

    override func layout() {
        super.layout()
        cameraLayer.frame = bounds
        updateMirroring()
    }
}
