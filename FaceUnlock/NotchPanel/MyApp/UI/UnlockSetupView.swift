import AVFoundation
import AppKit
import Combine
import SwiftUI

@MainActor
final class UnlockSetupViewModel: ObservableObject {
    enum StepDirection: Equatable {
        case forward
        case backward
    }

    enum Step: Int {
        case camera
        case accessibility
        case password
        case protectPassword
        case complete

        var title: String {
            switch self {
            case .camera: "Camera permission"
            case .accessibility: "Accessibility permission"
            case .password: "Mac login password"
            case .protectPassword: "Authorize Mac Me In"
            case .complete: "Ready to enable Face Unlock"
            }
        }
    }

    @Published var password = ""
    @Published private(set) var step: Step = .camera
    @Published private(set) var stepDirection: StepDirection = .forward
    @Published private(set) var isWorking = false
    @Published private(set) var message: String?
    @Published private(set) var error: String?
    @Published private(set) var cameraAuthorizationStatus = AVCaptureDevice.authorizationStatus(for: .video)
    @Published private(set) var cameraAuthorized = MacPermissions.cameraAuthorized
    @Published private(set) var accessibilityAuthorized = MacPermissions.accessibilityAuthorized
    @Published private(set) var hasPassword = false
    @Published private(set) var credentialAuthorized = CredentialVault.isSessionAuthorized

    private let onReady: () -> Void
    private let onCancel: () -> Void
    private var pendingPassword: Data?
    private var activationObserver: NSObjectProtocol?
    private var accessibilityPollTimer: Timer?

    var cameraActionTitle: String {
        switch cameraAuthorizationStatus {
        case .notDetermined: "Allow Camera"
        case .authorized: "Camera Allowed"
        case .denied, .restricted: "Open Camera Settings"
        @unknown default: "Check Camera Settings"
        }
    }

    var cameraPermissionGuidance: String {
        MacPermissions.cameraPermissionGuidance(for: cameraAuthorizationStatus)
    }

    init(onReady: @escaping () -> Void, onCancel: @escaping () -> Void) {
        self.onReady = onReady
        self.onCancel = onCancel
        activationObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.didBecomeActiveNotification,
            object: NSApp,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.refreshPermissions() }
        }
        refreshPermissions()
        if MacPermissions.setupRollbackFailed {
            error = "macOS could not reset all of this app’s permissions. Remove Mac Me In under System Settings → Privacy & Security."
        }
    }

    deinit {
        if let activationObserver { NotificationCenter.default.removeObserver(activationObserver) }
        accessibilityPollTimer?.invalidate()
    }

    func refreshPermissions() {
        cameraAuthorizationStatus = MacPermissions.cameraAuthorizationStatus
        cameraAuthorized = MacPermissions.cameraAuthorized
        accessibilityAuthorized = MacPermissions.accessibilityAuthorized
        do {
            hasPassword = try CredentialVault.hasStoredPassword()
        } catch {
            hasPassword = false
            self.error = "Could not check the saved Keychain credential: \(error.localizedDescription)"
        }
        credentialAuthorized = CredentialVault.isSessionAuthorized
        updateStep()
    }

    func requestCamera() {
        let authorization = MacPermissions.cameraAuthorizationStatus
        guard authorization == .notDetermined else {
            if authorization == .authorized {
                refreshPermissions()
                return
            }
            MacPermissions.openCameraSettings()
            return
        }

        isWorking = true
        error = nil
        Task {
            let granted = await MacPermissions.requestCameraAccess()
            refreshPermissions()
            isWorking = false
            if !granted {
                error = MacPermissions.cameraPermissionGuidance(for: MacPermissions.cameraAuthorizationStatus)
            }
        }
    }

    func requestAccessibilityAccess() {
        error = nil
        message = nil
        if MacPermissions.requestAccessibilityAccess() {
            refreshPermissions()
        }
    }

    func continueWithPassword() {
        guard !password.isEmpty else {
            error = "Enter your Mac login password."
            return
        }
        wipePendingPassword()
        pendingPassword = Data(password.utf8)
        password = ""
        error = nil
        message = nil
        move(to: .protectPassword)
    }

    func protectPasswordWithSystemAuthentication() {
        guard pendingPassword != nil || hasPassword else {
            error = "Enter your Mac login password first."
            move(to: .password)
            return
        }

        isWorking = true
        error = nil
        Task {
            do {
                if let pendingPassword {
                    try await CredentialVault.savePassword(pendingPassword)
                    wipePendingPassword()
                } else {
                    try await CredentialVault.authorizeSession(
                        reason: "Mac Me In is trying to Authenticate to set up or use Mac Me In"
                    )
                }

                hasPassword = try CredentialVault.hasStoredPassword()
                credentialAuthorized = CredentialVault.isSessionAuthorized
                guard hasPassword, credentialAuthorized else {
                    throw CredentialVaultError.authenticationRequired
                }
                message = nil
                move(to: .complete)
            } catch {
                rollbackIncompleteSetup(reason: error.localizedDescription)
            }
            isWorking = false
        }
    }

    func enableFaceUnlock() {
        refreshPermissions()
        guard cameraAuthorized, accessibilityAuthorized, hasPassword, credentialAuthorized,
              step == .complete else {
            rollbackIncompleteSetup(reason: "Face Unlock setup could not be completed.")
            return
        }
        onReady()
    }

    private func rollbackIncompleteSetup(reason: String) {
        wipePendingPassword()
        password = ""
        CredentialVault.lockSession()
        let credentialsRemoved = (try? CredentialVault.removeStoredCredentials()) != nil
        let permissionsRemoved = MacPermissions.resetSetupPermissions()
        hasPassword = (try? CredentialVault.hasStoredPassword()) ?? false
        credentialAuthorized = CredentialVault.isSessionAuthorized
        refreshPermissions()
        message = nil
        if credentialsRemoved && permissionsRemoved {
            error = "\(reason) Partial credentials and this app’s Camera and Accessibility permissions were reset. Start setup again."
        } else {
            MacPermissions.recordSetupRollbackFailure()
            error = "\(reason) Partial credentials were cleared where possible. macOS could not reset every permission; remove Mac Me In under System Settings → Privacy & Security."
        }
    }

    func cancelSetup() {
        wipePendingPassword()
        password = ""
        CredentialVault.lockSession()
        let credentialsRemoved = (try? CredentialVault.removeStoredCredentials()) != nil
        let permissionsRemoved = MacPermissions.resetSetupPermissions()
        guard credentialsRemoved && permissionsRemoved else {
            MacPermissions.recordSetupRollbackFailure()
            error = "Setup could not be fully reset. Remove Mac Me In under System Settings → Privacy & Security, then try again."
            return
        }
        MacPermissions.markSetupRolledBack()
        hasPassword = false
        credentialAuthorized = false
        message = "Saved setup data and this app’s Camera and Accessibility permissions were reset."
        error = nil
        onCancel()
    }

    private func updateStep() {
        let next: Step
        if !cameraAuthorized {
            next = .camera
        } else if !accessibilityAuthorized {
            next = .accessibility
        } else if !hasPassword {
            next = pendingPassword == nil ? .password : .protectPassword
        } else if !credentialAuthorized {
            next = .protectPassword
        } else {
            next = .complete
        }
        if next != step {
            message = nil
            move(to: next)
        }
        if step == .accessibility {
            startAccessibilityPolling()
        } else {
            accessibilityPollTimer?.invalidate()
            accessibilityPollTimer = nil
        }
    }

    private func move(to next: Step) {
        guard next != step else { return }
        stepDirection = next.rawValue > step.rawValue ? .forward : .backward
        step = next
    }

    private func startAccessibilityPolling() {
        guard accessibilityPollTimer == nil else { return }
        accessibilityPollTimer = Timer.scheduledTimer(withTimeInterval: 0.75, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.refreshPermissions() }
        }
    }

    private func wipePendingPassword() {
        guard pendingPassword != nil else { return }
        pendingPassword!.resetBytes(in: 0..<pendingPassword!.count)
        pendingPassword = nil
    }
}

struct UnlockSetupView: View {
    @ObservedObject var viewModel: UnlockSetupViewModel
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var isWelcomeVisible = true
    @State private var welcomeIconScale: CGFloat = 0.88
    let topInset: CGFloat
    let panelWidth: CGFloat
    let onContentHeightChange: (CGFloat) -> Void

    var body: some View {
        VStack(spacing: 12) {
                Text("Set up Face Unlock")
                    .font(.system(size: 19, weight: .semibold, design: .rounded))
                    .foregroundStyle(.white)
                Text("STEP \(viewModel.step.rawValue + 1) OF 5")
                    .font(.system(size: 10, weight: .bold, design: .rounded))
                    .tracking(1.8)
                    .foregroundStyle(.white.opacity(0.5))
                HStack(spacing: 14) {
                    ForEach(0..<5, id: \.self) { index in
                        Image(systemName: index < viewModel.step.rawValue
                              ? "checkmark.circle.fill"
                              : index == viewModel.step.rawValue ? "circle.inset.filled" : "circle")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(index < viewModel.step.rawValue
                                             ? .green
                                             : index == viewModel.step.rawValue ? .white : .white.opacity(0.25))
                    }
                }

                Group {
                    switch viewModel.step {
                    case .camera:
                        stepCard(
                            title: viewModel.step.title,
                            detail: "Camera access lets Mac Me In scan your face after the lock screen appears.\n\n\(viewModel.cameraPermissionGuidance)"
                        ) {
                            if !viewModel.cameraAuthorized {
                                SetupActionButton(viewModel.cameraActionTitle, action: viewModel.requestCamera)
                                    .disabled(viewModel.isWorking)
                            } else {
                                Label("Camera access is ready", systemImage: "checkmark.circle.fill")
                                    .font(.system(size: 12, weight: .semibold, design: .rounded))
                                    .foregroundStyle(.green)
                            }
                        }
                    case .accessibility:
                        stepCard(
                            title: viewModel.step.title,
                            detail: "Accessibility is only used to enter your saved password after a consistent face match."
                        ) {
                            SetupActionButton("Request Accessibility Access", action: viewModel.requestAccessibilityAccess)
                        }
                    case .password:
                        stepCard(
                            title: viewModel.step.title,
                            detail: "Enter the password you use to sign in to this Mac. Mac Me In needs it to complete a face unlock, and it will be encrypted before it is stored."
                        ) {
                            SecureField("Mac login password", text: $viewModel.password)
                                .textFieldStyle(.plain)
                                .onSubmit {
                                    guard !viewModel.password.isEmpty, !viewModel.isWorking else { return }
                                    viewModel.continueWithPassword()
                                }
                                .onHover { hovering in
                                    (hovering ? NSCursor.iBeam : NSCursor.arrow).set()
                                }
                                .font(.system(size: 13, weight: .medium, design: .rounded))
                                .foregroundStyle(.white)
                                .padding(.horizontal, 12)
                                .frame(height: 40)
                                .background(.white.opacity(0.09), in: RoundedRectangle(cornerRadius: 11))
                            SetupActionButton("Continue", action: viewModel.continueWithPassword)
                                .disabled(viewModel.password.isEmpty || viewModel.isWorking)
                        }
                    case .protectPassword:
                        stepCard(
                            title: viewModel.step.title,
                            detail: "Continue to open macOS’s secure authorization dialog. Choose Touch ID or Use Password… and authenticate as the current Mac user. Your login password is stored only as encrypted ciphertext."
                        ) {
                            SetupActionButton(
                                "Continue with Touch ID or Password…",
                                action: viewModel.protectPasswordWithSystemAuthentication
                            )
                            .disabled(viewModel.isWorking)
                        }
                    case .complete:
                        stepCard(
                            title: viewModel.step.title,
                            detail: "Camera, Accessibility, and your encrypted password are ready. Continue to register your face."
                        ) {
                            Label("Ready to register your face", systemImage: "checkmark.circle.fill")
                                .font(.system(size: 12, weight: .semibold, design: .rounded))
                                .foregroundStyle(.green)
                            SetupActionButton("Enable Face Unlock", action: viewModel.enableFaceUnlock)
                        }
                    }
                }
                .id(viewModel.step)
                .transition(stepTransition)
                .animation(stepAnimation, value: viewModel.step)

                if let message = viewModel.message {
                    Text(message)
                        .font(.system(size: 10, weight: .medium, design: .rounded))
                        .foregroundStyle(.green.opacity(0.9))
                        .multilineTextAlignment(.center)
                        .transition(.opacity)
                }
                if let error = viewModel.error {
                    Text(error)
                        .font(.system(size: 10, weight: .medium, design: .rounded))
                        .foregroundStyle(.red.opacity(0.9))
                        .multilineTextAlignment(.center)
                        .transition(.opacity)
                }

                SetupActionButton("Cancel Setup and Reset", kind: .secondary, action: viewModel.cancelSetup)

                Text("A Mac webcam face match is less secure than Apple’s Touch ID and can be spoofed by a photo or replayed video.")
                    .font(.system(size: 9, weight: .regular, design: .rounded))
                    .foregroundStyle(.white.opacity(0.42))
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
        }
        .opacity(isWelcomeVisible ? 0 : 1)
        .overlay {
            if isWelcomeVisible {
                VStack(spacing: 14) {
                    Image(systemName: "faceid")
                        .font(.system(size: 60, weight: .regular))
                        .foregroundStyle(Color(red: 0.30, green: 0.57, blue: 1.0))
                        .scaleEffect(welcomeIconScale)
                        .shadow(color: .blue.opacity(0.45), radius: 16)
                    Text("Welcome to Mac Me In")
                        .font(.system(size: 28, weight: .semibold, design: .rounded))
                        .foregroundStyle(.white)
                    Text("Let’s get Face Unlock ready.")
                        .font(.system(size: 16, weight: .medium, design: .rounded))
                        .foregroundStyle(.white.opacity(0.64))
                }
                .multilineTextAlignment(.center)
                .transition(.opacity.combined(with: .scale(scale: 0.92)))
                .task {
                    withAnimation(.easeInOut(duration: 0.7).repeatCount(2, autoreverses: true)) {
                        welcomeIconScale = 1.08
                    }
                    try? await Task.sleep(nanoseconds: 1_550_000_000)
                    guard !Task.isCancelled else { return }
                    withAnimation(.easeInOut(duration: 0.32)) {
                        isWelcomeVisible = false
                    }
                }
            }
        }
        .padding(.horizontal, 20)
        .padding(.top, topInset + 14)
        .padding(.bottom, 18)
        .frame(width: panelWidth, alignment: .top)
        .background {
            GeometryReader { proxy in
                Color.clear.preference(key: SetupContentHeightKey.self, value: proxy.size.height)
            }
        }
        .background(Color.black, in: NotchShape())
        .clipShape(NotchShape())
        .onPreferenceChange(SetupContentHeightKey.self, perform: onContentHeightChange)
        .onAppear { viewModel.refreshPermissions() }
    }

    private var stepTransition: AnyTransition {
        guard !reduceMotion else { return .opacity }
        let outgoing: Edge = viewModel.stepDirection == .forward ? .leading : .trailing
        let incoming: Edge = viewModel.stepDirection == .forward ? .trailing : .leading
        return .asymmetric(
            insertion: .move(edge: incoming).combined(with: .opacity),
            removal: .move(edge: outgoing).combined(with: .opacity)
        )
    }

    private var stepAnimation: Animation {
        reduceMotion
            ? .easeOut(duration: 0.12)
            : .timingCurve(0.22, 0.75, 0.25, 1.0, duration: 0.38)
    }

    private func stepCard<Actions: View>(
        title: String,
        detail: String,
        @ViewBuilder actions: () -> Actions
    ) -> some View {
        VStack(spacing: 10) {
            Text(title)
                .font(.system(size: 15, weight: .semibold, design: .rounded))
                .foregroundStyle(.white)
            Text(detail)
                .font(.system(size: 11, weight: .regular, design: .rounded))
                .foregroundStyle(.white.opacity(0.62))
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
            VStack(spacing: 8, content: actions)
        }
        .padding(16)
        .frame(maxWidth: .infinity)
        .background(.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 16))
    }
}

private struct SetupContentHeightKey: PreferenceKey {
    static var defaultValue: CGFloat = 0

    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}

private struct SetupActionButton: View {
    enum Kind { case primary, secondary }

    @Environment(\.isEnabled) private var isEnabled
    let title: String
    let kind: Kind
    let action: () -> Void
    @State private var isHovered = false

    init(_ title: String, kind: Kind = .primary, action: @escaping () -> Void) {
        self.title = title
        self.kind = kind
        self.action = action
    }

    var body: some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: kind == .primary ? 12 : 11, weight: .semibold, design: .rounded))
                .foregroundStyle(kind == .primary ? Color.black : Color.white.opacity(isHovered ? 0.95 : 0.72))
                .frame(maxWidth: .infinity)
                .frame(height: kind == .primary ? 38 : 30)
                .background(
                    kind == .primary
                        ? Color.white.opacity(isHovered ? 0.86 : 1)
                        : Color.white.opacity(isHovered ? 0.09 : 0),
                    in: Capsule()
                )
                .scaleEffect(kind == .primary && isHovered ? 1.012 : 1)
        }
        .buttonStyle(.plain)
        .onHover { hovering in
            isHovered = hovering && isEnabled
            (hovering && isEnabled ? NSCursor.pointingHand : NSCursor.arrow).set()
        }
        .animation(.easeOut(duration: 0.14), value: isHovered)
    }
}
