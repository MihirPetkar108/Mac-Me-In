import AVFoundation
import Foundation
import OSLog

@MainActor
final class UnlockCoordinator {
    private static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "Mac-Me-In", category: "UnlockCoordinator")
    private let viewModel: RecognitionViewModel
    private let onPrepareLockOverlay: () -> Bool
    private let onDismissLockOverlay: () -> Void
    private let isSessionUnlockConfirmed: () -> Bool
    private let markFaceRecognitionActive: () -> Void
    private let markAuthenticationPending: () -> Void

    private var service: FaceRecognitionService?
    private var consecutiveMatchCount = 0
    private var candidateUsername: String?
    private var hasSubmittedPassword = false
    private var isUnlockFlowPending = false
    private var unlockReadinessTask: Task<Void, Never>?
    private var recognitionTimeoutTask: Task<Void, Never>?
    private var timeoutDismissTask: Task<Void, Never>?
    private var automaticRetryTask: Task<Void, Never>?
    private var isScanning = false
    private var isStoppingService = false
    private var scanRequestedWhileStopping = false
    private var scanGeneration: UInt64 = 0
    private var scanStartedAt: Date?
    private var hasLoggedFirstFace = false
    private var hasLoggedFirstMatch = false
    private var hasAutomaticallyRetried = false
    private var lastUnrecognizedFaceFeedbackAt: Date?
    private let requiredConsecutiveMatches = 6

    private func diagnosticTimestamp() -> String {
        String(format: "%.3f", Date().timeIntervalSince1970)
    }

    init(
        viewModel: RecognitionViewModel,
        onPrepareLockOverlay: @escaping () -> Bool,
        onDismissLockOverlay: @escaping () -> Void,
        isSessionUnlockConfirmed: @escaping () -> Bool,
        markFaceRecognitionActive: @escaping () -> Void,
        markAuthenticationPending: @escaping () -> Void
    ) {
        self.viewModel = viewModel
        self.onPrepareLockOverlay = onPrepareLockOverlay
        self.onDismissLockOverlay = onDismissLockOverlay
        self.isSessionUnlockConfirmed = isSessionUnlockConfirmed
        self.markFaceRecognitionActive = markFaceRecognitionActive
        self.markAuthenticationPending = markAuthenticationPending
        viewModel.onUnlockAnimationCompleted = { [weak self] in
            self?.completeUnlockAnimation()
        }
    }

    func startScanForLockedScreen() {
        guard !isScanning else {
            Self.logger.info("Ignoring duplicate scan request while a scan or authentication is active")
            return
        }
        guard !hasSubmittedPassword else {
            Self.logger.error("Ignoring scan request because the previous credential attempt has not reached a confirmed unlock state")
            return
        }
        guard !isStoppingService else {
            Self.logger.info("Deferring scan until the previous camera and recognition process have stopped")
            scanRequestedWhileStopping = true
            return
        }
        guard MacLockMonitor.isActuallyLocked() else {
            Self.logger.error("Scan request rejected because the session is not confirmed locked")
            return
        }
        isScanning = true
        viewModel.beginAuthenticationAttempt()
        markFaceRecognitionActive()
        scanStartedAt = Date() 
        scanGeneration &+= 1
        let generation = scanGeneration
        consecutiveMatchCount = 0
        candidateUsername = nil
        hasLoggedFirstFace = false
        hasLoggedFirstMatch = false
        lastUnrecognizedFaceFeedbackAt = nil
        hasSubmittedPassword = false
        viewModel.show(.cameraInitializing, status: "Starting camera…")
        Self.logger.info("Locked-screen scan requested; expanding notch and starting authentication flow")

        guard onPrepareLockOverlay() else {
            finishScan(state: .permissionUnavailable, status: "Lock-screen overlay is unavailable.", detail: "macOS did not expose the notch on the lock screen; face scanning was not started.")
            return
        }
        let cameraStatus = MacPermissions.cameraAuthorizationStatus
        guard cameraStatus == .authorized else {
            Self.logger.error("Locked-screen camera start blocked; authorization is \(MacPermissions.cameraStatusName(cameraStatus), privacy: .public)")
            finishScan(
                state: .permissionUnavailable,
                status: "Camera permission is \(MacPermissions.cameraStatusName(cameraStatus)).",
                detail: "\(MacPermissions.cameraPermissionGuidance(for: cameraStatus))"
            )
            return
        }
        // Recognition itself needs Camera permission only. Accessibility and
        // Keychain authorization are still mandatory at the moment we submit a
        // credential, but gating camera startup on them made a valid wake scan
        // end as permissionUnavailable before AVFoundation was ever started.
        Self.logger.info("Camera permission passed; starting face recognition. Accessibility and credential authorization remain enforced before password access.")

        let service = FaceRecognitionService()
        service.onRecognitionSample = { [weak self] sample in
            guard let self, self.scanGeneration == generation else { return }
            self.consume(sample)
        }
        service.onError = { [weak self] message in
            guard let self, self.scanGeneration == generation else { return }
            self.finishScan(state: .retry, status: "Face scanning stopped.", detail: message)
        }
        service.onPermissionUnavailable = { [weak self] message in
            guard let self, self.scanGeneration == generation else { return }
            self.finishScan(state: .permissionUnavailable, status: "Camera permission is unavailable.", detail: message)
        }
        service.onCameraReady = { [weak self] in
            guard let self, self.scanGeneration == generation, self.isScanning,
                  self.viewModel.state == .cameraInitializing else { return }
            Self.logger.info("Camera is ready after lock or wake; starting live face recognition")
            self.viewModel.show(.scanning, status: "Detecting your face…")
        }
        self.service = service
        service.start()
        recognitionTimeoutTask?.cancel()
        recognitionTimeoutTask = Task { [weak self] in
            let timeoutNanoseconds = UInt64(AppSettings.duration() * 1_000_000_000)
            try? await Task.sleep(nanoseconds: timeoutNanoseconds)
            guard !Task.isCancelled, let self,
                  self.scanGeneration == generation, self.isScanning,
                  !self.isUnlockFlowPending, !self.hasSubmittedPassword else { return }
            Self.logger.info("Ten-second face recognition window expired without a confirmed registered-face match")
            self.recognitionTimeoutTask = nil
            self.finishScan(
                state: .timeout,
                status: "No registered face recognized.",
                detail: "Try again or use the normal macOS sign-in controls."
            )
        }

    }

    func retry() {
        guard MacLockMonitor.isActuallyLocked() else { return }
        timeoutDismissTask?.cancel()
        timeoutDismissTask = nil
        stopScan(reason: "retry requested")
        hasSubmittedPassword = false
        startScanForLockedScreen()
    }

    func restartIfIdleOnHover() {
        guard MacLockMonitor.isActuallyLocked(),
              !isScanning,
              !hasSubmittedPassword,
              viewModel.state == .timeout
                || viewModel.state == .failure
                || viewModel.state == .retry
                || viewModel.state == .unlockUnavailable
        else { return }
        Self.logger.info("Expanded lock notch hovered while idle; restarting face recognition")
        timeoutDismissTask?.cancel()
        timeoutDismissTask = nil
        startScanForLockedScreen()
    }

    /// A Touch ID unlock can be followed by a new lock before the session
    /// poll observes the brief unlocked interval. Discard the previous scan
    /// and start a fresh camera session for the newly locked screen.
    func restartForNewLockSession() {
        guard MacLockMonitor.isActuallyLocked() else { return }
        Self.logger.info("New lock arrived after an unlock hint; restarting the previous face scan")
        hasAutomaticallyRetried = false
        automaticRetryTask?.cancel()
        automaticRetryTask = nil
        hasSubmittedPassword = false
        scanRequestedWhileStopping = true
        stopScan(reason: "new lock session")
        guard !isStoppingService else { return }
        scanRequestedWhileStopping = false
        startScanForLockedScreen()
    }

    /// Stops camera capture while leaving macOS's lock screen untouched.
    /// The user can continue with the normal password or Touch ID controls.
    func cancelScan() {
        guard isScanning, MacLockMonitor.isActuallyLocked() else { return }
        Self.logger.info("Face scan cancelled by user")
        stopScan(reason: "user cancelled scan")
        viewModel.show(
            .unlockUnavailable,
            status: "Face scan stopped.",
            detail: "The Mac remains locked. Try face unlock again when ready."
        )
    }

    func screenUnlocked() {
        Self.logger.info("[\(self.viewModel.authenticationAttemptID, privacy: .public)] UnlockCoordinator received verified unlock")
        hasAutomaticallyRetried = false
        automaticRetryTask?.cancel()
        automaticRetryTask = nil
        scanRequestedWhileStopping = false
        unlockReadinessTask?.cancel()
        unlockReadinessTask = nil
        isUnlockFlowPending = false
        stopScan(reason: "confirmed macOS unlock")
        hasSubmittedPassword = false
        // The OS lock state is authoritative. Keep the panel expanded while
        // the selected success animation runs; the view completes it once
        // its success presentation has finished.
        if viewModel.state != .success && viewModel.state != .notchContracting {
            let welcome = viewModel.recognizedUsername.map { "Welcome, \($0)." } ?? "Mac unlocked."
            viewModel.show(.success, status: welcome)
        }
        if !AppSettings.bool(AppSettings.showAnimation, default: true) {
            completeUnlockAnimation()
        }
    }

    private func completeUnlockAnimation() {
        guard viewModel.state == .success else { return }
        Self.logger.info("macOS unlock confirmed and success animation completed; contracting notch")
        viewModel.show(.notchContracting, status: "Unlock confirmed.")
        onDismissLockOverlay()
    }

    func screenWillSleep() {
        suspendRecognition(reason: "system sleep")
    }

    func sessionAuthorizationRevoked() {
        suspendRecognition(reason: "Mac Me In session locked")
    }

    func screenSaverDidStart() {
        suspendRecognition(reason: "screen saver started")
    }

    private func suspendRecognition(reason: String) {
        Self.logger.info("Stopping face recognition and releasing camera resources for \(reason, privacy: .public)")
        scanRequestedWhileStopping = false
        hasSubmittedPassword = false
        consecutiveMatchCount = 0
        candidateUsername = nil
        unlockReadinessTask?.cancel()
        unlockReadinessTask = nil
        isUnlockFlowPending = false
        recognitionTimeoutTask?.cancel()
        recognitionTimeoutTask = nil
        stopScan(reason: reason)
    }

    func resumeAfterWake() {
        guard MacLockMonitor.isActuallyLocked() else {
            Self.logger.info("Wake received but the macOS session is not locked; waiting for the lock-state monitor")
            return
        }
        if isStoppingService {
            Self.logger.info("Wake scan queued until camera teardown completes")
            scanRequestedWhileStopping = true
            return
        }
        startScanForLockedScreen()
    }

    private func consume(_ sample: FaceMatchSample) {
        // During wake, WindowServer can briefly report an unlocked session
        // while loginwindow is still presenting its secure UI. Do not treat a
        // single sample as an authoritative unlock transition; the lock
        // monitor reconciles stable state and calls screenUnlocked().
        guard isScanning, MacLockMonitor.isActuallyLocked() else { return }
        guard sample.faceCount == 1 else {
            consecutiveMatchCount = 0
            candidateUsername = nil
            signalUnrecognizedFaceIfNeeded()
            viewModel.show(.scanning, status: sample.faceCount > 1 ? "Only one face should be visible." : "Detecting your face…")
            return
        }

        if !hasLoggedFirstFace {
            hasLoggedFirstFace = true
            Self.logger.info("Apple Vision detected one face in the camera stream")
        }

        guard let username = sample.username else {
            consecutiveMatchCount = 0
            candidateUsername = nil
            if sample.livenessPending {
                viewModel.show(.verifying, status: "Move your head slightly to verify liveness…")
            } else {
                signalUnrecognizedFaceIfNeeded()
                viewModel.show(.scanning, status: "Face not recognized. Keep looking toward the camera…")
            }
            return
        }
        if !hasLoggedFirstMatch {
            hasLoggedFirstMatch = true
            Self.logger.info("Recognition pipeline produced a registered-face match; checking consecutive match consistency")
        }
        if candidateUsername == username {
            consecutiveMatchCount += 1
        } else {
            candidateUsername = username
            consecutiveMatchCount = 1
        }

        guard consecutiveMatchCount >= requiredConsecutiveMatches else {
            viewModel.show(.verifying, status: "Verifying your face…")
            return
        }
        viewModel.setRecognizedUsername(sample.displayName ?? username)
        attemptUnlock()
    }

    private func signalUnrecognizedFaceIfNeeded() {
        let now = Date()
        guard let scanStartedAt,
              now.timeIntervalSince(scanStartedAt) >= 5.0 else { return }
        guard lastUnrecognizedFaceFeedbackAt.map({ now.timeIntervalSince($0) >= 5.0 }) ?? true else { return }
        lastUnrecognizedFaceFeedbackAt = now
        viewModel.signalUnrecognizedFace()
    }

    private func attemptUnlock() {
        guard !hasSubmittedPassword, !isUnlockFlowPending, isScanning else { return }
        isUnlockFlowPending = true
        markAuthenticationPending()
        recognitionTimeoutTask?.cancel()
        recognitionTimeoutTask = nil
        Self.logger.info("Consecutive face match confirmed; beginning existing macOS credential flow")
        viewModel.show(.faceDetected, status: "Identity confirmed.")
        guard MacPermissions.accessibilityAuthorized else {
            Self.logger.error("Face matched, but Accessibility authorization is unavailable")
            finishScan(state: .permissionUnavailable, status: "Accessibility permission is unavailable.", detail: "Enable Mac Me In in System Settings → Privacy & Security → Accessibility before using automatic unlock.")
            return
        }
        guard CredentialVault.isSessionAuthorized else {
            Self.logger.error("Face matched, but the secure credential session is not authorized")
            finishScan(state: .permissionUnavailable, status: "Credential authorization is unavailable.", detail: "Authorize Mac Me In with Touch ID or your Mac login password while the desktop is available, then lock the Mac again.")
            return
        }
        Self.logger.info("Accessibility and in-memory credential authorization are available; waiting for loginwindow's secure password field")
        viewModel.show(.authenticating, status: "Authorizing secure credential access…")
        waitForSecurePasswordField(generation: scanGeneration, attemptsRemaining: 60)
    }

    /// Wake/loginwindow can take several seconds to expose its secure field to
    /// Accessibility. Keep this confirmed match alive while polling readiness;
    /// never read or inject the credential until the exact secure destination
    /// is verified. This is a bounded state check, not a blind delay.
    private func waitForSecurePasswordField(generation: UInt64, attemptsRemaining: Int) {
        guard scanGeneration == generation, isScanning, isUnlockFlowPending else { return }
        guard MacLockMonitor.isActuallyLocked() else {
            if attemptsRemaining > 0 {
                Self.logger.info("Session query is unlocked while waiting for loginwindow; keeping the confirmed face match pending (\(attemptsRemaining, privacy: .public) retries remaining)")
                scheduleSecureFieldReadinessCheck(generation: generation, attemptsRemaining: attemptsRemaining - 1)
                return
            }
            Self.logger.info("Session remained unlocked after wake; resuming face detection instead of stopping the camera")
            isUnlockFlowPending = false
            consecutiveMatchCount = 0
            candidateUsername = nil
            markFaceRecognitionActive()
            viewModel.show(.scanning, status: "Detecting your face…")
            return
        }
        guard MacPermissions.accessibilityAuthorized, CredentialVault.isSessionAuthorized else {
            Self.logger.error("Credential or Accessibility authorization changed before password submission")
            finishScan(
                state: .permissionUnavailable,
                status: "Automatic unlock authorization is unavailable.",
                detail: "Authorize Mac Me In with Touch ID or your Mac login password while the desktop is available, then lock the Mac again."
            )
            return
        }
        guard LockScreenPasswordFieldVerifier.isFocusedLockPasswordField() else {
            guard attemptsRemaining > 0 else {
                Self.logger.info("loginwindow did not expose the secure password field; resuming face detection without camera teardown")
                isUnlockFlowPending = false
                consecutiveMatchCount = 0
                candidateUsername = nil
                markFaceRecognitionActive()
                viewModel.show(.scanning, status: "Detecting your face…")
                return
            }
            scheduleSecureFieldReadinessCheck(generation: generation, attemptsRemaining: attemptsRemaining - 1)
            return
        }
        unlockReadinessTask = nil
        submitCredential(generation: generation)
    }

    private func scheduleSecureFieldReadinessCheck(generation: UInt64, attemptsRemaining: Int) {
        unlockReadinessTask?.cancel()
        unlockReadinessTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 250_000_000)
            guard !Task.isCancelled else { return }
            self?.waitForSecurePasswordField(generation: generation, attemptsRemaining: attemptsRemaining)
        }
    }

    private func submitCredential(generation: UInt64) {
        guard scanGeneration == generation, isScanning, isUnlockFlowPending else { return }
        guard MacLockMonitor.isActuallyLocked() else {
            Self.logger.info("Credential submission saw a transient unlocked session; returning to face detection without camera teardown")
            isUnlockFlowPending = false
            consecutiveMatchCount = 0
            candidateUsername = nil
            markFaceRecognitionActive()
            viewModel.show(.scanning, status: "Detecting your face…")
            return
        }
        guard MacPermissions.accessibilityAuthorized,
              CredentialVault.isSessionAuthorized,
              LockScreenPasswordFieldVerifier.isFocusedLockPasswordField() else {
            Self.logger.error("Secure destination or authorization changed immediately before credential retrieval")
            finishScan(
                state: .unlockUnavailable,
                status: "Automatic unlock was not completed.",
                detail: "The verified lock-screen password destination changed before submission."
            )
            return
        }

        do {
            var password = try CredentialVault.readPassword()
            defer { password.resetBytes(in: 0..<password.count) }
            guard MacLockMonitor.isActuallyLocked() else {
                Self.logger.info("Session changed during credential read; returning to face detection without camera teardown")
                isUnlockFlowPending = false
                consecutiveMatchCount = 0
                candidateUsername = nil
                markFaceRecognitionActive()
                viewModel.show(.scanning, status: "Detecting your face…")
                return
            }
            guard MacPermissions.accessibilityAuthorized,
                  LockScreenPasswordFieldVerifier.isFocusedLockPasswordField() else {
                if !MacLockMonitor.isActuallyLocked() {
                    Self.logger.info("Secure field disappeared during a transient session read; returning to face detection without camera teardown")
                    isUnlockFlowPending = false
                    consecutiveMatchCount = 0
                    candidateUsername = nil
                    viewModel.show(.scanning, status: "Detecting your face…")
                    return
                }
                finishScan(state: .unlockUnavailable, status: "Automatic unlock was not completed.", detail: "The lock screen changed before typing.")
                return
            }
            // Claim the one allowed injection only after the destination and
            // authorization checks pass. Once typing starts, this scan will
            // never automatically submit the stored password a second time.
            hasSubmittedPassword = true
            isUnlockFlowPending = false
            viewModel.beginPasswordSubmission()
            Self.logger.info("Verified loginwindow secure field; submitting the stored credential once")
            var isFirstPasswordBatch = true
            try PasswordKeystrokeInjector.typeAndSubmit(password) { [weak self] in
                guard let self, self.isScanning,
                      MacLockMonitor.isActuallyLocked(), MacPermissions.accessibilityAuthorized else { return false }
                let requireEmpty = isFirstPasswordBatch
                let destinationIsSafe = LockScreenPasswordFieldVerifier.isFocusedLockPasswordField(
                    requireEmpty: requireEmpty
                )
                isFirstPasswordBatch = false
                return destinationIsSafe
            }
            viewModel.show(.authenticating, status: "Waiting for macOS to confirm the session state…")
            waitForConfirmedUnlock()
        } catch {
            if let vaultError = error as? CredentialVaultError,
               vaultError.isTemporaryKeychainUnavailable {
                Self.logger.info("Keychain is temporarily unavailable after wake; keeping camera and recognition active for a retry: \(vaultError.localizedDescription, privacy: .public)")
                isUnlockFlowPending = false
                consecutiveMatchCount = 0
                candidateUsername = nil
                markFaceRecognitionActive()
                viewModel.show(.scanning, status: "Waiting for secure credential access…")
                return
            }
            if !MacLockMonitor.isActuallyLocked() {
                Self.logger.info("Credential flow observed a transient unlocked session (\(error.localizedDescription, privacy: .public)); returning to face detection")
                isUnlockFlowPending = false
                consecutiveMatchCount = 0
                candidateUsername = nil
                viewModel.show(.scanning, status: "Detecting your face…")
                return
            }
            finishScan(state: .unlockUnavailable, status: "Automatic unlock was not completed.", detail: "\(error.localizedDescription)")
        }
    }

    private func waitForConfirmedUnlock() {
        guard isScanning, hasSubmittedPassword else { return }
        guard !isSessionUnlockConfirmed() else {
            Self.logger.info("Verified macOS unlock event received after credential submission; stopping camera")
            screenUnlocked()
            return
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) { [weak self] in
            self?.waitForConfirmedUnlock()
        }
    }

    private func finishScan(state: RecognitionViewModel.State, status: String, detail: String?) {
        let timestamp = diagnosticTimestamp()
        Self.logger.info("[\(timestamp, privacy: .public)] Scan ended with state: \(String(describing: state), privacy: .public); reason: \(detail ?? "none", privacy: .public); sessionLocked: \(MacLockMonitor.isActuallyLocked(), privacy: .public); lifecycle: \(self.isSessionUnlockConfirmed() ? "unlocked" : "not-confirmed-unlocked", privacy: .public)")
        scanGeneration &+= 1
        unlockReadinessTask?.cancel()
        unlockReadinessTask = nil
        isUnlockFlowPending = false
        recognitionTimeoutTask?.cancel()
        recognitionTimeoutTask = nil
        stopScannerOnly(reason: "scan finished with state \(state)")
        isScanning = false
        viewModel.show(state, status: status, detail: detail)
        if state == .timeout {
            timeoutDismissTask?.cancel()
            timeoutDismissTask = Task { [weak self] in
                try? await Task.sleep(nanoseconds: 5_000_000_000)
                guard !Task.isCancelled, let self,
                      self.viewModel.state == .timeout,
                      !self.isScanning else { return }
                self.timeoutDismissTask = nil
                self.onDismissLockOverlay()
            }
        } else if state == .unlockUnavailable {
            let terminalGeneration = scanGeneration
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.20) { [weak self] in
                guard let self,
                      self.scanGeneration == terminalGeneration,
                      self.viewModel.state == .timeout || self.viewModel.state == .unlockUnavailable,
                      !self.isScanning else { return }
                self.onDismissLockOverlay()
            }
        }
        if (state == .timeout || state == .retry),
           AppSettings.bool(AppSettings.autoRetryOnce, default: true),
           !hasAutomaticallyRetried,
           !hasSubmittedPassword,
           MacLockMonitor.isActuallyLocked() {
            let retryGeneration = scanGeneration
            automaticRetryTask?.cancel()
            automaticRetryTask = Task { [weak self] in
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                guard !Task.isCancelled,
                      let self,
                      self.scanGeneration == retryGeneration,
                      self.viewModel.state == state,
                      !self.isScanning,
                      !self.hasSubmittedPassword,
                      MacLockMonitor.isActuallyLocked() else { return }
                self.automaticRetryTask = nil
                self.hasAutomaticallyRetried = true
                Self.logger.info("Starting the single configured automatic retry after a scan timeout or camera interruption")
                self.startScanForLockedScreen()
            }
        }
        if (state == .timeout || state == .retry),
           AppSettings.bool(AppSettings.showFailureNotifications, default: true) {
            SettingsNotifications.postIfAuthorized(
                title: "Face Unlock needs another try",
                body: status
            )
        }
    }

    private func stopScan(reason: String = "unspecified") {
        Self.logger.info("[\(self.diagnosticTimestamp(), privacy: .public)] Camera teardown requested by stopScan: \(reason, privacy: .public)")
        automaticRetryTask?.cancel()
        automaticRetryTask = nil
        scanGeneration &+= 1
        unlockReadinessTask?.cancel()
        unlockReadinessTask = nil
        isUnlockFlowPending = false
        recognitionTimeoutTask?.cancel()
        recognitionTimeoutTask = nil
        timeoutDismissTask?.cancel()
        timeoutDismissTask = nil
        stopScannerOnly(reason: reason)
        isScanning = false
        consecutiveMatchCount = 0
        candidateUsername = nil
    }

    private func stopScannerOnly(reason: String = "unspecified") {
        guard let serviceToStop = service else { return }
        service = nil
        isStoppingService = true
        Self.logger.info("[\(self.diagnosticTimestamp(), privacy: .public)] Beginning recognition teardown: \(reason, privacy: .public); waiting for camera and ArcFace process acknowledgements")
        serviceToStop.stop { [weak self] in
            guard let self else { return }
            self.isStoppingService = false
            Self.logger.info("Previous camera and recognition process fully stopped")
            guard self.scanRequestedWhileStopping else { return }
            self.scanRequestedWhileStopping = false
            guard MacLockMonitor.isActuallyLocked() else { return }
            self.startScanForLockedScreen()
        }
    }
}
