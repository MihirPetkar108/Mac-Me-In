import Combine
import Foundation
import OSLog

@MainActor
final class RecognitionViewModel: ObservableObject {
    private static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "Mac-Me-In", category: "RecognitionViewModel")
    enum State: Equatable {
        case idle
        case locked
        case wakeDetected
        case cameraInitializing
        case scanning
        case faceDetected
        case verifying
        case faceConfirmed
        case authorizing
        case authenticating
        case unlocking
        case success
        case failure
        case timeout
        case retry
        case permissionUnavailable
        case unlockUnavailable
        case unlocked
        case notchContracting
    }

    @Published private(set) var state: State = .idle
    @Published private(set) var status = "Face unlock is ready."
    @Published private(set) var detail: String?
    @Published private(set) var recognizedUsername: String?
    @Published private(set) var faceFeedbackID = 0
    @Published private(set) var passwordSubmissionStartedAt: Date?
    private(set) var authenticationAttemptID = "none"

    var onUnlockAnimationCompleted: (() -> Void)?

    func beginAuthenticationAttempt() {
        authenticationAttemptID = UUID().uuidString
        recognizedUsername = nil
        passwordSubmissionStartedAt = nil
        // Feedback belongs to this scan. A stale nonzero value would make a
        // newly presented Face ID view replay the previous scan's head shake.
        faceFeedbackID = 0
        Self.logger.info("[\(self.authenticationAttemptID, privacy: .public)] RecognitionViewModel attempt started")
    }

    func beginPasswordSubmission() {
        passwordSubmissionStartedAt = Date()
        show(.unlocking, status: "Submitting the authorized credential…")
    }

    func setRecognizedUsername(_ username: String) {
        recognizedUsername = username
    }

    func show(_ state: State, status: String, detail: String? = nil) {
        let previousState = self.state
        self.state = state
        self.status = status
        self.detail = detail
        Self.logger.info("[\(self.authenticationAttemptID, privacy: .public)] RecognitionViewModel state: \(String(describing: previousState), privacy: .public) -> \(String(describing: state), privacy: .public)")
    }

    func unlockAnimationCompleted() {
        onUnlockAnimationCompleted?()
    }

    func signalUnrecognizedFace() {
        faceFeedbackID &+= 1
    }
}
