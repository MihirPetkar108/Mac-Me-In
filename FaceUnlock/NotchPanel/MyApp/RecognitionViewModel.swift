import Combine

@MainActor
final class RecognitionViewModel: ObservableObject {

    @Published var verifiedUsername: String?
    @Published private(set) var status = "Initializing"
    @Published private(set) var errorMessage: String?

    func setStatus(_ status: String) {
        guard verifiedUsername == nil else { return }
        self.status = status
        errorMessage = nil
    }

    func setError(_ message: String) {
        guard verifiedUsername == nil else { return }
        status = "Authentication Failed"
        errorMessage = message
    }

    func setVerifiedUsernameOnce(_ username: String?) {
        guard verifiedUsername == nil, let username else { return }
        verifiedUsername = username
        status = "Verified"
        errorMessage = nil
    }
}
