import AVFoundation
import ApplicationServices
import AppKit
import OSLog

enum MacPermissions {
    private static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "Mac-Me-In", category: "Permissions")
    private static let setupStartedKey = "FaceUnlock.SetupStarted"
    private static let setupCompleteKey = "FaceUnlock.SetupComplete"
    private static let setupRollbackFailedKey = "FaceUnlock.SetupRollbackFailed"
    private static let setupStateInitializedKey = "FaceUnlock.SetupStateInitialized"

    static var setupNeedsRecovery: Bool {
        let defaults = UserDefaults.standard
        return !defaults.bool(forKey: setupCompleteKey)
            && (defaults.bool(forKey: setupStartedKey) || !defaults.bool(forKey: setupStateInitializedKey))
    }

    static var setupIsComplete: Bool {
        UserDefaults.standard.bool(forKey: setupCompleteKey)
    }

    static var setupRollbackFailed: Bool {
        UserDefaults.standard.bool(forKey: setupRollbackFailedKey)
    }

    static func beginSetup() {
        UserDefaults.standard.set(true, forKey: setupStartedKey)
        UserDefaults.standard.set(false, forKey: setupCompleteKey)
        UserDefaults.standard.set(true, forKey: setupStateInitializedKey)
    }

    static func completeSetup() {
        UserDefaults.standard.set(true, forKey: setupCompleteKey)
        UserDefaults.standard.set(false, forKey: setupStartedKey)
        UserDefaults.standard.set(false, forKey: setupRollbackFailedKey)
        UserDefaults.standard.set(true, forKey: setupStateInitializedKey)
    }

    static func markSetupRolledBack() {
        UserDefaults.standard.set(false, forKey: setupStartedKey)
        UserDefaults.standard.set(false, forKey: setupCompleteKey)
        UserDefaults.standard.set(false, forKey: setupRollbackFailedKey)
        UserDefaults.standard.set(true, forKey: setupStateInitializedKey)
    }

    static func recordSetupRollbackFailure() {
        UserDefaults.standard.set(true, forKey: setupRollbackFailedKey)
    }

    /// TCC doesn't expose an API for an app to revoke its own grants. Use the
    /// system's documented, bundle-scoped reset command so only this app's
    /// Camera and Accessibility decisions are cleared.
    @discardableResult
    static func resetSetupPermissions() -> Bool {
        guard let bundleID = Bundle.main.bundleIdentifier, !bundleID.isEmpty else { return false }
        let accessibilityReset = reset(service: "Accessibility", bundleID: bundleID)
        let cameraReset = reset(service: "Camera", bundleID: bundleID)
        return accessibilityReset && cameraReset
    }

    private static func reset(service: String, bundleID: String) -> Bool {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/tccutil")
        process.arguments = ["reset", service, bundleID]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
            process.waitUntilExit()
            return process.terminationStatus == 0
        } catch {
            return false
        }
    }

    static var cameraAuthorizationStatus: AVAuthorizationStatus {
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        logger.info("Camera authorization status: \(cameraStatusName(status), privacy: .public); bundle: \(Bundle.main.bundleIdentifier ?? "missing", privacy: .public)")
        return status
    }

    static var cameraAuthorized: Bool {
        cameraAuthorizationStatus == .authorized
    }

    static func cameraStatusName(_ status: AVAuthorizationStatus = AVCaptureDevice.authorizationStatus(for: .video)) -> String {
        switch status {
        case .notDetermined: "notDetermined"
        case .restricted: "restricted"
        case .denied: "denied"
        case .authorized: "authorized"
        @unknown default: "unknown (\(status.rawValue))"
        }
    }

    static func cameraPermissionGuidance(for status: AVAuthorizationStatus = AVCaptureDevice.authorizationStatus(for: .video)) -> String {
        switch status {
        case .notDetermined:
            "Camera permission hasn’t been requested yet. Allow it here while you’re signed in; macOS won’t show the permission prompt on the lock screen."
        case .denied:
            "Camera access is denied for this app identity. Open System Settings → Privacy & Security → Camera and enable Mac Me In. After an app rebuild, an ad-hoc signature can make macOS treat it as a new app."
        case .restricted:
            "Camera access is restricted by macOS or device management. Change the restriction before using Face Unlock."
        case .authorized:
            "Camera access is ready. Mac Me In will start the camera when the screen locks."
        @unknown default:
            "macOS returned an unrecognized camera permission state. Check Camera settings before locking your Mac."
        }
    }

    static func requestCameraAccess() async -> Bool {
        guard !MacLockMonitor.isActuallyLocked() else {
            logger.error("Refusing to request Camera authorization while macOS reports the session locked")
            return false
        }
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        logger.info("Camera permission request considered while signed in; current status: \(cameraStatusName(status), privacy: .public)")
        guard status == .notDetermined else {
            logger.info("No camera prompt issued because the status is already \(cameraStatusName(status), privacy: .public)")
            return status == .authorized
        }
        let granted = await AVCaptureDevice.requestAccess(for: .video)
        let updatedStatus = AVCaptureDevice.authorizationStatus(for: .video)
        logger.info("Camera permission request finished; granted: \(granted, privacy: .public), status: \(cameraStatusName(updatedStatus), privacy: .public)")
        return granted && updatedStatus == .authorized
    }

    static var accessibilityAuthorized: Bool {
        AXIsProcessTrusted()
    }

    /// Ask macOS to present its Accessibility consent prompt. macOS itself
    /// opens System Settings only if the user chooses that action in the
    /// prompt; the app must not launch Settings in parallel.
    @discardableResult
    static func requestAccessibilityAccess() -> Bool {
        guard !MacLockMonitor.isActuallyLocked() else {
            logger.error("Refusing to request Accessibility authorization while macOS reports the session locked")
            return false
        }
        guard !AXIsProcessTrusted() else { return true }

        let promptKey = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        let options = [promptKey: true] as CFDictionary
        logger.info("Requesting macOS Accessibility consent prompt for bundle: \(Bundle.main.bundleIdentifier ?? "missing", privacy: .public)")
        return AXIsProcessTrustedWithOptions(options)
    }

    static func openCameraSettings() {
        openSettings("x-apple.systempreferences:com.apple.preference.security?Privacy_Camera")
    }

    private static func openSettings(_ value: String) {
        guard let url = URL(string: value) else { return }
        NSWorkspace.shared.open(url)
    }
}
