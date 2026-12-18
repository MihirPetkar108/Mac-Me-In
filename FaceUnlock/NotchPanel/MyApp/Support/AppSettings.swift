import Foundation

enum AppSettings {
    static let launchAtLogin = "launchAtLogin"
    static let triggerOnWake = "triggerOnWake"
    static let triggerOnLock = "triggerOnLock"
    static let retryOnNotchHover = "retryOnNotchHover"
    static let autoRetryOnce = "autoRetryOnce"
    static let hapticFeedback = "hapticFeedback"
    static let playSoundOnUnlock = "playSoundOnUnlock"
    static let faceDetectionDuration = "faceDetectionDuration"
    static let displayOn = "displayOn"
    static let showUnlockNotifications = "showUnlockNotifications"
    static let showFailureNotifications = "showFailureNotifications"
    static let matchConfidence = "matchConfidence"
    static let livenessDetection = "livenessDetection"
    static let defaultCameraDevice = "defaultCameraDevice"
    static let builtInDisplayCameraDevice = "builtInDisplayCameraDevice"
    static let externalDisplayCameraDevice = "externalDisplayCameraDevice"
    static let showAnimation = "showAnimation"
    static let animationStyle = "animationStyle"
    static let showGreeting = "showGreeting"

    static let lessStrictMatchConfidence = 0.60
    static let defaultMatchConfidence = 0.65
    static let moreStrictMatchConfidence = 0.70

    static func bool(_ key: String, default defaultValue: Bool = false) -> Bool {
        UserDefaults.standard.object(forKey: key) as? Bool ?? defaultValue
    }

    static func matchConfidenceThreshold(default defaultValue: Double = defaultMatchConfidence) -> Double {
        let value = UserDefaults.standard.object(forKey: matchConfidence) as? Double
        return min(max(value ?? defaultValue, lessStrictMatchConfidence), moreStrictMatchConfidence)
    }

    static func duration(default defaultValue: Double = 5) -> Double {
        let value = UserDefaults.standard.object(forKey: faceDetectionDuration) as? Double
        return min(max(value ?? defaultValue, 2), 10)
    }
}

enum UnlockAnimationStyle: String, CaseIterable, Identifiable, Equatable {
    case minimal
    case original

    var id: String { rawValue }

    var title: String {
        switch self {
        case .minimal: "Minimal"
        case .original: "Original"
        }
    }
}
