import OSLog
import UserNotifications

enum SettingsNotifications {
    private static let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "Mac-Me-In",
        category: "SettingsNotifications"
    )

    static func postIfAuthorized(title: String, body: String) {
        let center = UNUserNotificationCenter.current()
        center.getNotificationSettings { settings in
            guard settings.authorizationStatus == .authorized else { return }
            let content = UNMutableNotificationContent()
            content.title = title
            content.body = body
            content.sound = .default
            let request = UNNotificationRequest(
                identifier: UUID().uuidString,
                content: content,
                trigger: nil
            )
            center.add(request) { error in
                if let error {
                    logger.error("Could not deliver a settings notification: \(error.localizedDescription, privacy: .public)")
                }
            }
        }
    }
}
