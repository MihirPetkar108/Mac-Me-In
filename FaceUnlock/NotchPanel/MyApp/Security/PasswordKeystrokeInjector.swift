import ApplicationServices
import CoreGraphics
import Foundation

enum PasswordKeystrokeInjector {
    enum InjectionError: LocalizedError {
        case accessibilityDenied
        case invalidUTF8
        case eventCreationFailed
        case destinationChanged

        var errorDescription: String? {
            switch self {
            case .accessibilityDenied: return "Accessibility permission is unavailable."
            case .invalidUTF8: return "The saved password could not be decoded."
            case .eventCreationFailed: return "macOS did not accept the keyboard events."
            case .destinationChanged: return "The lock-screen password field changed during typing."
            }
        }
    }

    /// Call only after a fresh lock-state and focused-loginwindow-field check.
    /// No field-clearing shortcuts are sent; uncertain focus must fall back.
    static func typeAndSubmit(_ bytes: Data, guardCanContinue: () -> Bool) throws {
        guard AXIsProcessTrusted() else { throw InjectionError.accessibilityDenied }
        guard let text = String(data: bytes, encoding: .utf8), !text.isEmpty else {
            throw InjectionError.invalidUTF8
        }
        let source = CGEventSource(stateID: .hidSystemState)
        let utf16 = Array(text.utf16)
        try utf16.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress else { throw InjectionError.invalidUTF8 }
            var start = 0
            while start < buffer.count {
                guard guardCanContinue() else { throw InjectionError.destinationChanged }
                var end = min(start + 16, buffer.count)
                if end < buffer.count, (0xD800...0xDBFF).contains(buffer[end - 1]) { end -= 1 }
                guard let down = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: true),
                      let up = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: false) else {
                    throw InjectionError.eventCreationFailed
                }
                down.keyboardSetUnicodeString(stringLength: end - start, unicodeString: base.advanced(by: start))
                up.keyboardSetUnicodeString(stringLength: end - start, unicodeString: base.advanced(by: start))
                down.post(tap: .cghidEventTap)
                Thread.sleep(forTimeInterval: 0.006)
                up.post(tap: .cghidEventTap)
                Thread.sleep(forTimeInterval: 0.006)
                start = end
            }
        }
        guard guardCanContinue() else { throw InjectionError.destinationChanged }
        guard let returnDown = CGEvent(keyboardEventSource: source, virtualKey: 0x24, keyDown: true),
              let returnUp = CGEvent(keyboardEventSource: source, virtualKey: 0x24, keyDown: false) else {
            throw InjectionError.eventCreationFailed
        }
        returnDown.post(tap: .cghidEventTap)
        Thread.sleep(forTimeInterval: 0.012)
        returnUp.post(tap: .cghidEventTap)
    }
}
