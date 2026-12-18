import ApplicationServices
import AppKit

enum LockScreenPasswordFieldVerifier {
    /// Fails closed unless Accessibility exposes a focused secure field owned
    /// by loginwindow. AX availability is not guaranteed on every lock screen.
    static func isFocusedLockPasswordField(requireEmpty: Bool = true) -> Bool {
        guard MacPermissions.accessibilityAuthorized, MacLockMonitor.isActuallyLocked() else { return false }
        let system = AXUIElementCreateSystemWide()
        var focusedValue: CFTypeRef?
        guard AXUIElementCopyAttributeValue(system, kAXFocusedUIElementAttribute as CFString, &focusedValue) == .success,
              let focusedValue,
              CFGetTypeID(focusedValue) == AXUIElementGetTypeID() else { return false }
        let focused = unsafeBitCast(focusedValue, to: AXUIElement.self)

        var roleValue: CFTypeRef?
        guard AXUIElementCopyAttributeValue(focused, kAXRoleAttribute as CFString, &roleValue) == .success,
              let role = roleValue as? String,
              role == (kAXTextFieldRole as String) else { return false }

        var subroleValue: CFTypeRef?
        guard AXUIElementCopyAttributeValue(focused, kAXSubroleAttribute as CFString, &subroleValue) == .success,
              let subrole = subroleValue as? String,
              subrole == "AXSecureTextField" else { return false }

        var processID: pid_t = 0
        guard AXUIElementGetPid(focused, &processID) == .success,
              NSRunningApplication(processIdentifier: processID)?.bundleIdentifier == "com.apple.loginwindow" else {
            return false
        }

        if requireEmpty {
            // Never append a stored password to user input. If macOS does not
            // expose the secure field's empty value, fail closed to manual entry.
            var value: CFTypeRef?
            guard AXUIElementCopyAttributeValue(focused, kAXValueAttribute as CFString, &value) == .success,
                  let text = value as? String, text.isEmpty else { return false }
        }
        return true
    }
}
