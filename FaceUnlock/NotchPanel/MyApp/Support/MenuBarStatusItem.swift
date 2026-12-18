import AppKit
import OSLog
import SwiftUI

@MainActor
final class MenuBarStatusItem {
    private weak var appDelegate: AppDelegate?
    private let statusItem: NSStatusItem
    private let sessionStatusItem: NSMenuItem
    private let settingsMenuItem: NSMenuItem

    init(appDelegate: AppDelegate) {
        self.appDelegate = appDelegate
        statusItem = NSStatusBar.system.statusItem(withLength: 24)
        sessionStatusItem = NSMenuItem(title: "Session Locked", action: nil, keyEquivalent: "")
        settingsMenuItem = NSMenuItem()
        let settingsLinkView = NSHostingView(
            rootView: SettingsMenuItemView(menuItem: settingsMenuItem)
        )
        settingsLinkView.frame = NSRect(x: 0, y: 0, width: 190, height: 24)
        settingsMenuItem.view = settingsLinkView

        if let button = statusItem.button {
            let symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 20, weight: .regular)
            button.image = NSImage(
                systemSymbolName: "faceid",
                accessibilityDescription: "Mac Me In"
            )?.withSymbolConfiguration(symbolConfiguration)
            button.image?.isTemplate = true
            button.imageScaling = .scaleProportionallyUpOrDown
            button.frame = NSRect(x: 0, y: 0, width: 15, height: 15)
            button.toolTip = "Mac Me In"
        }

        let menu = NSMenu()
        sessionStatusItem.action = #selector(AppDelegate.sessionStatusSelected(_:))
        menu.addItem(sessionStatusItem)
        menu.addItem(.separator())
        menu.addItem(settingsMenuItem)
        menu.addItem(NSMenuItem(
            title: "Quit Mac Me In",
            action: #selector(AppDelegate.quitFromMenu(_:)),
            keyEquivalent: "q"
        ))
        menu.items.forEach { $0.target = appDelegate }
        statusItem.menu = menu
    }

    func update(sessionTitle: String) {
        sessionStatusItem.title = sessionTitle
    }

    func remove() {
        NSStatusBar.system.removeStatusItem(statusItem)
    }
}

@MainActor
enum SettingsWindowActivation {
    static let windowIdentifier = NSUserInterfaceItemIdentifier("MacMeIn.SettingsWindow")
    static let settingsRequested = Notification.Name("MacMeIn.SettingsRequested")

    private static let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "Mac-Me-In",
        category: "SettingsWindow"
    )
    private static var isFocusRequestPending = false

    static func requestFocus() {
        NotificationCenter.default.post(name: settingsRequested, object: nil)
        guard !isFocusRequestPending else { return }
        NSApp.setActivationPolicy(.regular)
        isFocusRequestPending = true
        focusExistingWindow(attemptsRemaining: 20)
    }

    static func settingsWindowDidClose() {
        isFocusRequestPending = false
        NSApp.setActivationPolicy(.accessory)
    }

    private static func focusExistingWindow(attemptsRemaining: Int) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) {
            MainActor.assumeIsolated {
                guard isFocusRequestPending else { return }
                NSApp.activate(ignoringOtherApps: true)
                guard let window = NSApp.windows.first(where: { $0.identifier == windowIdentifier }) else {
                    retryOrLog("The SwiftUI Settings window did not appear.", attemptsRemaining: attemptsRemaining)
                    return
                }

                if window.isMiniaturized {
                    window.deminiaturize(nil)
                }
                window.orderFrontRegardless()
                window.makeKeyAndOrderFront(nil)
                NSApp.activate(ignoringOtherApps: true)

                guard NSApp.isActive, NSApp.keyWindow === window, !window.isMiniaturized else {
                    retryOrLog("The Settings window could not become the active key window.", attemptsRemaining: attemptsRemaining)
                    return
                }
                isFocusRequestPending = false
            }
        }

    }

    private static func retryOrLog(_ message: String, attemptsRemaining: Int) {
        guard attemptsRemaining > 0 else {
            isFocusRequestPending = false
            logger.error("\(message, privacy: .public)")
            return
        }
        focusExistingWindow(attemptsRemaining: attemptsRemaining - 1)
    }
}

private struct SettingsMenuItemView: View {
    let menuItem: NSMenuItem
    @State private var isHovered = false

    var body: some View {
        SettingsLink {
            Label("Settings…", systemImage: "gearshape")
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 12)
                .frame(height: 24)
                .background(
                    isHovered ? Color(nsColor: .controlAccentColor) : .clear,
                    in: RoundedRectangle(cornerRadius: 8)
                )
                .foregroundStyle(isHovered ? Color.white : Color.primary)
                .contentShape(Rectangle())
                .padding(.horizontal, 5)
        }
        .simultaneousGesture(
            TapGesture().onEnded {
                let menu = menuItem.menu
                DispatchQueue.main.async {
                    menu?.cancelTracking()
                    SettingsWindowActivation.requestFocus()
                }
            }
        )
        .buttonStyle(.plain)
        .onHover { isHovered = $0 }
    }
}
