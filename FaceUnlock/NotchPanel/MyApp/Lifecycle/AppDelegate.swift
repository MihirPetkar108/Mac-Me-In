import AVFoundation
import AppKit
import Combine
import CoreGraphics
@preconcurrency import LocalAuthentication
import OSLog
import QuartzCore
import SwiftUI

private enum NotchLifecycleState: String {
    case expanded
    case contracting
    case compact
    case expanding
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, ObservableObject {
    private static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "Mac-Me-In", category: "AppLifecycle")
    private var notchWindow: AnimatedNotchPanel?
    private var notchHostingView: NSHostingView<AnyView>?
    private var compactNotchFrame: NSRect = .zero
    private var minimalCompactNotchFrame: NSRect = .zero
    private var minimalNotchFrame: NSRect = .zero
    private var expandedNotchFrame: NSRect = .zero
    private var registrationNotchWindow: AnimatedNotchPanel?
    private var registrationCompactFrame: NSRect = .zero
    private var registrationViewModel: RegistrationViewModel?
    private var setupViewModel: UnlockSetupViewModel?
    private var isSetupIntroAnimating = false
    private var measuredSetupContentHeight: CGFloat?
    private var lockMonitor: MacLockMonitor?
    private var unlockCoordinator: UnlockCoordinator?
    private var isLockPanelDelegated = false
    private var isLockOverlayVisible = false
    private var lockOverlayTransitionGeneration: UInt64 = 0
    private var isAnimationPreviewVisible = false
    private var animationPreviewGeneration: UInt64 = 0
    private var animationPreviewTask: Task<Void, Never>?
    private var animationPreviewViewModel: RecognitionViewModel?
    private var animationPreviewReturnFrame: NSRect = .zero
    private var notchLifecycleState: NotchLifecycleState = .compact
    private var wakeCycleID = 0
    private var lifecycleGeneration: UInt64 = 0
    private var scheduledScanGeneration: UInt64 = 0
    private var notchPanelCreationCount = 0
    private var workspaceSleepObserver: NSObjectProtocol?
    private var settingsDefaultsObserver: NSObjectProtocol?
    private var lastDisplayPreference: String?
    private var globalMouseMonitor: Any?
    private var isPointerOverCompactNotch = false
    private var credentialAuthorizationInFlight = false
    private let lockedScreenExpansionDelay: TimeInterval = 0.30
    private let recognitionViewModel = RecognitionViewModel()
    private var menuBarStatusItem: MenuBarStatusItem?
    @Published private(set) var isAppSessionUnlocked = false
    @Published private(set) var sessionStatusTitle = "Session Locked"
    @Published private(set) var faceIdentityRevision = 0

    private var selectedUnlockAnimationStyle: UnlockAnimationStyle {
        UnlockAnimationStyle(
            rawValue: UserDefaults.standard.string(forKey: AppSettings.animationStyle) ?? ""
        ) ?? .original
    }

    private var lockOverlayFrame: NSRect {
        selectedUnlockAnimationStyle == .minimal ? minimalNotchFrame : expandedNotchFrame
    }

    private var lockOverlayCompactFrame: NSRect {
        selectedUnlockAnimationStyle == .minimal ? minimalCompactNotchFrame : compactNotchFrame
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        Self.logger.info("Application launched; initializing Face Unlock")
        NSApp.setActivationPolicy(.accessory)
        menuBarStatusItem = MenuBarStatusItem(appDelegate: self)
        ensureLockMonitor()
        registerImmediateSleepObserver()
        observeSettingsChanges()
        updateMenuBarStatus(for: lockMonitor?.lifecycle ?? .unlocked)
        if MacPermissions.setupNeedsRecovery {
            rollbackIncompleteSetup()
        }

        if MacPermissions.setupIsComplete && LocalFaceStore.hasCompletedEnrollment() {
            Self.logger.info("Setup and face enrollment are complete; preparing lock monitoring")
            prepareUnlockMonitoring()
            authenticateFromMenu(nil)
        } else {
            Self.logger.info("Setup or face enrollment is incomplete; presenting setup")
            showUnlockSetupExperience()
        }
    }

    private func registerImmediateSleepObserver() {
        workspaceSleepObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.willSleepNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                Self.logger.info("Immediate will-sleep panel teardown received")
                self.hideLockOverlay(reason: "system sleep")
            }
        }
    }

    private func observeSettingsChanges() {
        lastDisplayPreference = UserDefaults.standard.string(forKey: AppSettings.displayOn) ?? "Built-in Display"
        settingsDefaultsObserver = NotificationCenter.default.addObserver(
            forName: UserDefaults.didChangeNotification,
            object: UserDefaults.standard,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.applySettingsChanges()
            }
        }
    }

    private func applySettingsChanges() {
        let displayPreference = UserDefaults.standard.string(forKey: AppSettings.displayOn) ?? "Built-in Display"
        if displayPreference != lastDisplayPreference {
            lastDisplayPreference = displayPreference
            refreshNotchDisplay()
        }
    }

    private func refreshNotchDisplay() {
        cancelAnimationPreview()
        guard let panel = notchWindow, let screen = faceUnlockScreen else { return }
        updateNotchFrames(for: screen)
        let visibleFrame = lockOverlayFrame
        panel.restingOrigin = visibleFrame.origin
        panel.cancelAnimationsAndSetFrame(isLockOverlayVisible ? visibleFrame : compactNotchFrame)
        if isLockOverlayVisible {
            panel.orderFrontRegardless()
        }
    }

    private func updateNotchFrames(for screen: NSScreen) {
        let notch = notchGeometry(for: screen)
        let width = max(notch.width + 78, LockScreenNotchView.preferredSize.width)
        let height = max(LockScreenNotchView.preferredSize.height, screen.safeAreaInsets.top + 182)
        let minimalWidth = max(notch.width + 90, 120)
        let minimalHeight = max(screen.safeAreaInsets.top, 44)
        let compactWidth = notch.width + 32
        let compactHeight = max(screen.safeAreaInsets.top + 16, 64)
        minimalCompactNotchFrame = NSRect(
            x: notch.centerX - compactWidth / 2,
            y: topAnchoredY(screen: screen, height: minimalHeight),
            width: compactWidth,
            height: minimalHeight
        )
        compactNotchFrame = NSRect(
            x: notch.centerX - compactWidth / 2,
            y: topAnchoredY(screen: screen, height: compactHeight),
            width: compactWidth,
            height: compactHeight
        )
        minimalNotchFrame = NSRect(
            x: notch.centerX - minimalWidth / 2,
            y: topAnchoredY(screen: screen, height: minimalHeight),
            width: minimalWidth,
            height: minimalHeight
        )
        expandedNotchFrame = NSRect(
            x: notch.centerX - width / 2,
            y: topAnchoredY(screen: screen, height: height),
            width: width,
            height: height
        )
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        // Setup/registration panels are transient. The lock monitor must stay
        // alive after they close so it can observe lock and wake transitions.
        false
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows _: Bool) -> Bool {
        sender.activate(ignoringOtherApps: true)
        return true
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        Self.logger.info("Application became active; refreshing permissions and lock state")
        // TCC changes are applied by macOS when the user returns from Settings.
        // Requery the live trust API; opening Settings by itself grants nothing.
        setupViewModel?.refreshPermissions()
        lockMonitor?.recheckCurrentState()
    }

    @objc func quitFromMenu(_ sender: Any?) {
        NSApp.terminate(sender)
    }

    @objc func authenticateFromMenu(_ sender: Any?) {
        guard !credentialAuthorizationInFlight else { return }
        guard !isAppSessionUnlocked else { return }
        if CredentialVault.isSessionAuthorized {
            isAppSessionUnlocked = true
            updateMenuBarStatus(for: lockMonitor?.lifecycle ?? .unlocked)
            return
        }

        credentialAuthorizationInFlight = true
        sessionStatusTitle = "Authenticating…"
        menuBarStatusItem?.update(sessionTitle: sessionStatusTitle)
        Self.logger.info("User-presence authorization requested from the menu bar")
        Task { [weak self] in
            defer {
                self?.credentialAuthorizationInFlight = false
            }
            do {
                try await CredentialVault.authorizeSession(
                    reason: "Mac Me In is trying to Authenticate to set up or use Mac Me In"
                )
                guard let self else { return }
                self.isAppSessionUnlocked = true
                self.updateMenuBarStatus(for: self.lockMonitor?.lifecycle ?? .unlocked)
                Self.logger.info("User-presence authorization from the menu bar succeeded; lock-screen recognition is now enabled")
                if MacLockMonitor.isActuallyLocked(),
                   AppSettings.bool(AppSettings.triggerOnLock, default: true) {
                    self.scheduleLockedScan(retriesRemaining: 3)
                }
            } catch {
                guard let self else { return }
                self.updateMenuBarStatus(for: self.lockMonitor?.lifecycle ?? .unlocked)
                Self.logger.error("User-presence authorization from the menu bar failed: \(error.localizedDescription, privacy: .public)")
                if self.isAuthenticationCancellation(error) {
                    Self.logger.info("User-presence authorization was cancelled")
                } else {
                    self.presentMenuAuthenticationError(error)
                }
            }
        }
    }

    @objc func sessionStatusSelected(_ sender: Any?) {
        guard isAppSessionUnlocked || CredentialVault.isSessionAuthorized else {
            authenticateFromMenu(sender)
            return
        }
        lockAppSession()
    }

    private func lockAppSession() {
        lifecycleGeneration &+= 1
        scheduledScanGeneration = lifecycleGeneration
        isAppSessionUnlocked = false
        CredentialVault.lockSession()
        unlockCoordinator?.sessionAuthorizationRevoked()
        hideLockOverlay(reason: "Mac Me In session locked")
        updateMenuBarStatus(for: lockMonitor?.lifecycle ?? .unlocked)
        Self.logger.info("Mac Me In session authorization revoked; Face Unlock is disabled")
    }

    private func isAuthenticationCancellation(_ error: Error) -> Bool {
        guard let error = error as? LAError else { return false }
        return [.userCancel, .systemCancel, .appCancel].contains(error.code)
    }

    private func presentMenuAuthenticationError(_ error: Error) {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "Authentication failed"
        alert.informativeText = error.localizedDescription
        alert.addButton(withTitle: "OK")
        alert.runModal()
    }

    private func showRegistrationExperience(
        username: String = "",
        profileID: String? = nil,
        replacingExistingIdentity: Bool = false,
        reusing panel: AnimatedNotchPanel? = nil,
        compact: NSRect? = nil,
        startingFrame: NSRect? = nil,
        onFinished: @escaping (String) -> Void
    ) {
        let viewModel = RegistrationViewModel(
            username: username,
            profileID: profileID,
            replacesExistingIdentity: replacingExistingIdentity,
            onFinished: onFinished
        )
        registrationViewModel = viewModel
        showRegistrationNotch(
            viewModel: viewModel,
            reusing: panel,
            compact: compact,
            startingFrame: startingFrame
        )
    }

    func addFaceIdentity() {
        do {
            guard try LocalFaceStore.registeredIdentities().count < LocalFaceStore.maximumIdentityCount else {
                presentIdentityManagementError("Mac Me In supports up to three face identities.")
                return
            }
            beginIdentityRegistration(username: "", profileID: nil, replacingExistingIdentity: false)
        } catch {
            presentIdentityManagementError("Could not load face identities: \(error.localizedDescription)")
        }
    }

    func recaptureFaceIdentity(_ identity: LocalFaceIdentity) {
        beginIdentityRegistration(
            username: identity.displayName,
            profileID: identity.username,
            replacingExistingIdentity: true
        )
    }

    private func beginIdentityRegistration(
        username: String,
        profileID: String?,
        replacingExistingIdentity: Bool
    ) {
        guard isAppSessionUnlocked, CredentialVault.isSessionAuthorized else {
            presentIdentityManagementError("Unlock the Mac Me In session before managing face identities.")
            return
        }
        guard registrationNotchWindow == nil else {
            presentIdentityManagementError("Face registration is already open.")
            return
        }
        showRegistrationExperience(
            username: username,
            profileID: profileID,
            replacingExistingIdentity: replacingExistingIdentity
        ) { [weak self] registeredProfileID in
            self?.completeAdditionalFaceIdentityEnrollment(profileID: registeredProfileID)
        }
    }

    private func completeAdditionalFaceIdentityEnrollment(profileID: String) {
        guard LocalFaceStore.hasCompletedEnrollment(for: profileID),
              let panel = registrationNotchWindow else {
            Self.logger.error("Additional face registration completed without a valid profile")
            return
        }
        registrationViewModel = nil
        panel.setContentVisible(false)
        panel.collapse(to: registrationCompactFrame) { [weak self, weak panel] in
            panel?.close()
            guard let self else { return }
            self.registrationNotchWindow = nil
            self.faceIdentityRevision &+= 1
        }
    }

    private func presentIdentityManagementError(_ message: String) {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "Couldn’t Manage Face Identity"
        alert.informativeText = message
        alert.addButton(withTitle: "OK")
        alert.runModal()
    }

    private func showRegistrationNotch(
        viewModel: RegistrationViewModel,
        reusing existingPanel: AnimatedNotchPanel? = nil,
        compact existingCompactFrame: NSRect? = nil,
        startingFrame requestedStartingFrame: NSRect? = nil
    ) {
        guard let screen = faceUnlockScreen else { return }
        let notch = notchGeometry(for: screen)
        let width = max(notch.width + 40, 356)
        let height: CGFloat = 424
        let compactWidth = notch.width + 32
        let compactHeight = max(screen.safeAreaInsets.top + 16, 64)
        let compact = NSRect(
            x: notch.centerX - compactWidth / 2,
            y: topAnchoredY(screen: screen, height: compactHeight),
            width: compactWidth,
            height: compactHeight
        )
        let expanded = NSRect(
            x: notch.centerX - width / 2,
            y: topAnchoredY(screen: screen, height: height),
            width: width,
            height: height
        )
        let expandsFromNotch = existingPanel == nil && requestedStartingFrame == nil
        let panel = existingPanel ?? makePanel(contentRect: expanded, acceptsKeyboardInput: true)
        panel.acceptsKeyboardInput = true
        panel.level = .statusBar
        let hosting = NSHostingView(rootView: RegistrationNotchView(
            viewModel: viewModel,
            expandsFromNotch: expandsFromNotch,
            compactSize: CGSize(width: compact.width, height: compact.height)
        ))
        hosting.sizingOptions = []
        hosting.frame = NSRect(origin: .zero, size: expanded.size)
        hosting.autoresizingMask = [.width, .height]
        panel.contentView = hosting
        panel.restingOrigin = expanded.origin
        let compactFrame = existingCompactFrame ?? compact
        let startingFrame = requestedStartingFrame ?? compactFrame
        panel.setFrame(expandsFromNotch ? expanded : startingFrame, display: false)
        panel.setContentVisible(false)
        NSApp.activate(ignoringOtherApps: true)
        panel.makeKeyAndOrderFront(nil)
        if expandsFromNotch {
            panel.setContentVisible(true)
        } else {
            panel.animateIn(
                from: startingFrame,
                to: expanded,
                revealContentOnCompletion: true
            )
        }
        registrationCompactFrame = compactFrame
        registrationNotchWindow = panel
    }

    private func showUnlockSetupExperience() {
        guard let screen = faceUnlockScreen else { return }
        MacPermissions.beginSetup()
        let notch = notchGeometry(for: screen)
        let width: CGFloat = 410
        let compactWidth = notch.width + 32
        let compactHeight = max(screen.safeAreaInsets.top + 16, 64)
        let compact = NSRect(
            x: notch.centerX - compactWidth / 2,
            y: topAnchoredY(screen: screen, height: compactHeight),
            width: compactWidth,
            height: compactHeight
        )
        isSetupIntroAnimating = true
        let model = UnlockSetupViewModel(
            onReady: { [weak self] in
                guard let self, let panel = self.registrationNotchWindow else { return }
                self.beginFaceEnrollment(panel: panel, compact: compact)
            },
            onCancel: { [weak self] in
                guard let self, let panel = self.registrationNotchWindow else { return }
                self.setupViewModel = nil
                self.measuredSetupContentHeight = nil
                panel.setContentVisible(false)
                panel.collapse(to: compact) { [weak self, weak panel] in
                    panel?.close()
                    self?.registrationNotchWindow = nil
                }
            }
        )
        setupViewModel = model
        let hosting = NSHostingView(rootView: UnlockSetupView(
            viewModel: model,
            topInset: screen.safeAreaInsets.top,
            panelWidth: width,
            onContentHeightChange: { [weak self] height in
                DispatchQueue.main.async {
                    self?.resizeSetupPanel(
                        contentHeight: height,
                        screen: screen,
                        width: width,
                        centerX: notch.centerX
                    )
                }
            }
        ))
        hosting.sizingOptions = []
        let measuredHeight = hosting.fittingSize.height
        let minimumHeight = max(220, screen.safeAreaInsets.top + 185)
        let maximumHeight = min(screen.frame.height - 80, screen.frame.height * 0.82)
        let initialHeight = min(max(measuredHeight, minimumHeight), maximumHeight)
        let expanded = NSRect(
            x: notch.centerX - width / 2,
            y: topAnchoredY(screen: screen, height: initialHeight),
            width: width,
            height: initialHeight
        )
        let panel = makePanel(contentRect: expanded, acceptsKeyboardInput: true)
        // The menu bar sits above floating windows. Status-bar level keeps the
        // notch attached to the physical top edge and visible over that region.
        panel.level = .statusBar
        hosting.frame = NSRect(origin: .zero, size: expanded.size)
        hosting.autoresizingMask = [.width, .height]
        panel.contentView = hosting
        panel.restingOrigin = expanded.origin
        panel.setFrame(compact, display: false)
        NSApp.activate(ignoringOtherApps: true)
        panel.makeKeyAndOrderFront(nil)
        panel.animateIn(from: compact, to: expanded) { [weak self] in
            guard let self else { return }
            self.isSetupIntroAnimating = false
            if let height = self.measuredSetupContentHeight {
                self.resizeSetupPanel(contentHeight: height, screen: screen, width: width, centerX: notch.centerX)
            }
        }
        registrationNotchWindow = panel
        registrationCompactFrame = compact
    }

    private func resizeSetupPanel(contentHeight: CGFloat, screen: NSScreen, width: CGFloat, centerX: CGFloat) {
        guard contentHeight.isFinite, contentHeight > 0 else { return }
        measuredSetupContentHeight = contentHeight
        guard !isSetupIntroAnimating,
              let panel = registrationNotchWindow,
              setupViewModel != nil else { return }

        let minimumHeight = max(220, screen.safeAreaInsets.top + 185)
        let maximumHeight = min(screen.frame.height - 80, screen.frame.height * 0.82)
        let targetHeight = min(max(ceil(contentHeight), minimumHeight), maximumHeight)
        guard abs(panel.frame.height - targetHeight) > 1 else { return }

        let targetFrame = NSRect(
            x: centerX - width / 2,
            y: topAnchoredY(screen: screen, height: targetHeight),
            width: width,
            height: targetHeight
        )
        panel.restingOrigin = targetFrame.origin
        panel.resize(to: targetFrame)
    }

    private func beginFaceEnrollment(panel: AnimatedNotchPanel, compact: NSRect) {
        guard MacPermissions.cameraAuthorized,
              MacPermissions.accessibilityAuthorized,
              (try? CredentialVault.hasStoredPassword()) == true,
              CredentialVault.isSessionAuthorized else {
            return
        }
        setupViewModel = nil
        measuredSetupContentHeight = nil
        showRegistrationExperience(
            reusing: panel,
            compact: compact,
            startingFrame: panel.frame
        ) { [weak self] profileID in
            self?.completeFaceUnlockSetupAfterEnrollment(profileID: profileID)
        }
    }

    private func completeFaceUnlockSetupAfterEnrollment(profileID: String) {
        guard LocalFaceStore.hasCompletedEnrollment(for: profileID),
              MacPermissions.cameraAuthorized,
              MacPermissions.accessibilityAuthorized,
              (try? CredentialVault.hasStoredPassword()) == true,
              CredentialVault.isSessionAuthorized,
              let panel = registrationNotchWindow else { return }

        MacPermissions.completeSetup()
        registrationViewModel = nil
        panel.setContentVisible(false)
        panel.collapse(to: registrationCompactFrame) { [weak self, weak panel] in
            panel?.close()
            self?.registrationNotchWindow = nil
            self?.prepareUnlockMonitoring()
        }
    }

    private func prepareUnlockMonitoring() {
        Self.logger.info("Preparing lock monitor and the single reusable notch panel")
        if CredentialVault.isSessionAuthorized {
            isAppSessionUnlocked = true
            updateMenuBarStatus(for: lockMonitor?.lifecycle ?? .unlocked)
        }
        recognitionViewModel.show(.idle, status: "Face unlock is ready.")
        if let registrationPanel = registrationNotchWindow {
            registrationPanel.orderOut(nil)
            registrationPanel.close()
            registrationNotchWindow = nil
            Self.logger.info("Removed registration notch before creating the authoritative lock panel")
        }
        // This method is reached after enrollment and on launch. Reuse the
        // existing monitor if setup callbacks or activation events call it
        // again; never leave multiple notch panels registered with AppKit.
        guard notchWindow == nil else { return }
        guard let screen = faceUnlockScreen else {
            Self.logger.error("No display is available for the notch panel")
            return
        }
        updateNotchFrames(for: screen)
        // Keep the Original panel expanded; Minimal uses a wider frame at the
        // physical notch height, calculated from the same display geometry.
        let panel = makePanel(contentRect: expandedNotchFrame, acceptsKeyboardInput: false)
        // Reuse this single panel for the expanded scan UI when the screen
        // locks; the idle state is kept off-screen below.
        let hosting = NSHostingView(rootView: AnyView(LockScreenNotchView(
            viewModel: recognitionViewModel
        )))
        hosting.sizingOptions = []
        hosting.frame = NSRect(origin: .zero, size: expandedNotchFrame.size)
        hosting.autoresizingMask = [.width, .height]
        panel.contentView = hosting
        panel.restingOrigin = lockOverlayFrame.origin
        panel.setFrame(compactNotchFrame, display: false)
        // Keep the monitor window alive for lock-screen transitions, but hide
        // it while the Mac is in normal use. This avoids drawing a second
        // black notch over the built-in hardware notch when the UI is idle.
        panel.orderOut(nil)
        notchWindow = panel
        notchHostingView = hosting
        startCompactNotchHoverMonitoring()
        Self.logger.info("Authoritative notch window created: \(self.windowIdentity(panel), privacy: .public); registration window present: \(self.registrationNotchWindow != nil, privacy: .public)")

        unlockCoordinator = UnlockCoordinator(
            viewModel: recognitionViewModel,
            onPrepareLockOverlay: { [weak self] in self?.showLockOverlay() ?? false },
            onDismissLockOverlay: { [weak self] in self?.dismissLockOverlay() },
            isSessionUnlockConfirmed: { [weak self] in self?.lockMonitor?.lifecycle == .unlocked },
            markFaceRecognitionActive: { [weak self] in
                self?.lockMonitor?.markFaceRecognitionActive()
                self?.updateMenuBarStatus(for: .faceRecognitionActive)
            },
            markAuthenticationPending: { [weak self] in
                self?.lockMonitor?.markAuthenticationPending()
                self?.updateMenuBarStatus(for: .authenticationPending)
            }
        )
        ensureLockMonitor()
        Self.logger.info("Lock monitor and unlock coordinator are retained and active")
        if MacLockMonitor.isActuallyLocked(),
           isAppSessionUnlocked,
           AppSettings.bool(AppSettings.triggerOnLock, default: true) {
            scheduleLockedScan()
        }
    }

    private func ensureLockMonitor() {
        guard lockMonitor == nil else { return }
        let monitor = MacLockMonitor()
        monitor.onEvent = { [weak self] event in self?.handleLockEvent(event) }
        lockMonitor = monitor
        updateMenuBarStatus(for: monitor.lifecycle)
    }

    private func startCompactNotchHoverMonitoring() {
        guard globalMouseMonitor == nil else { return }
        globalMouseMonitor = NSEvent.addGlobalMonitorForEvents(matching: .mouseMoved) { [weak self] _ in
            DispatchQueue.main.async {
                self?.handleGlobalMouseMovement()
            }
        }
        Self.logger.info("Global mouse monitor started for the contracted physical notch")
    }

    private func handleGlobalMouseMovement() {
        guard let panel = notchWindow,
              isAppSessionUnlocked,
              AppSettings.bool(AppSettings.retryOnNotchHover, default: true),
              !panel.isVisible,
              notchLifecycleState == .compact,
              !isLockOverlayVisible,
              !lockMonitorIsSleeping,
              !lockMonitorIsScreenSaverActive,
              MacLockMonitor.isActuallyLocked()
        else {
            isPointerOverCompactNotch = false
            return
        }

        let isOverNotch = compactNotchFrame.contains(NSEvent.mouseLocation)
        guard isOverNotch, !isPointerOverCompactNotch else {
            isPointerOverCompactNotch = isOverNotch
            return
        }

        isPointerOverCompactNotch = true
        Self.logger.info("Pointer entered the contracted physical notch; starting face recognition")
        performNotchHapticFeedback()
        unlockCoordinator?.startScanForLockedScreen()
    }

    private var lockMonitorIsSleeping: Bool {
        lockMonitor?.isSleeping ?? false
    }

    private var lockMonitorIsScreenSaverActive: Bool {
        lockMonitor?.isScreenSaverActive ?? false
    }

    private func showLockOverlay() -> Bool {
        showLockOverlay(requireConfirmedLock: true, animateFromCompact: false)
    }

    /// Wake notifications arrive before WindowServer has always published the
    /// settled lock state. Show the notch immediately, but keep credential
    /// actions gated on the authoritative lock query in UnlockCoordinator.
    func previewUnlockAnimation(_ style: UnlockAnimationStyle) {
        guard AppSettings.bool(AppSettings.showAnimation, default: true) else {
            Self.logger.info("Skipped unlock preview because animations are disabled")
            return
        }
        guard isAppSessionUnlocked, !isLockOverlayVisible else {
            Self.logger.info("Skipped unlock preview while the app session is locked or the live HUD is active")
            return
        }
        guard let panel = notchWindow, let hosting = notchHostingView else {
            Self.logger.error("Cannot preview unlock animation: notch panel was not initialized")
            return
        }

        let startFrame = style == .minimal ? minimalCompactNotchFrame : compactNotchFrame
        let targetFrame = style == .minimal ? minimalNotchFrame : expandedNotchFrame
        guard startFrame.width > 0, startFrame.height > 0,
              targetFrame.width > 0, targetFrame.height > 0 else {
            Self.logger.error("Cannot preview unlock animation: notch frames are unavailable")
            return
        }

        animationPreviewGeneration &+= 1
        let generation = animationPreviewGeneration
        animationPreviewTask?.cancel()

        let previewViewModel = RecognitionViewModel()
        previewViewModel.beginAuthenticationAttempt()
        previewViewModel.setRecognizedUsername("User")
        previewViewModel.show(.scanning, status: "Previewing \(style.title) unlock animation.")
        previewViewModel.onUnlockAnimationCompleted = { [weak self] in
            self?.finishAnimationPreview(generation: generation)
        }
        animationPreviewViewModel = previewViewModel
        animationPreviewReturnFrame = startFrame
        isAnimationPreviewVisible = true

        hosting.rootView = AnyView(LockScreenNotchView(
            viewModel: previewViewModel,
            previewStyle: style
        ))
        panel.level = .screenSaver
        panel.restingOrigin = targetFrame.origin
        panel.cancelAnimationsAndSetFrame(startFrame)
        panel.orderFrontRegardless()
        panel.displayIfNeeded()
        panel.animateIn(
            from: startFrame,
            to: targetFrame,
            transitionID: "settings-preview-\(generation)"
        ) { [weak self, weak previewViewModel] in
            guard let self,
                  self.animationPreviewGeneration == generation,
                  let previewViewModel else { return }
            self.startAnimationPreviewSequence(
                viewModel: previewViewModel,
                generation: generation
            )
        }
    }

    private func startAnimationPreviewSequence(
        viewModel: RecognitionViewModel,
        generation: UInt64
    ) {
        animationPreviewTask = Task { @MainActor [weak self, weak viewModel] in
            try? await Task.sleep(nanoseconds: 850_000_000)
            guard let self, let viewModel,
                  !Task.isCancelled,
                  self.animationPreviewGeneration == generation else { return }
            viewModel.show(.faceDetected, status: "Previewing authentication.")

            try? await Task.sleep(nanoseconds: 850_000_000)
            guard !Task.isCancelled,
                  self.animationPreviewGeneration == generation else { return }
            viewModel.show(.success, status: "Preview complete.")
        }
    }

    private func finishAnimationPreview(generation: UInt64) {
        guard animationPreviewGeneration == generation,
              isAnimationPreviewVisible,
              let panel = notchWindow else { return }
        animationPreviewTask?.cancel()
        animationPreviewTask = nil
        panel.level = .statusBar
        panel.restingOrigin = animationPreviewReturnFrame.origin
        panel.collapse(to: animationPreviewReturnFrame) { [weak self] in
            guard let self,
                  self.animationPreviewGeneration == generation,
                  self.isAnimationPreviewVisible else { return }
            self.isAnimationPreviewVisible = false
            self.animationPreviewViewModel = nil
            self.animationPreviewReturnFrame = .zero
            self.showCompactNotchContent()
            panel.orderOut(nil)
        }
    }

    private func cancelAnimationPreview() {
        guard isAnimationPreviewVisible else { return }
        animationPreviewGeneration &+= 1
        animationPreviewTask?.cancel()
        animationPreviewTask = nil
        animationPreviewViewModel = nil
        animationPreviewReturnFrame = .zero
        isAnimationPreviewVisible = false
        guard let panel = notchWindow else { return }
        panel.level = .statusBar
        showCompactNotchContent()
        panel.cancelAnimationsAndSetFrame(compactNotchFrame)
        panel.orderOut(nil)
    }

    private func showLockOverlay(
        requireConfirmedLock: Bool,
        animateFromCompact: Bool = false
    ) -> Bool {
        cancelAnimationPreview()
        guard let panel = notchWindow else {
            Self.logger.error("Cannot expand notch: monitoring panel was not initialized")
            return false
        }
        guard isAppSessionUnlocked else {
            Self.logger.info("Notch expansion ignored because Mac Me In is still session locked")
            return false
        }
        guard !lockMonitorIsScreenSaverActive else {
            Self.logger.info("Notch expansion ignored while the screen saver is active")
            return false
        }
        guard !requireConfirmedLock || MacLockMonitor.isActuallyLocked() else {
            Self.logger.error("Cannot expand notch: current session query does not report locked")
            return false
        }
        guard AppSettings.bool(AppSettings.showAnimation, default: true) else {
            if isLockOverlayVisible {
                hideLockOverlay(reason: "unlock animation disabled")
            }
            Self.logger.info("Notch overlay skipped because unlock animation is disabled")
            return true
        }
        let presentationStartFrame = lockOverlayCompactFrame
        let presentationFrame = lockOverlayFrame
        panel.restingOrigin = presentationFrame.origin
        if let registrationPanel = registrationNotchWindow {
            registrationPanel.orderOut(nil)
            Self.logger.info("Hid non-authoritative registration notch before lock-panel presentation")
        }
        if animateFromCompact {
            lockOverlayTransitionGeneration &+= 1
            notchLifecycleState = .compact
            isLockOverlayVisible = false
            if isLockPanelDelegated {
                LockScreenWindowBridge.shared.undelegate(panel)
                isLockPanelDelegated = false
            }
            panel.orderOut(nil)
            showCompactNotchContent()
            panel.cancelAnimationsAndSetFrame(presentationStartFrame)
            Self.logger.info("Wake reset existing notch panel to the selected presentation geometry: \(NSStringFromRect(panel.frame), privacy: .public)")
        }
        guard !isLockOverlayVisible || animateFromCompact else {
            panel.orderFrontRegardless()
            return true
        }
        notchLifecycleState = .expanding
        let transitionGeneration = lockOverlayTransitionGeneration &+ 1
        lockOverlayTransitionGeneration = transitionGeneration
        isLockOverlayVisible = true
        panel.level = .screenSaver
        // Grow the compact black notch first. Swapping in the full Face ID
        // view before the frame animation makes it appear already present at
        // the compact size instead of emerging from the physical notch.
        showCompactNotchContent()
        // Establish the selected starting geometry before presenting content.
        panel.cancelAnimationsAndSetFrame(presentationStartFrame)
        Self.logger.info("Presentation starting frame applied: \(NSStringFromRect(panel.frame), privacy: .public)")
        panel.orderFrontRegardless()
        panel.displayIfNeeded()
        Self.logger.info("Lock panel made visible at: \(NSStringFromRect(panel.frame), privacy: .public)")
        panel.animateIn(
            from: presentationStartFrame,
            to: presentationFrame,
            transitionID: "wake-\(wakeCycleID)"
        ) { [weak self] in
            guard let self, self.lockOverlayTransitionGeneration == transitionGeneration else { return }
            self.notchLifecycleState = .expanded
            if !self.isLockPanelDelegated, LockScreenWindowBridge.shared.delegate(panel) {
                self.isLockPanelDelegated = true
                Self.logger.info("Notch panel delegated to lock-screen space after expansion")
            }
            Self.logger.info("Notch expansion animation completed; lifecycle=expanded")
        }
        // Let the compact notch begin growing first, then reveal Face ID while
        // the panel is still expanding so the animation and recognition UI
        // arrive together instead of waiting for the full frame transition.
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.06) { [weak self] in
            guard let self,
                  self.lockOverlayTransitionGeneration == transitionGeneration,
                  self.isLockOverlayVisible else { return }
            self.showExpandedNotchContent()
            Self.logger.info("Expanded recognition content revealed during notch expansion")
        }
        return true
    }

    private func dismissLockOverlay() {
        guard let panel = notchWindow else { return }
        guard isLockOverlayVisible || notchLifecycleState != .compact else { return }
        notchLifecycleState = .contracting
        Self.logger.info("[\(String(format: "%.3f", Date().timeIntervalSince1970), privacy: .public)] Notch contraction started; lifecycle=contracting")
        lockOverlayTransitionGeneration &+= 1
        let transitionGeneration = lockOverlayTransitionGeneration
        isLockOverlayVisible = false
        if isLockPanelDelegated {
            LockScreenWindowBridge.shared.undelegate(panel)
            isLockPanelDelegated = false
        }
        panel.level = .statusBar
        panel.collapse(to: lockOverlayCompactFrame) { [weak self] in
            guard let self,
                  self.lockOverlayTransitionGeneration == transitionGeneration,
                  !self.isLockOverlayVisible else { return }
            self.showCompactNotchContent()
            self.notchLifecycleState = .compact
            Self.logger.info("Notch contraction completed; lifecycle=compact")
            // A collapsed idle panel is not needed on top of the hardware
            // notch. It will be ordered front again only for a locked screen.
            panel.orderOut(nil)
        }
    }

    private func showExpandedNotchContent() {
        guard let hosting = notchHostingView else { return }
        hosting.rootView = AnyView(LockScreenNotchView(
            viewModel: recognitionViewModel,
            onHover: { [weak self] hovering in
                guard hovering else { return }
                self?.performNotchHapticFeedback()
                self?.notchWindow?.level = .screenSaver
                self?.notchWindow?.orderFrontRegardless()
                if AppSettings.bool(AppSettings.retryOnNotchHover, default: true) {
                    self?.unlockCoordinator?.restartIfIdleOnHover()
                }
            }
        ))
    }

    private func showCompactNotchContent() {
        notchHostingView?.rootView = AnyView(CompactNotchView())
    }

    private func performNotchHapticFeedback() {
        guard AppSettings.bool(AppSettings.hapticFeedback, default: true) else { return }
        for delay in [0.0, 0.12, 0.24] {
            DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
                NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .now)
            }
        }
    }

    private func handleLockEvent(_ event: MacLockEvent) {
        let timestamp = String(format: "%.3f", Date().timeIntervalSince1970)
        Self.logger.info("[\(timestamp, privacy: .public)] Handling lock monitor event: \(event.rawValue, privacy: .public), lifecycle: \(self.lockMonitor?.lifecycle.rawValue ?? "unknown", privacy: .public)")
        Self.logger.info("[\(timestamp, privacy: .public)] Lock monitor event forwarded to AppDelegate: \(event.rawValue, privacy: .public)")
        updateMenuBarStatus(for: lockMonitor?.lifecycle ?? lifecycleForMenu(after: event))
        guard notchWindow != nil else { return }
        switch event {
        case .locked:
            if isAppSessionUnlocked,
               AppSettings.bool(AppSettings.triggerOnLock, default: true) {
                scheduleLockedScan(retriesRemaining: 3)
            } else {
                Self.logger.info("Mac lock detected; recognition remains disabled until Mac Me In is authenticated from the menu bar")
            }
        case .relocked:
            guard isAppSessionUnlocked,
                  AppSettings.bool(AppSettings.triggerOnLock, default: true),
                  !lockMonitorIsScreenSaverActive,
                  MacLockMonitor.isActuallyLocked() else { return }
            unlockCoordinator?.restartForNewLockSession()
        case .woke:
            wakeCycleID += 1
            lifecycleGeneration &+= 1
            scheduledScanGeneration = lifecycleGeneration
            Self.logger.info("Wake notification received; waiting for confirmed lock screen before expanding notch; wake cycle \(self.wakeCycleID, privacy: .public)")
            recognitionViewModel.show(.wakeDetected, status: "Mac woke; preparing face recognition…")
            if isAppSessionUnlocked,
               AppSettings.bool(AppSettings.triggerOnWake, default: true) {
                scheduleLockedScan(retriesRemaining: 3)
            }
        case .unlocked:
            Self.logger.info("Verified unlock received; triggering notch haptic feedback")
            performNotchHapticFeedback()
            if AppSettings.bool(AppSettings.playSoundOnUnlock, default: true) {
                NSSound(named: NSSound.Name("Bottle"))?.play()
            }
            if AppSettings.bool(AppSettings.showUnlockNotifications, default: true) {
                SettingsNotifications.postIfAuthorized(
                    title: "Mac Me In",
                    body: "Your Mac has been unlocked."
                )
            }
            unlockCoordinator?.screenUnlocked()
        case .willSleep:
            unlockCoordinator?.screenWillSleep()
            hideLockOverlay(reason: "system sleep")
        case .screenSaverStarted:
            unlockCoordinator?.screenSaverDidStart()
            hideLockOverlay(reason: "screen saver start")
        case .screenSaverStopped:
            guard isAppSessionUnlocked,
                  AppSettings.bool(AppSettings.triggerOnWake, default: true),
                  MacLockMonitor.isActuallyLocked() else { return }
            scheduleLockedScan(retriesRemaining: 3)
        }
    }

    private func lifecycleForMenu(after event: MacLockEvent) -> MacSessionLifecycle {
        switch event {
        case .locked, .relocked:
            return .locked
        case .unlocked:
            return .unlocked
        case .willSleep:
            return .sleeping
        case .woke:
            return .waking
        case .screenSaverStarted, .screenSaverStopped:
            return lockMonitor?.lifecycle ?? .unlocked
        }
    }

    private func updateMenuBarStatus(for lifecycle: MacSessionLifecycle) {
        let title: String
        switch lifecycle {
        case .sleeping:
            title = "Session Sleeping"
        case .waking:
            title = "Session Waking"
        case .locked, .faceRecognitionActive, .authenticationPending:
            title = "Session Locked"
        case .unlocked:
            title = isAppSessionUnlocked ? "Session Unlocked" : "Session Locked"
        }
        sessionStatusTitle = title
        menuBarStatusItem?.update(sessionTitle: title)
    }

    private func hideLockOverlay(reason: String) {
        cancelAnimationPreview()
        guard let panel = notchWindow else { return }
        lifecycleGeneration &+= 1
        scheduledScanGeneration = lifecycleGeneration
        isPointerOverCompactNotch = false
        notchLifecycleState = .contracting
        lockOverlayTransitionGeneration &+= 1
        let transitionGeneration = lockOverlayTransitionGeneration
        Self.logger.info("Notch contraction requested for \(reason, privacy: .public); generation \(transitionGeneration, privacy: .public)")
        isLockOverlayVisible = false
        if isLockPanelDelegated {
            LockScreenWindowBridge.shared.undelegate(panel)
            isLockPanelDelegated = false
        }
        panel.level = .statusBar
        panel.orderOut(nil)
        showCompactNotchContent()
        Self.logger.info("Expanded content hidden for \(reason, privacy: .public)")
        panel.cancelAnimationsAndSetFrame(compactNotchFrame)
        notchLifecycleState = .compact
        Self.logger.info("Compact NSWindow frame applied after \(reason, privacy: .public): \(NSStringFromRect(panel.frame), privacy: .public); visible: \(panel.isVisible, privacy: .public); window: \(self.windowIdentity(panel), privacy: .public); lifecycle=compact")
        Self.logger.info("\(reason, privacy: .public) transition contracted and hid the lock-screen notch for generation \(transitionGeneration, privacy: .public)")
    }

    private func scheduleLockedScan(retriesRemaining: Int = 0) {
        guard isAppSessionUnlocked else {
            Self.logger.info("Locked-screen scan not scheduled because Mac Me In is session locked")
            return
        }
        guard !lockMonitorIsScreenSaverActive else {
            Self.logger.info("Locked-screen scan not scheduled while the screen saver is active")
            return
        }
        let generation = lifecycleGeneration
        scheduledScanGeneration = generation
        Self.logger.info("Scheduling locked-screen scan after session-state confirmation; retries remaining: \(retriesRemaining, privacy: .public)")
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            guard self.scheduledScanGeneration == generation else {
                Self.logger.info("Rejected stale locked-scan callback for lifecycle generation \(generation, privacy: .public)")
                return
            }
            guard self.lockMonitor?.isSleeping == false else {
                Self.logger.info("Scan not started because the Mac is still sleeping")
                return
            }
            guard !self.lockMonitorIsScreenSaverActive else {
                Self.logger.info("Scan not started because the screen saver is active")
                return
            }
            guard MacLockMonitor.isActuallyLocked() else {
                Self.logger.info("Scan not started because macOS does not yet report the screen locked")
                if retriesRemaining > 0 {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                        self?.scheduleLockedScan(retriesRemaining: retriesRemaining - 1)
                    }
                } else if !MacLockMonitor.isActuallyLocked() {
                    Self.logger.info("Wake reconciliation settled with an unlocked desktop; dismissing the wake-only notch without starting camera capture")
                    self.recognitionViewModel.show(.idle, status: "Face unlock is ready.")
                    self.dismissLockOverlay()
                }
                return
            }
            Self.logger.info("Lock state confirmed; delaying notch expansion by \(self.lockedScreenExpansionDelay, privacy: .public)s")
            DispatchQueue.main.asyncAfter(deadline: .now() + self.lockedScreenExpansionDelay) { [weak self] in
                guard let self else { return }
                guard self.scheduledScanGeneration == generation else {
                    Self.logger.info("Rejected delayed locked-screen expansion for lifecycle generation \(generation, privacy: .public)")
                    return
                }
                guard self.lockMonitor?.isSleeping == false,
                      !self.lockMonitorIsScreenSaverActive,
                      MacLockMonitor.isActuallyLocked()
                else {
                    Self.logger.info("Delayed locked-screen expansion cancelled because the lock state is no longer settled")
                    return
                }
                guard self.showLockOverlay(requireConfirmedLock: true, animateFromCompact: true) else {
                    Self.logger.error("Confirmed lock state reached, but the notch panel could not be expanded")
                    return
                }
                self.unlockCoordinator?.resumeAfterWake()
            }
        }
    }

    private func makePanel(contentRect: NSRect, acceptsKeyboardInput: Bool) -> AnimatedNotchPanel {
        let panel = AnimatedNotchPanel(
            contentRect: contentRect,
            styleMask: acceptsKeyboardInput ? [.borderless] : [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.level = .statusBar
        panel.hidesOnDeactivate = false
        panel.acceptsKeyboardInput = acceptsKeyboardInput
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        panel.isMovableByWindowBackground = false
        panel.isReleasedWhenClosed = false
        notchPanelCreationCount += 1
        Self.logger.info("Created notch panel \(self.windowIdentity(panel), privacy: .public); total created: \(self.notchPanelCreationCount, privacy: .public); content size: \(contentRect.width, privacy: .public)x\(contentRect.height, privacy: .public)")
        return panel
    }

    private func windowIdentity(_ panel: NSWindow) -> String {
        "window-\(ObjectIdentifier(panel).hashValue)"
    }

    private func notchGeometry(for screen: NSScreen) -> (width: CGFloat, centerX: CGFloat) {
        if #available(macOS 12.0, *),
           let left = screen.auxiliaryTopLeftArea,
           let right = screen.auxiliaryTopRightArea {
            let width = max(0, right.minX - left.maxX)
            let centerX = (left.maxX + right.minX) / 2
            return (width, centerX)
        }
        return (185, screen.frame.midX)
    }

    /// Anchor every panel state to the physical top edge. A one-point overlap
    /// covers fractional-coordinate rounding that can otherwise reveal a
    /// hairline between the borderless panel and the display edge.
    private func topAnchoredY(screen: NSScreen, height: CGFloat) -> CGFloat {
        ceil(screen.frame.maxY) - height + 1
    }

    /// Honor the selected display while retaining the notched panel geometry
    /// when the built-in display is selected.
    private var faceUnlockScreen: NSScreen? {
        let builtInDisplay = NSScreen.screens.first(where: { screen in
            guard let displayNumber = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber else {
                return false
            }
            return CGDisplayIsBuiltin(displayNumber.uint32Value) != 0
        })
        if UserDefaults.standard.string(forKey: AppSettings.displayOn) != "Main Display" {
            return builtInDisplay ?? NSScreen.main ?? NSScreen.screens.first
        }
        let mainDisplay = NSScreen.main ?? NSScreen.screens.first
        return mainDisplay ?? builtInDisplay
    }

    private func rollbackIncompleteSetup() {
        CredentialVault.lockSession()
        let credentialsRemoved = (try? CredentialVault.removeStoredCredentials()) != nil
        let permissionsRemoved = MacPermissions.resetSetupPermissions()
        if credentialsRemoved && permissionsRemoved {
            MacPermissions.markSetupRolledBack()
        } else {
            MacPermissions.recordSetupRollbackFailure()
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        Self.logger.error("Application termination requested; stopping recognition and lock monitoring")
        isAppSessionUnlocked = false
        updateMenuBarStatus(for: lockMonitor?.lifecycle ?? .locked)
        if let workspaceSleepObserver {
            NSWorkspace.shared.notificationCenter.removeObserver(workspaceSleepObserver)
            self.workspaceSleepObserver = nil
        }
        if let settingsDefaultsObserver {
            NotificationCenter.default.removeObserver(settingsDefaultsObserver)
            self.settingsDefaultsObserver = nil
        }
        if let globalMouseMonitor {
            NSEvent.removeMonitor(globalMouseMonitor)
            self.globalMouseMonitor = nil
        }
        unlockCoordinator?.screenWillSleep()
        registrationViewModel?.cancelRegistration()
        CredentialVault.lockSession()
        if MacPermissions.setupNeedsRecovery {
            rollbackIncompleteSetup()
        }
        if let panel = notchWindow, isLockPanelDelegated {
            LockScreenWindowBridge.shared.undelegate(panel)
            isLockPanelDelegated = false
        }
        notchWindow?.orderOut(nil)
        registrationNotchWindow?.orderOut(nil)
        menuBarStatusItem?.remove()
        menuBarStatusItem = nil
    }
}
