import AppKit
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {

    private var notchWindow: AnimatedNotchPanel?
    private var compactNotchFrame: NSRect = .zero
    private let recognitionViewModel = RecognitionViewModel()
    private var faceRecognitionService: FaceRecognitionService?
    private var registrationNotchWindow: AnimatedNotchPanel?
    private var registrationCompactFrame: NSRect = .zero
    private var registrationViewModel: RegistrationViewModel?

    func applicationDidFinishLaunching(_ notification: Notification) {
        guard LocalFaceStore.hasCompletedEnrollment() else {
            showRegistrationExperience()
            return
        }

        startFaceRecognitionExperience()
    }

    private func showRegistrationExperience() {
        NSApp.setActivationPolicy(.accessory)
        let viewModel = RegistrationViewModel { [weak self] in
            self?.finishRegistrationExperience()
        }
        registrationViewModel = viewModel
        showRegistrationNotch(viewModel: viewModel)
    }

    private func showRegistrationNotch(viewModel: RegistrationViewModel) {
        guard let screen = NSScreen.main else { return }
        let notchWidth: CGFloat
        let centerX: CGFloat
        if #available(macOS 12.0, *),
           let left = screen.auxiliaryTopLeftArea,
           let right = screen.auxiliaryTopRightArea {
            notchWidth = screen.frame.width - left.width - right.width
            centerX = (left.maxX + right.minX) / 2
        } else {
            notchWidth = 185
            centerX = screen.frame.midX
        }
        let width = max(notchWidth + 40, 356)
        let height: CGFloat = 424
        let compactHeight = max(screen.safeAreaInsets.top, 38)
        let compact = NSRect(
            x: centerX - notchWidth / 2,
            y: screen.frame.maxY - compactHeight,
            width: notchWidth,
            height: compactHeight
        )
        let expanded = NSRect(
            x: centerX - width / 2,
            y: screen.frame.maxY - height,
            width: width,
            height: height
        )
        let panel = AnimatedNotchPanel(
            contentRect: expanded,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.level = .statusBar
        panel.hidesOnDeactivate = false
        panel.acceptsKeyboardInput = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        panel.isMovableByWindowBackground = false
        panel.isReleasedWhenClosed = false
        let hosting = NSHostingView(rootView: RegistrationNotchView(viewModel: viewModel))
        hosting.frame = NSRect(origin: .zero, size: expanded.size)
        hosting.autoresizingMask = [.width, .height]
        panel.contentView = hosting
        panel.restingOrigin = expanded.origin
        panel.setFrame(compact, display: false)
        NSApp.activate(ignoringOtherApps: true)
        panel.makeKeyAndOrderFront(nil)
        panel.animateIn(from: compact, to: expanded)
        registrationCompactFrame = compact
        registrationNotchWindow = panel
    }

    private func finishRegistrationExperience() {
        guard LocalFaceStore.hasCompletedEnrollment() else { return }
        registrationViewModel = nil
        guard let panel = registrationNotchWindow else {
            startFaceRecognitionExperience()
            return
        }
        panel.collapse(to: registrationCompactFrame) { [weak self, weak panel] in
            panel?.close()
            self?.registrationNotchWindow = nil
            self?.startFaceRecognitionExperience()
        }
    }

    private func startFaceRecognitionExperience() {
        NSApp.setActivationPolicy(.accessory)

        guard let screen = NSScreen.main else { return }

        let notchWidth: CGFloat
        let notchCenterX: CGFloat

        if #available(macOS 12.0, *),
           let left = screen.auxiliaryTopLeftArea,
           let right = screen.auxiliaryTopRightArea {
            notchWidth = screen.frame.width - left.width - right.width
            notchCenterX = (left.maxX + right.minX) / 2
        } else {
            notchWidth = 185
            notchCenterX = screen.frame.midX
        }

        let width = notchWidth + 50
        let height = max(200, screen.safeAreaInsets.top + 150)
        let compactHeight = screen.safeAreaInsets.top > 0
            ? screen.safeAreaInsets.top
            : 40
        let restingOrigin = CGPoint(
            x: notchCenterX - width / 2,
            y: screen.frame.maxY - height
        )
        compactNotchFrame = NSRect(
            x: notchCenterX - notchWidth / 2,
            y: screen.frame.maxY - compactHeight,
            width: notchWidth,
            height: compactHeight
        )
        let frame = NSRect(
            origin: restingOrigin,
            size: CGSize(width: width, height: height)
        )

        let panel = AnimatedNotchPanel(
            contentRect: frame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )

        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.level = .statusBar
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        panel.isMovableByWindowBackground = false
        panel.isReleasedWhenClosed = false
        let hostingView = NSHostingView(
            rootView: ContentView(
                viewModel: recognitionViewModel,
                onGreetingFinished: { [weak self] in
                    self?.collapseAfterGreeting()
                }
            )
        )
        hostingView.frame = NSRect(origin: .zero, size: CGSize(width: width, height: height))
        hostingView.autoresizingMask = [.width, .height]
        panel.contentView = hostingView

        panel.restingOrigin = restingOrigin
        panel.setFrame(compactNotchFrame, display: false)
        // Accessory apps are not activated automatically. Explicit activation
        // is needed for the non-activating panel to appear above the current
        // foreground app (for example, Xcode) while the camera starts.
        NSApp.activate(ignoringOtherApps: true)
        panel.orderFrontRegardless()
        panel.displayIfNeeded()
        panel.animateIn(from: compactNotchFrame, to: frame)

        notchWindow = panel
        startFaceRecognition()
    }

    private func startFaceRecognition() {
        let recognitionService = FaceRecognitionService()
        recognitionService.onRecognitionChange = { [weak recognitionViewModel] username in
            recognitionViewModel?.setVerifiedUsernameOnce(username)
        }
        recognitionService.onStatusChange = { [weak recognitionViewModel] status in
            recognitionViewModel?.setStatus(status)
        }
        recognitionService.onError = { [weak recognitionViewModel] message in
            recognitionViewModel?.setError(message)
        }
        faceRecognitionService = recognitionService
        recognitionService.start()
    }

    func applicationWillTerminate(_ notification: Notification) {
        faceRecognitionService?.stop()
        registrationViewModel?.cancelRegistration()
    }

    private func collapseAfterGreeting() {
        guard let notchWindow else {
            NSApp.terminate(nil)
            return
        }

        faceRecognitionService?.stop()
        notchWindow.collapse(to: compactNotchFrame) {
            NSApp.terminate(nil)
        }
    }
}
