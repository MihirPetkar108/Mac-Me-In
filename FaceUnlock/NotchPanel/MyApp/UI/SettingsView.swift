import AppKit
import AVFoundation
import Combine
import ServiceManagement
import SwiftUI

struct SettingsView: View {
    @ObservedObject var appDelegate: AppDelegate
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var tabSelectionNamespace

    @AppStorage(AppSettings.launchAtLogin) private var launchAtLogin = false
    @AppStorage(AppSettings.triggerOnWake) private var triggerOnWake = true
    @AppStorage(AppSettings.triggerOnLock) private var triggerOnLock = true
    @AppStorage(AppSettings.displayOn) private var displayOn = "Built-in Display"
    @AppStorage(AppSettings.retryOnNotchHover) private var retryOnNotchHover = true
    @AppStorage(AppSettings.autoRetryOnce) private var autoRetryOnce = true
    @AppStorage(AppSettings.hapticFeedback) private var hapticFeedback = true
    @AppStorage(AppSettings.playSoundOnUnlock) private var playSoundOnUnlock = true
    @AppStorage(AppSettings.showAnimation) private var showAnimation = true
    @AppStorage(AppSettings.animationStyle) private var animationStyle = UnlockAnimationStyle.original.rawValue
    @AppStorage(AppSettings.showGreeting) private var showGreeting = true
    @AppStorage(AppSettings.faceDetectionDuration) private var faceDetectionDuration = 5.0
    @AppStorage(AppSettings.matchConfidence) private var matchConfidenceThreshold = AppSettings.defaultMatchConfidence
    @AppStorage(AppSettings.livenessDetection) private var livenessDetection = true

    @State private var selectedSection: SettingsSection = .general
    @State private var loginError: String?
    @State private var isShowingLoginError = false
    @State private var navigationDirection: CGFloat = 1
    var body: some View {
        ZStack {
            Rectangle()
                .fill(.regularMaterial)
                .overlay {
                    Color.black.opacity(colorScheme == .dark ? 0.22 : 0.08)
                }
                .ignoresSafeArea()

            if appDelegate.isAppSessionUnlocked {
                settingsContent
                    .transition(sessionScreenTransition)
            } else {
                LockedSettingsView(unlock: { appDelegate.authenticateFromMenu(nil) })
                    .transition(sessionScreenTransition)
            }
        }
        .animation(sessionScreenAnimation, value: appDelegate.isAppSessionUnlocked)
        .frame(minWidth: 420, idealWidth: 480, minHeight: 480, idealHeight: 620)
        .background(SettingsWindowConfigurator())
        .alert("Couldn’t Update Mac Me In", isPresented: $isShowingLoginError) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(loginError ?? "macOS could not update the login item.")
        }
        .onReceive(NotificationCenter.default.publisher(for: SettingsWindowActivation.settingsRequested)) { _ in
            selectSection(.general)
        }
        .onAppear(perform: syncLoginItemStatus)
        .onAppear {
            SettingsWindowActivation.requestFocus()
        }
        .onDisappear {
            SettingsWindowActivation.settingsWindowDidClose()
        }
    }

    private var settingsContent: some View {
        GeometryReader { proxy in
            let width = proxy.size.width
            let isCompact = width < 540
            let horizontalPad: CGFloat = isCompact ? 14 : 24
            let contentMaxWidth: CGFloat = isCompact ? 520 : 760

            ZStack(alignment: .bottom) {
                ScrollView {
                    VStack(alignment: .leading, spacing: isCompact ? 14 : 20) {
                        topBar(isCompact: isCompact)

                        Group {
                            switch selectedSection {
                            case .general:
                                generalSettings(isCompact: isCompact)
                            case .appearance:
                                appearanceSettings(isCompact: isCompact)
                            case .password:
                                passwordSettings(isCompact: isCompact)
                            case .camera:
                                cameraSettings(isCompact: isCompact)
                            case .recognition:
                                recognitionSettings(isCompact: isCompact)
                            case .about:
                                aboutSettings(isCompact: isCompact)
                            }
                        }
                        .id(selectedSection)
                        .transition(contentTransition)
                    }
                    .frame(maxWidth: contentMaxWidth, alignment: .leading)
                    .frame(maxWidth: .infinity)
                    .padding(.horizontal, horizontalPad)
                    .padding(.top, isCompact ? 10 : 18)
                    .padding(.bottom, 86)
                }
                .mask {
                    GeometryReader { maskGeometry in
                        let fadeStart = max(0, 1 - 110 / max(maskGeometry.size.height, 1))
                        LinearGradient(
                            stops: [
                                .init(color: .black, location: 0),
                                .init(color: .black, location: fadeStart),
                                .init(color: .clear, location: 1)
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    }
                }
                .scrollIndicators(.automatic)
                .overlay(alignment: .bottom) {
                    Rectangle()
                        .fill(.regularMaterial)
                        .frame(height: 120)
                        .mask {
                            LinearGradient(
                                colors: [.clear, .black],
                                startPoint: .top,
                                endPoint: .bottom
                            )
                        }
                        .allowsHitTesting(false)
                }

                SettingsTabBar(
                    selectedSection: selectedSection,
                    namespace: tabSelectionNamespace,
                    reduceMotion: reduceMotion,
                    availableWidth: width,
                    onSelect: selectSection
                )
                .padding(.bottom, 12)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func topBar(isCompact: Bool) -> some View {
        VStack(alignment: .leading, spacing: isCompact ? 8 : 12) {
            HStack {
                Spacer(minLength: 0)

                Button(action: { appDelegate.sessionStatusSelected(nil) }) {
                    HStack(spacing: 6) {
                        Image(systemName: appDelegate.sessionStatusTitle == "Session Unlocked" ? "lock.open.fill" : "lock.fill")
                            .font(.system(size: 11, weight: .semibold))
                        Text(appDelegate.sessionStatusTitle)
                            .font(.system(size: 12, weight: .semibold))
                            .lineLimit(1)
                    }
                    .foregroundStyle(Color.primary.opacity(0.9))
                    .padding(.horizontal, 11)
                    .padding(.vertical, 10)
                    .background(
                        colorScheme == .dark ? Color.primary.opacity(0.08) : Color.white.opacity(0.82),
                        in: Capsule()
                    )
                    .overlay(
                        Capsule().stroke(
                            colorScheme == .dark ? Color.primary.opacity(0.12) : Color.gray.opacity(0.24),
                            lineWidth: 1
                        )
                    )
                }
                .buttonStyle(.plain)
                .help(appDelegate.sessionStatusTitle == "Session Unlocked" ? "Lock Mac Me In session" : "Unlock Mac Me In session")
            }

            VStack(alignment: .leading, spacing: 1) {
                Text(selectedSection.title)
                    .font(.system(size: isCompact ? 15 : 20, weight: .semibold))
                    .foregroundStyle(.primary)
                    .lineLimit(1)
                if !isCompact {
                    Text(selectedSection.subtitle)
                        .font(.system(size: 12))
                        .foregroundStyle(Color.primary.opacity(0.55))
                        .lineLimit(1)
                }
            }
            .padding(.leading, 8)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func generalSettings(isCompact: Bool) -> some View {
        VStack(alignment: .leading, spacing: isCompact ? 14 : 20) {
            SettingsCard(isCompact: isCompact) {
                SettingsToggleRow("Launch at login", subtitle: isCompact ? nil : "Start Mac Me In when you sign in", isCompact: isCompact) {
                    Toggle("Launch at login", isOn: launchAtLoginBinding)
                        .labelsHidden()
                        .toggleStyle(.switch)
                        .controlSize(isCompact ? .small : .regular)
                }
                SettingsDivider()
                triggerPicker(isCompact: isCompact)
                SettingsDivider()
                SettingsToggleRow("Display on", isCompact: isCompact) {
                    Picker("Display on", selection: $displayOn) {
                        Text("Main Display").tag("Main Display")
                        Text("Built-in Display").tag("Built-in Display")
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .controlSize(isCompact ? .small : .regular)
                    .fixedSize()
                }
            }

            VStack(alignment: .leading, spacing: 7) {
                Text("Behaviour")
                    .font(.system(size: isCompact ? 12 : 13, weight: .medium))
                    .foregroundStyle(Color.primary.opacity(0.55))
                    .padding(.leading, 6)

                SettingsCard(isCompact: isCompact) {
                    SettingsToggleRow("Retry on notch hover", isCompact: isCompact) {
                        Toggle("Retry on notch hover", isOn: $retryOnNotchHover)
                            .labelsHidden()
                            .toggleStyle(.switch)
                            .controlSize(isCompact ? .small : .regular)
                    }
                    SettingsDivider()
                    SettingsToggleRow("Auto retry once after failure", isCompact: isCompact) {
                        Toggle("Auto retry once after failure", isOn: $autoRetryOnce)
                            .labelsHidden()
                            .toggleStyle(.switch)
                            .controlSize(isCompact ? .small : .regular)
                    }
                    SettingsDivider()
                    SettingsToggleRow("Haptic feedback", isCompact: isCompact) {
                        Toggle("Haptic feedback", isOn: $hapticFeedback)
                            .labelsHidden()
                            .toggleStyle(.switch)
                            .controlSize(isCompact ? .small : .regular)
                    }
                    SettingsDivider()
                    SettingsToggleRow("Play sound on unlock", isCompact: isCompact) {
                        Toggle("Play sound on unlock", isOn: $playSoundOnUnlock)
                            .labelsHidden()
                            .toggleStyle(.switch)
                            .controlSize(isCompact ? .small : .regular)
                    }
                    SettingsDivider()
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("Face detection duration")
                                .font(.system(size: isCompact ? 13 : 14, weight: .medium))
                            Spacer(minLength: 8)
                            Text("\(Int(faceDetectionDuration))s")
                                .font(.system(size: isCompact ? 12 : 13, weight: .semibold))
                                .foregroundStyle(Color.primary.opacity(0.65))
                                .monospacedDigit()
                        }
                        Slider(value: $faceDetectionDuration, in: 2...10, step: 1)
                            .controlSize(isCompact ? .small : .regular)
                            .accessibilityLabel("Face detection duration")
                    }
                    .foregroundStyle(Color.primary.opacity(0.92))
                    .padding(.vertical, isCompact ? 10 : 12)
                }
            }

            animationSettings(isCompact: isCompact)
        }
    }

    private func animationSettings(isCompact: Bool) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            Text("Animation")
                .font(.system(size: isCompact ? 12 : 13, weight: .medium))
                .foregroundStyle(Color.primary.opacity(0.55))
                .padding(.leading, 6)

            SettingsCard(isCompact: isCompact) {
                SettingsToggleRow("Show animation", isCompact: isCompact) {
                    Toggle("Show animation", isOn: $showAnimation)
                        .labelsHidden()
                        .toggleStyle(.switch)
                        .controlSize(isCompact ? .small : .regular)
                }
                SettingsDivider()

                HStack(alignment: .center, spacing: isCompact ? 10 : 16) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Style")
                            .font(.system(size: isCompact ? 14 : 15, weight: .medium))
                            .foregroundStyle(Color.primary.opacity(0.94))
                        Text("The animation that appears when unlocking your Mac")
                            .font(.system(size: isCompact ? 11 : 12))
                            .foregroundStyle(Color.primary.opacity(0.55))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)

                    HStack(spacing: isCompact ? 8 : 12) {
                        ForEach(UnlockAnimationStyle.allCases) { style in
                            AnimationStyleOption(
                                style: style,
                                isSelected: selectedUnlockAnimationStyle == style,
                                isEnabled: showAnimation,
                                isCompact: isCompact
                            ) {
                                animationStyle = style.rawValue
                            } onPreview: {
                                appDelegate.previewUnlockAnimation(style)
                            }
                        }
                    }
                }
                .padding(.vertical, isCompact ? 10 : 12)
                SettingsDivider()

                SettingsToggleRow(
                    "Show greeting message",
                    subtitle: isCompact ? nil : "Display a welcome after a successful unlock",
                    isCompact: isCompact
                ) {
                    Toggle("Show greeting message", isOn: $showGreeting)
                        .labelsHidden()
                        .toggleStyle(.switch)
                        .controlSize(isCompact ? .small : .regular)
                }
                .disabled(!showAnimation)
                .opacity(showAnimation ? 1 : 0.42)
            }
        }
    }

    private func triggerPicker(isCompact: Bool) -> some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Triggers")
                    .font(.system(size: isCompact ? 13 : 14, weight: .medium))
                Text("Select multiple")
                    .font(.system(size: isCompact ? 11 : 12))
                    .foregroundStyle(Color.primary.opacity(0.48))
            }

            Spacer(minLength: 10)

            HStack(spacing: isCompact ? 8 : 10) {
                TriggerButton(title: "On wake", symbol: "moon.fill", isSelected: triggerOnWake, isCompact: isCompact) {
                    triggerOnWake.toggle()
                }
                TriggerButton(title: "On lock", symbol: "lock.fill", isSelected: triggerOnLock, isCompact: isCompact) {
                    triggerOnLock.toggle()
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .foregroundStyle(Color.primary.opacity(0.92))
        .padding(.vertical, isCompact ? 9 : 11)
    }

    private func appearanceSettings(isCompact: Bool) -> some View {
        VStack(alignment: .leading, spacing: isCompact ? 14 : 18) {
            FaceIdentitySettingsView(appDelegate: appDelegate, isCompact: isCompact)
        }
    }

    private func passwordSettings(isCompact: Bool) -> some View {
        PasswordSettingsView(isCompact: isCompact)
    }

    private func cameraSettings(isCompact: Bool) -> some View {
        CameraSettingsPanel(isCompact: isCompact)
    }

    private func recognitionSettings(isCompact: Bool) -> some View {
        VStack(alignment: .leading, spacing: isCompact ? 14 : 18) {
            SettingsCard(isCompact: isCompact) {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Match confidence")
                        .font(.system(size: isCompact ? 13 : 14, weight: .medium))
                    Slider(
                        value: $matchConfidenceThreshold,
                        in: AppSettings.lessStrictMatchConfidence...AppSettings.moreStrictMatchConfidence,
                        step: AppSettings.defaultMatchConfidence - AppSettings.lessStrictMatchConfidence
                    )
                    .controlSize(isCompact ? .small : .regular)
                    .accessibilityLabel("Match confidence")
                    HStack {
                        Text("Less Strict")
                        Spacer()
                        Text("Default")
                        Spacer()
                        Text("More Strict")
                    }
                    .font(.system(size: isCompact ? 10 : 11))
                    .foregroundStyle(Color.primary.opacity(0.55))
                }
                .foregroundStyle(Color.primary.opacity(0.92))
                .padding(.vertical, isCompact ? 8 : 10)

                SettingsDivider()
                SettingsToggleRow(
                    "Liveness Detection",
                    subtitle: isCompact ? nil : "Requires a small head movement before a match; may increase unlock time.",
                    isCompact: isCompact
                ) {
                    Toggle("Liveness Detection", isOn: $livenessDetection)
                        .labelsHidden()
                        .toggleStyle(.switch)
                        .controlSize(isCompact ? .small : .regular)
                }
            }

        }
    }

    private func aboutSettings(isCompact: Bool) -> some View {
        VStack(alignment: .leading, spacing: isCompact ? 14 : 18) {
            SettingsCard(isCompact: isCompact) {
                HStack(spacing: 14) {
                    Image(nsImage: NSApp.applicationIconImage)
                        .resizable()
                        .frame(width: isCompact ? 44 : 56, height: isCompact ? 44 : 56)
                        .clipShape(RoundedRectangle(cornerRadius: isCompact ? 10 : 13))
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Mac Me In")
                            .font(.system(size: isCompact ? 15 : 18, weight: .semibold))
                        Text("Version \(appVersion)")
                            .font(.system(size: isCompact ? 12 : 13))
                            .foregroundStyle(Color.primary.opacity(0.58))
                    }
                    Spacer()
                }
                .padding(.vertical, 6)
                SettingsDivider()
                SettingsInfoRow(
                    symbol: "faceid",
                    title: "Face Unlock for Mac",
                    detail: "A private, on-device way to unlock your Mac.",
                    isCompact: isCompact
                )
            }
            Link(destination: URL(string: "https://github.com/MihirPetkar108/Mac-Me-In")!) {
                Label("Project on GitHub", systemImage: "link")
                    .font(.system(size: isCompact ? 12 : 13, weight: .semibold))
            }
            .padding(.leading, 8)
        }
    }

    private var launchAtLoginBinding: Binding<Bool> {
        Binding(
            get: { launchAtLogin },
            set: { setLaunchAtLogin($0) }
        )
    }

    private var contentTransition: AnyTransition {
        guard !reduceMotion else { return .identity }
        let travel = 24 * navigationDirection
        return .asymmetric(
            insertion: .offset(x: travel, y: 0).combined(with: .opacity),
            removal: .offset(x: -travel, y: 0).combined(with: .opacity)
        )
    }

    private var sessionScreenTransition: AnyTransition {
        guard !reduceMotion else { return .identity }
        return .opacity.combined(with: .scale(scale: 0.98))
    }

    private var sessionScreenAnimation: Animation? {
        reduceMotion ? nil : .easeInOut(duration: 0.32)
    }

    private var navigationAnimation: Animation? {
        reduceMotion ? nil : .easeInOut(duration: 0.24)
    }

    private func selectSection(_ section: SettingsSection) {
        guard section != selectedSection else { return }
        let sections = SettingsSection.allCases
        guard let currentIndex = sections.firstIndex(of: selectedSection),
              let nextIndex = sections.firstIndex(of: section) else { return }
        navigationDirection = nextIndex >= currentIndex ? 1 : -1
        withAnimation(navigationAnimation) {
            selectedSection = section
        }
    }

    private var selectedUnlockAnimationStyle: UnlockAnimationStyle {
        UnlockAnimationStyle(rawValue: animationStyle) ?? .original
    }

    private var appVersion: String {
        let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "1.0"
        let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String
        return build.map { "\(version) (\($0))" } ?? version
    }

    private func setLaunchAtLogin(_ enabled: Bool) {
        do {
            if enabled {
                try SMAppService.mainApp.register()
            } else {
                try SMAppService.mainApp.unregister()
            }
            launchAtLogin = enabled
        } catch {
            loginError = error.localizedDescription
            isShowingLoginError = true
        }
    }

    private func syncLoginItemStatus() {
        let status = SMAppService.mainApp.status
        launchAtLogin = status == .enabled || status == .requiresApproval
    }

}

private enum SettingsSection: String, CaseIterable, Identifiable {
    case general
    case appearance
    case password
    case camera
    case recognition
    case about

    var id: String { rawValue }

    var title: String {
        switch self {
        case .general: "General"
        case .appearance: "Appearance"
        case .password: "Password"
        case .camera: "Camera"
        case .recognition: "Recognition"
        case .about: "About"
        }
    }

    var subtitle: String {
        switch self {
        case .general: "Make Mac Me In work the way you do."
        case .appearance: "Choose how Mac Me In looks."
        case .password: "Manage your encrypted Mac login credential."
        case .camera: "Configure the camera used for recognition."
        case .recognition: "Tune face matching and liveness detection."
        case .about: "A little more about Mac Me In."
        }
    }

    var symbol: String {
        switch self {
        case .general: "gearshape.fill"
        case .appearance: "face.smiling"
        case .password: "lock.fill"
        case .camera: "video.fill"
        case .recognition: "sparkle"
        case .about: "info.circle.fill"
        }
    }
}

private struct CameraSettingsPanel: View {
    let isCompact: Bool

    @Environment(\.colorScheme) private var colorScheme
    @AppStorage(AppSettings.defaultCameraDevice)
    private var defaultCameraDevice = CameraDeviceSettings.systemDefaultID
    @AppStorage(AppSettings.builtInDisplayCameraDevice)
    private var builtInDisplayCameraDevice = CameraDeviceSettings.systemDefaultID
    @AppStorage(AppSettings.externalDisplayCameraDevice)
    private var externalDisplayCameraDevice = CameraDeviceSettings.systemDefaultID
    @AppStorage(AppSettings.displayOn) private var displayOn = "Built-in Display"

    @State private var cameraOptions: [CameraDeviceOption] = []
    @StateObject private var previewModel = CameraSettingsPreviewModel()

    var body: some View {
        VStack(alignment: .leading, spacing: isCompact ? 14 : 18) {
            SettingsCard(isCompact: isCompact) {
                cameraPickerRow(.defaultCamera, selection: $defaultCameraDevice)
                SettingsDivider()
                cameraPickerRow(.builtInDisplay, selection: $builtInDisplayCameraDevice)
                SettingsDivider()
                cameraPickerRow(.externalDisplay, selection: $externalDisplayCameraDevice)
            }

            Text("Preview")
                .font(.system(size: isCompact ? 12 : 13, weight: .medium))
                .foregroundStyle(Color.primary.opacity(0.55))
                .padding(.leading, 8)

            ZStack {
                if let previewSession = previewModel.previewSession {
                    GeometryReader { geometry in
                        SettingsCameraPreview(session: previewSession)
                            .frame(width: geometry.size.width, height: geometry.size.height)
                            .overlay(alignment: .topTrailing) {
                                Button {
                                    previewModel.stop()
                                } label: {
                                    Image(systemName: "xmark")
                                        .font(.system(size: 10, weight: .semibold))
                                        .foregroundStyle(.white)
                                        .frame(width: 26, height: 26)
                                        .background(.black.opacity(0.55), in: Circle())
                                }
                                .buttonStyle(.plain)
                                .padding(10)
                                .accessibilityLabel("Hide camera preview")
                            }
                    }
                } else if previewModel.isStarting {
                    ProgressView("Starting camera…")
                        .controlSize(.small)
                } else if let errorMessage = previewModel.errorMessage {
                    VStack(spacing: 8) {
                        Text(errorMessage)
                            .font(.system(size: isCompact ? 11 : 12))
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                            .fixedSize(horizontal: false, vertical: true)
                        if !MacPermissions.cameraAuthorized {
                            Button(action: MacPermissions.openCameraSettings) {
                                Text("Open Camera Settings")
                                    .font(.system(size: isCompact ? 11 : 12, weight: .medium))
                                    .foregroundStyle(Color.accentColor)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(16)
                } else {
                    Button(action: showPreview) {
                        Text("Show preview")
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 22)
                            .padding(.vertical, 11)
                            .background(Color.accentColor, in: Capsule())
                            .glassEffect(.regular.interactive(), in: Capsule())
                            .overlay {
                                Capsule()
                                    .strokeBorder(
                                        Color.white.opacity(0.24),
                                        lineWidth: 1
                                    )
                            }
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Show camera preview")
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: isCompact ? 190 : 250)
            .background(
                colorScheme == .dark
                    ? Color.primary.opacity(0.09)
                    : Color.white.opacity(0.94),
                in: RoundedRectangle(
                    cornerRadius: isCompact ? 14 : 18,
                    style: .continuous
                )
            )
            .overlay {
                RoundedRectangle(
                    cornerRadius: isCompact ? 14 : 18,
                    style: .continuous
                )
                .stroke(
                    colorScheme == .dark
                        ? Color.primary.opacity(0.15)
                        : Color.white.opacity(0.65),
                    lineWidth: 1
                )
            }
            .clipShape(
                RoundedRectangle(
                    cornerRadius: isCompact ? 14 : 18,
                    style: .continuous
                )
            )
        }
        .onAppear(perform: refreshCameras)
        .onDisappear(perform: previewModel.stop)
        .onChange(of: defaultCameraDevice) { _, _ in restartPreviewIfNeeded() }
        .onChange(of: builtInDisplayCameraDevice) { _, _ in restartPreviewIfNeeded() }
        .onChange(of: externalDisplayCameraDevice) { _, _ in restartPreviewIfNeeded() }
        .onChange(of: displayOn) { _, _ in restartPreviewIfNeeded() }
    }

    private func cameraPickerRow(
        _ profile: CameraDisplayProfile,
        selection: Binding<String>
    ) -> some View {
        HStack(spacing: 10) {
            Text(profile.title)
                .font(.system(size: isCompact ? 13 : 14, weight: .medium))
                .foregroundStyle(Color.primary.opacity(0.92))
                .lineLimit(1)
            Spacer(minLength: 8)
            Menu {
                Button {
                    selection.wrappedValue = CameraDeviceSettings.systemDefaultID
                } label: {
                    cameraMenuItem(
                        "System default",
                        isSelected: selection.wrappedValue == CameraDeviceSettings.systemDefaultID
                    )
                }
                ForEach(cameraOptions) { option in
                    Button {
                        selection.wrappedValue = option.id
                    } label: {
                        cameraMenuItem(
                            option.name,
                            isSelected: selection.wrappedValue == option.id
                        )
                    }
                }
            } label: {
                HStack(spacing: 8) {
                    Text(cameraSelectionTitle(selection.wrappedValue))
                        .lineLimit(1)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Image(systemName: "chevron.up.chevron.down")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(Color.primary.opacity(0.65))
                }
                .font(.system(size: isCompact ? 11 : 12, weight: .medium))
                .frame(width: isCompact ? 138 : 156, alignment: .leading)
                .padding(.horizontal, 10)
                .padding(.vertical, 10)
                .contentShape(Capsule())
                .glassEffect(.regular.interactive(), in: Capsule())
                .overlay {
                    Capsule()
                        .strokeBorder(
                            Color.primary.opacity(0.16),
                            lineWidth: 1
                        )
                }
            }
            .buttonStyle(.plain)
            .accessibilityLabel(profile.title)
            .accessibilityValue(cameraSelectionTitle(selection.wrappedValue))
        }
        .padding(.vertical, isCompact ? 9 : 11)
    }

    private func cameraSelectionTitle(_ selection: String) -> String {
        if selection == CameraDeviceSettings.systemDefaultID {
            return "System default"
        }
        return cameraOptions.first(where: { $0.id == selection })?.name
            ?? "Unavailable camera"
    }

    private func cameraMenuItem(_ title: String, isSelected: Bool) -> some View {
        HStack {
            Text(title)
            Spacer()
            if isSelected {
                Image(systemName: "checkmark")
            }
        }
    }

    private var selectedPreviewDeviceID: String? {
        CameraDeviceSettings.activeCameraDeviceUniqueID(
            displayPreference: displayOn,
            defaultCameraID: defaultCameraDevice,
            builtInDisplayCameraID: builtInDisplayCameraDevice,
            externalDisplayCameraID: externalDisplayCameraDevice
        )
    }

    private func refreshCameras() {
        cameraOptions = CameraDeviceSettings.availableOptions()
        restartPreviewIfNeeded()
    }

    private func showPreview() {
        previewModel.start(deviceUniqueID: selectedPreviewDeviceID)
    }

    private func restartPreviewIfNeeded() {
        guard previewModel.previewSession != nil || previewModel.isStarting else { return }
        previewModel.start(deviceUniqueID: selectedPreviewDeviceID)
    }
}

@MainActor
private final class CameraSettingsPreviewModel: ObservableObject {
    @Published private(set) var previewSession: AVCaptureSession?
    @Published private(set) var isStarting = false
    @Published private(set) var errorMessage: String?

    private var camera: BackgroundCameraCapture?
    private var requestGeneration: UInt64 = 0
    private var isStoppingCapture = false
    private var pendingStart: (deviceUniqueID: String?, generation: UInt64)?

    func start(deviceUniqueID: String?) {
        requestGeneration &+= 1
        let generation = requestGeneration
        isStarting = true
        errorMessage = nil
        previewSession = nil
        pendingStart = (deviceUniqueID, generation)

        let previousCamera = camera
        camera = nil
        if let previousCamera {
            stopCapture(previousCamera)
        } else {
            startPendingCaptureIfReady()
        }
    }

    func stop() {
        requestGeneration &+= 1
        pendingStart = nil
        isStarting = false
        errorMessage = nil
        previewSession = nil
        let camera = self.camera
        self.camera = nil
        if let camera {
            stopCapture(camera)
        }
    }

    private func stopCapture(_ camera: BackgroundCameraCapture) {
        isStoppingCapture = true
        camera.stop { [weak self] in
            Task { @MainActor in
                guard let self else { return }
                self.isStoppingCapture = false
                self.startPendingCaptureIfReady()
            }
        }
    }

    private func startPendingCaptureIfReady() {
        guard !isStoppingCapture, let pendingStart else { return }
        self.pendingStart = nil
        guard pendingStart.generation == requestGeneration else { return }
        startAfterStopping(
            deviceUniqueID: pendingStart.deviceUniqueID,
            generation: pendingStart.generation
        )
    }

    private func startAfterStopping(deviceUniqueID: String?, generation: UInt64) {
        Task { [weak self] in
            guard let self else { return }
            let authorized = await MacPermissions.requestCameraAccess()
            guard self.requestGeneration == generation else { return }
            guard authorized else {
                self.errorMessage = MacPermissions.cameraPermissionGuidance(
                    for: MacPermissions.cameraAuthorizationStatus
                )
                self.isStarting = false
                return
            }

            let camera = BackgroundCameraCapture(deviceUniqueID: deviceUniqueID)
            camera.onReady = { [weak self] in
                Task { @MainActor in
                    guard let self, self.requestGeneration == generation else { return }
                    // Publish the session only after startRunning() completes.
                    // This lets AVCaptureVideoPreviewLayer create its video
                    // connection before the view configures mirroring.
                    self.previewSession = self.camera?.previewSession
                    self.isStarting = false
                }
            }
            camera.onFailure = { [weak self] message in
                Task { @MainActor in self?.finishWithError(message, generation: generation) }
            }
            camera.onPermissionFailure = { [weak self] message in
                Task { @MainActor in self?.finishWithError(message, generation: generation) }
            }
            self.camera = camera
            camera.start()
        }
    }

    private func finishWithError(_ message: String, generation: UInt64) {
        guard requestGeneration == generation else { return }
        errorMessage = message
        isStarting = false
        previewSession = nil
        let camera = self.camera
        self.camera = nil
        if let camera {
            stopCapture(camera)
        }
    }
}

private struct SettingsCameraPreview: NSViewRepresentable {
    let session: AVCaptureSession

    func makeNSView(context: Context) -> SettingsCameraPreviewContainer {
        let view = SettingsCameraPreviewContainer()
        view.setSession(session)
        return view
    }

    func updateNSView(_ nsView: SettingsCameraPreviewContainer, context: Context) {
        nsView.setSession(session)
    }
}

private final class SettingsCameraPreviewContainer: NSView {
    private let cameraLayer = AVCaptureVideoPreviewLayer()

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer = CALayer()
        layer?.addSublayer(cameraLayer)
        cameraLayer.videoGravity = .resizeAspectFill
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        wantsLayer = true
        layer = CALayer()
        layer?.addSublayer(cameraLayer)
        cameraLayer.videoGravity = .resizeAspectFill
    }

    override func layout() {
        super.layout()
        cameraLayer.frame = bounds
        configurePreviewMirroring()
    }

    func setSession(_ session: AVCaptureSession) {
        if cameraLayer.session !== session {
            cameraLayer.session = session
        }
        // The representable can be created before the capture session starts,
        // when AVFoundation has not created the preview connection yet. SwiftUI
        // updates this view again when the model publishes its ready state, so
        // reapply mirroring even when the session itself has not changed.
        configurePreviewMirroring()
    }

    private func configurePreviewMirroring() {
        guard let connection = cameraLayer.connection,
              connection.isVideoMirroringSupported else { return }
        connection.automaticallyAdjustsVideoMirroring = false
        connection.isVideoMirrored = true
    }
}

private struct PasswordSettingsView: View {
    let isCompact: Bool

    @State private var hasEncryptedPassword = false
    @State private var isShowingDetails = false
    @State private var isShowingPasswordChange = false
    @State private var credentialStatusError: String?

    private var passwordStatusTitle: String {
        if credentialStatusError != nil {
            return "Password status unavailable"
        }
        return hasEncryptedPassword ? "Password encrypted" : "No password saved"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: isCompact ? 12 : 16) {
            SettingsCard(isCompact: isCompact) {
                Button {
                    withAnimation(.easeInOut(duration: 0.22)) {
                        isShowingDetails.toggle()
                    }
                } label: {
                    HStack(spacing: 12) {
                        Text(passwordStatusTitle)
                            .font(.system(size: isCompact ? 14 : 16, weight: .medium))
                            .foregroundStyle(Color.primary.opacity(0.94))
                        Spacer(minLength: 8)
                        Image(systemName: "lock.fill")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(Color.primary.opacity(0.72))
                        Image(systemName: isShowingDetails ? "chevron.up" : "chevron.down")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(Color.primary.opacity(0.48))
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .contentShape(Rectangle())
                    .padding(.vertical, isCompact ? 11 : 14)
                }
                .buttonStyle(.plain)
                .accessibilityHint("Show details about how your saved credential is protected")

                if isShowingDetails {
                    SettingsDivider()
                    SettingsInfoRow(
                        symbol: "lock.shield.fill",
                        title: "Protected settings",
                        detail: "Settings are protected by your Mac Me In session authorization.",
                        isCompact: isCompact
                    )
                    SettingsDivider()
                    SettingsInfoRow(
                        symbol: "key.horizontal.fill",
                        title: "Credentials stay in Keychain",
                        detail: "Your saved sign-in credential is encrypted and stored using macOS Keychain protection.",
                        isCompact: isCompact
                    )
                    SettingsDivider()
                    SettingsInfoRow(
                        symbol: "checkmark.shield.fill",
                        title: "Secure sign-in verification",
                        detail: "Face Unlock verifies the secure macOS password field before submitting a credential.",
                        isCompact: isCompact
                    )
                    SettingsDivider()
                    SettingsInfoRow(
                        symbol: "hand.raised.fill",
                        title: "Your data stays private",
                        detail: "Face matching and enrollment data remain on this Mac.",
                        isCompact: isCompact
                    )
                    SettingsDivider()
                    SettingsInfoRow(
                        symbol: "camera.fill",
                        title: "Camera access",
                        detail: MacPermissions.cameraAuthorized
                            ? "The camera activates only during Face Unlock or when preview is explicitly shown. Preview is not recorded or saved."
                            : "Grant camera permission to use Face Unlock and preview. Preview is not recorded or saved.",
                        isCompact: isCompact
                    )
                    Link(destination: URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera")!) {
                        Label("Manage Camera Permission", systemImage: "camera")
                            .font(.system(size: isCompact ? 12 : 13, weight: .semibold))
                    }
                    .padding(.leading, 8)
                }

                SettingsDivider()
                HStack(spacing: 12) {
                    Text(hasEncryptedPassword ? "Change password" : "Set password")
                        .font(.system(size: isCompact ? 14 : 15, weight: .medium))
                        .foregroundStyle(Color.primary.opacity(0.94))
                    Spacer(minLength: 8)
                    Button {
                        isShowingPasswordChange = true
                    } label: {
                        Text(hasEncryptedPassword ? "Change" : "Set")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(.white)
                            .frame(minWidth: 72)
                            .frame(height: 28)
                            .background(Color.blue, in: Capsule())
                    }
                    .buttonStyle(.plain)
                }
                .padding(.vertical, isCompact ? 9 : 11)
            }

            if let credentialStatusError {
                Text("Could not check the saved credential: \(credentialStatusError)")
                    .font(.system(size: isCompact ? 11 : 12))
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 8)
            }
        }
        .sheet(isPresented: $isShowingPasswordChange, onDismiss: refreshPasswordStatus) {
            ChangeSavedPasswordView()
        }
        .onAppear(perform: refreshPasswordStatus)
    }

    private func refreshPasswordStatus() {
        do {
            hasEncryptedPassword = try CredentialVault.hasStoredPassword()
            credentialStatusError = nil
        } catch {
            credentialStatusError = error.localizedDescription
        }
    }
}

private struct ChangeSavedPasswordView: View {
    @Environment(\.dismiss) private var dismiss

    @State private var password = ""
    @State private var confirmation = ""
    @State private var isSaving = false
    @State private var saveError: String?

    private var passwordsMatch: Bool {
        !password.isEmpty && password == confirmation
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Change password")
                .font(.system(size: 20, weight: .semibold))

            Text("Enter your current Mac login password. It will replace the encrypted credential Face Unlock uses.")
                .font(.system(size: 13))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            SecureField("Mac login password", text: $password)
                .textFieldStyle(.roundedBorder)
                .disabled(isSaving)
            SecureField("Confirm password", text: $confirmation)
                .textFieldStyle(.roundedBorder)
                .disabled(isSaving)
                .onSubmit(savePassword)

            if !confirmation.isEmpty && !passwordsMatch {
                Text("Passwords do not match.")
                    .font(.system(size: 12))
                    .foregroundStyle(.red)
            }
            if let saveError {
                Text(saveError)
                    .font(.system(size: 12))
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Spacer(minLength: 0)
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) {
                    dismiss()
                }
                .disabled(isSaving)
                Button("Change", action: savePassword)
                    .buttonStyle(.borderedProminent)
                    .disabled(!passwordsMatch || isSaving)
            }
        }
        .padding(24)
        .frame(width: 420, height: 330)
    }

    private func savePassword() {
        guard passwordsMatch else { return }
        guard CredentialVault.isSessionAuthorized else {
            saveError = "Unlock the Mac Me In session before changing the saved password."
            return
        }

        var passwordData = Data(password.utf8)
        password = ""
        confirmation = ""
        saveError = nil
        isSaving = true

        Task { @MainActor in
            defer {
                passwordData.resetBytes(in: 0..<passwordData.count)
                isSaving = false
            }
            do {
                try await CredentialVault.savePassword(passwordData)
                dismiss()
            } catch {
                saveError = error.localizedDescription
            }
        }
    }
}

private struct SettingsWindowConfigurator: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView {
        SettingsWindowView()
    }

    func updateNSView(_ nsView: NSView, context: Context) {}
}

private final class SettingsWindowView: NSView {
    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()

        guard let window else { return }

        window.identifier = SettingsWindowActivation.windowIdentifier

        window.styleMask.insert(.resizable)
        window.isOpaque = true
        window.backgroundColor = .clear
        window.alphaValue = 1.0

        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden

        window.contentMinSize = NSSize(width: 420, height: 480)

        DispatchQueue.main.async {
            NSApp.activate(ignoringOtherApps: true)
            window.makeKeyAndOrderFront(nil)
        }
    }
}

private struct FaceIdentitySettingsView: View {
    @ObservedObject var appDelegate: AppDelegate
    let isCompact: Bool

    @State private var identities: [LocalFaceIdentity] = []
    @State private var managementError: String?
    @State private var identityToDelete: LocalFaceIdentity?
    @State private var isShowingDeletionConfirmation = false

    private var canAddIdentity: Bool {
        identities.count < LocalFaceStore.maximumIdentityCount
    }

    var body: some View {
        VStack(alignment: .leading, spacing: isCompact ? 12 : 16) {
            SettingsCard(isCompact: isCompact) {
                HStack(alignment: .top, spacing: 12) {
                    VStack(alignment: .leading, spacing: 7) {
                        Text("Face encrypted")
                            .font(.system(size: isCompact ? 14 : 16, weight: .semibold))
                            .foregroundStyle(Color.primary.opacity(0.94))
                        Text("Enroll separate identities to use Mac Me In with multiple people, accessories (e.g. glasses), facial expressions, or new lighting environments. This improves recognition quality.")
                            .font(.system(size: isCompact ? 12 : 14))
                            .foregroundStyle(Color.primary.opacity(0.55))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)

                    Image(systemName: "lock.fill")
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(Color.primary.opacity(0.72))
                        .padding(.top, 2)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.vertical, isCompact ? 8 : 10)
            }

            identityHeader
            identityList
        }
        .alert("Remove Face Identity?", isPresented: $isShowingDeletionConfirmation) {
            Button("Remove", role: .destructive) {
                if let identityToDelete {
                    deleteIdentity(identityToDelete)
                }
            }
            Button("Cancel", role: .cancel) {
                identityToDelete = nil
            }
        } message: {
            Text("The saved face profile for \(identityToDelete?.displayName ?? "this user") will be removed from this Mac.")
        }
        .alert("Couldn’t Update Face Identities", isPresented: errorAlertIsPresented) {
            Button("OK", role: .cancel) {
                managementError = nil
            }
        } message: {
            Text(managementError ?? "An unexpected error occurred.")
        }
        .onAppear(perform: refreshIdentities)
        .onChange(of: appDelegate.faceIdentityRevision) { _, _ in
            refreshIdentities()
        }
    }

    private var identityHeader: some View {
        HStack {
            Text("Identities")
                .font(.system(size: isCompact ? 13 : 14, weight: .semibold))
                .foregroundStyle(Color.primary.opacity(0.58))
                .padding(.leading, 6)
            Spacer()
            Button(action: appDelegate.addFaceIdentity) {
                Image(systemName: "plus")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(canAddIdentity ? Color.primary.opacity(0.72) : Color.primary.opacity(0.28))
                    .frame(width: 30, height: 30)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(!canAddIdentity)
            .help(canAddIdentity ? "Add identity" : "Up to three identities can be added")
            .accessibilityLabel("Add face identity")
        }
    }

    private var identityList: some View {
        SettingsCard(isCompact: isCompact) {
            if identities.isEmpty {
                Text("No face identities registered.")
                    .font(.system(size: isCompact ? 12 : 13))
                    .foregroundStyle(Color.primary.opacity(0.55))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, isCompact ? 11 : 13)
            } else {
                ForEach(identities) { identity in
                    if identity.id != identities.first?.id {
                        SettingsDivider()
                    }
                    FaceIdentityRow(
                        identity: identity,
                        isCompact: isCompact,
                        onEnabledChange: { enabled in
                            setIdentity(identity, enabled: enabled)
                        },
                        onRecapture: {
                            appDelegate.recaptureFaceIdentity(identity)
                        },
                        onDelete: {
                            identityToDelete = identity
                            isShowingDeletionConfirmation = true
                        }
                    )
                }
            }
        }
    }

    private var errorAlertIsPresented: Binding<Bool> {
        Binding(
            get: { managementError != nil },
            set: { isPresented in
                if !isPresented {
                    managementError = nil
                }
            }
        )
    }

    private func refreshIdentities() {
        do {
            identities = try LocalFaceStore.registeredIdentities()
        } catch {
            managementError = error.localizedDescription
        }
    }

    private func setIdentity(_ identity: LocalFaceIdentity, enabled: Bool) {
        do {
            try LocalFaceStore.setIdentity(identity.username, enabled: enabled)
            refreshIdentities()
        } catch {
            managementError = error.localizedDescription
        }
    }

    private func deleteIdentity(_ identity: LocalFaceIdentity) {
        do {
            try LocalFaceStore.removeIdentity(identity.username)
            identityToDelete = nil
            refreshIdentities()
        } catch {
            managementError = error.localizedDescription
        }
    }
}

private struct FaceIdentityRow: View {
    let identity: LocalFaceIdentity
    let isCompact: Bool
    let onEnabledChange: (Bool) -> Void
    let onRecapture: () -> Void
    let onDelete: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: isCompact ? 10 : 12) {
            HStack {
                Text(identity.displayName)
                    .font(.system(size: isCompact ? 13 : 14, weight: .medium))
                    .foregroundStyle(Color.primary.opacity(0.88))
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                    .background(Color.primary.opacity(0.10), in: Capsule())

                Spacer()

                Toggle(
                    identity.displayName,
                    isOn: Binding(
                        get: { identity.isEnabled },
                        set: onEnabledChange
                    )
                )
                .labelsHidden()
                .toggleStyle(.switch)
                .controlSize(isCompact ? .small : .regular)
            }

            HStack(spacing: 10) {
                Spacer()
                Button(action: onRecapture) {
                    Label("Recapture", systemImage: "arrow.clockwise")
                        .font(.system(size: isCompact ? 11 : 12, weight: .semibold))
                        .padding(.horizontal, 13)
                        .padding(.vertical, 7)
                        .background(Color.primary.opacity(0.10), in: Capsule())
                }
                .buttonStyle(.plain)

                Button(action: onDelete) {
                    Image(systemName: "trash")
                        .font(.system(size: 13, weight: .medium))
                        .frame(width: 32, height: 32)
                        .background(Color.primary.opacity(0.10), in: Circle())
                }
                .buttonStyle(.plain)
                .help("Remove identity")
                .accessibilityLabel("Remove \(identity.displayName)")
            }
            .foregroundStyle(Color.primary.opacity(0.82))
        }
        .padding(.vertical, isCompact ? 8 : 10)
    }
}

private struct LockedSettingsView: View {
    let unlock: () -> Void

    var body: some View {
        VStack(spacing: 16) {
            Image(systemName: "lock.fill")
                .font(.system(size: 40, weight: .medium))
                .foregroundStyle(Color.primary.opacity(0.58))

            Text("Mac Me In is Off")
                .font(.title3.weight(.semibold))
                .foregroundStyle(Color.primary.opacity(0.72))

            Button(action: unlock) {
                Text("Unlock Session")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 15)
                    .padding(.vertical, 10)
                    .background(Color.accentColor, in: Capsule())
            }
            .buttonStyle(.plain)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

private struct SettingsTabBar: View {
    let selectedSection: SettingsSection
    let namespace: Namespace.ID
    let reduceMotion: Bool
    let availableWidth: CGFloat
    let onSelect: (SettingsSection) -> Void

    @Environment(\.colorScheme) private var colorScheme

    private var isTight: Bool {
        availableWidth < 540
    }

    private var selectedBackground: Color {
        colorScheme == .dark
            ? Color.white.opacity(0.20)
            : Color.white.opacity(0.38)
    }

    private var selectedBorder: Color {
        colorScheme == .dark
            ? Color.white.opacity(0.30)
            : Color.white.opacity(0.55)
    }

    var body: some View {
        GlassEffectContainer(spacing: 6) {
            HStack(spacing: isTight ? 2 : 4) {
                ForEach(SettingsSection.allCases) { section in
                    let isSelected = selectedSection == section

                    Button {
                        onSelect(section)
                    } label: {
                        HStack(spacing: isTight ? 5 : 7) {
                            Image(systemName: section.symbol)
                                .font(
                                    .system(
                                        size: isTight ? 15 : 17,
                                        weight: .semibold
                                    )
                                )

                            if isSelected {
                                Text(section.title)
                                    .font(
                                        .system(
                                            size: isTight ? 13 : 14,
                                            weight: .semibold
                                        )
                                    )
                                    .lineLimit(1)
                                    .fixedSize(
                                        horizontal: true,
                                        vertical: false
                                    )
                                    .transition(
                                        .opacity.combined(
                                            with: .scale(scale: 0.92)
                                        )
                                    )
                            }
                        }
                        .foregroundStyle(
                            isSelected
                                ? Color.primary
                                : Color.primary.opacity(0.85)
                        )
                        .frame(
                            minWidth: isTight ? 32 : 38,
                            minHeight: isTight ? 38 : 44
                        )
                        .padding(
                            .horizontal,
                            isSelected
                                ? (isTight ? 10 : 13)
                                : (isTight ? 2 : 5)
                        )
                        .contentShape(Capsule())
                        .background {
                            if isSelected {
                                Capsule()
                                    .fill(selectedBackground)
                                    .matchedGeometryEffect(
                                        id: "selectedSettingsTab",
                                        in: namespace
                                    )
                            }
                        }
                        .overlay {
                            if isSelected {
                                Capsule()
                                    .strokeBorder(
                                        selectedBorder,
                                        lineWidth: 1
                                    )
                            }
                        }
                        .glassEffect(
                            isSelected
                                ? .regular.interactive()
                                : .identity,
                            in: Capsule()
                        )
                    }
                    .buttonStyle(.plain)
                    .help(section.title)
                    .accessibilityLabel(section.title)
                    .accessibilityAddTraits(
                        isSelected ? .isSelected : []
                    )
                }
            }
            .fixedSize(horizontal: true, vertical: false)
            .padding(isTight ? 6 : 8)
            .glassEffect(.regular, in: Capsule())
            .overlay {
                Capsule()
                    .strokeBorder(
                        Color.primary.opacity(
                            colorScheme == .dark ? 0.22 : 0.20
                        ),
                        lineWidth: 1
                    )
            }
            .shadow(
                color: .black.opacity(0.25),
                radius: 14,
                y: 6
            )
            .frame(maxWidth: .infinity)
            .padding(.horizontal, 12)
        }
        .animation(
            reduceMotion ? nil : .easeInOut(duration: 0.24),
            value: selectedSection
        )
    }
}

private struct SettingsCard<Content: View>: View {
    let isCompact: Bool
    @ViewBuilder var content: Content
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        VStack(spacing: 0) {
            content
        }
        .padding(.horizontal, isCompact ? 12 : 16)
        .padding(.vertical, isCompact ? 6 : 8)
        .background(
            colorScheme == .dark
                ? Color.primary.opacity(0.09)
                : Color.white.opacity(0.94),
            in: RoundedRectangle(
                cornerRadius: isCompact ? 14 : 18,
                style: .continuous
            )
        )
        .overlay {
            RoundedRectangle(cornerRadius: isCompact ? 14 : 18, style: .continuous)
                .stroke(
                    colorScheme == .dark ? Color.primary.opacity(0.15) : Color.white.opacity(0.65),
                    lineWidth: 1
                )
        }
    }
}

private struct SettingsToggleRow<Control: View>: View {
    let title: String
    let subtitle: String?
    let isCompact: Bool
    @ViewBuilder let control: Control

    init(
        _ title: String,
        subtitle: String? = nil,
        isCompact: Bool = false,
        @ViewBuilder control: () -> Control
    ) {
        self.title = title
        self.subtitle = subtitle
        self.isCompact = isCompact
        self.control = control()
    }

    var body: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.system(size: isCompact ? 14 : 15, weight: .medium))
                    .foregroundStyle(Color.primary.opacity(0.94))
                if let subtitle {
                    Text(subtitle)
                        .font(.system(size: isCompact ? 12 : 13))
                        .foregroundStyle(Color.primary.opacity(0.5))
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 10)
            control
        }
        .padding(.vertical, isCompact ? 11 : 13)
    }
}

private struct SettingsInfoRow: View {
    let symbol: String
    let title: String
    let detail: String
    let isCompact: Bool

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: symbol)
                .font(.system(size: isCompact ? 16 : 18, weight: .medium))
                .foregroundStyle(Color.primary.opacity(0.7))
                .frame(width: 22)
                .padding(.top, 2)
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.system(size: isCompact ? 14 : 15, weight: .medium))
                    .foregroundStyle(Color.primary.opacity(0.94))
                Text(detail)
                    .font(.system(size: isCompact ? 12 : 13))
                    .foregroundStyle(Color.primary.opacity(0.52))
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(.vertical, isCompact ? 11 : 14)
    }
}

private struct SettingsInfoCard: View {
    let title: String
    let detail: String
    let isCompact: Bool
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.system(size: isCompact ? 14 : 15, weight: .semibold))
                .foregroundStyle(Color.primary.opacity(0.9))
            Text(detail)
                .font(.system(size: isCompact ? 12 : 13))
                .foregroundStyle(Color.primary.opacity(0.56))
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(isCompact ? 14 : 18)
        .background(
            colorScheme == .dark
                ? Color.primary.opacity(0.08)
                : Color.white.opacity(0.90),
            in: RoundedRectangle(
                cornerRadius: isCompact ? 12 : 16,
                style: .continuous
            )
        )
        .overlay {
            RoundedRectangle(cornerRadius: isCompact ? 12 : 16)
                .stroke(
                    colorScheme == .dark ? Color.primary.opacity(0.13) : Color.gray.opacity(0.22),
                    lineWidth: 1
                )
        }
    }
}

private struct SettingsDivider: View {
    var body: some View {
        Rectangle()
            .fill(Color.primary.opacity(0.09))
            .frame(height: 1)
    }
}

private struct TriggerButton: View {
    let title: String
    let symbol: String
    let isSelected: Bool
    let isCompact: Bool
    let action: () -> Void
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Button(action: action) {
            VStack(spacing: isCompact ? 4 : 6) {
                Image(systemName: symbol)
                    .font(.system(size: isCompact ? 16 : 18, weight: .medium))
                    .frame(width: isCompact ? 60 : 72, height: isCompact ? 44 : 52)
                    .background(
                        isSelected
                            ? Color.accentColor.opacity(0.14)
                            : (colorScheme == .dark
                                ? Color.primary.opacity(0.08)
                                : Color(red: 0.84, green: 0.88, blue: 0.93)),
                        in: RoundedRectangle(cornerRadius: 10, style: .continuous)
                    )
                    .overlay {
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .stroke(isSelected ? Color.accentColor : Color.primary.opacity(0.13), lineWidth: isSelected ? 1.5 : 1)
                    }
                Text(title)
                    .font(.system(size: isCompact ? 12 : 13, weight: .medium))
                    .lineLimit(1)
                    .minimumScaleFactor(0.85)
            }
            .foregroundStyle(Color.primary.opacity(0.9))
            .padding(2)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}

private struct AnimationStyleOption: View {
    let style: UnlockAnimationStyle
    let isSelected: Bool
    let isEnabled: Bool
    let isCompact: Bool
    let action: () -> Void
    let onPreview: () -> Void

    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Button {
            action()
            onPreview()
        } label: {
            VStack(spacing: isCompact ? 5 : 7) {
                ZStack {
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .fill(
                            colorScheme == .dark
                                ? Color.white.opacity(isSelected ? 0.10 : 0.05)
                                : Color.gray.opacity(isSelected ? 0.14 : 0.08)
                        )

                    if style == .minimal {
                        minimalPreview
                    } else {
                        originalPreview
                    }
                }
                .frame(width: isCompact ? 108 : 128, height: isCompact ? 80 : 94)
                .overlay {
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(
                            isSelected
                                ? Color.accentColor
                                : (colorScheme == .dark
                                    ? Color.white.opacity(0.15)
                                    : Color.gray.opacity(0.30)),
                            lineWidth: isSelected ? 2 : 1
                        )
                }

                Text(style.title)
                    .font(.system(size: isCompact ? 12 : 14, weight: isSelected ? .bold : .medium))
                    .foregroundStyle(
                        isSelected
                            ? (colorScheme == .dark ? Color.white : Color.primary)
                            : Color.primary.opacity(0.55)
                    )
                    .lineLimit(1)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!isEnabled)
        .opacity(isEnabled ? 1 : 0.42)
        .accessibilityLabel("\(style.title) unlock animation")
        .accessibilityHint("Select this style and preview it on the notch")
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }

    private var minimalPreview: some View {
        HStack(spacing: 12) {
            Image(systemName: "lock.fill")
                .font(.system(size: isCompact ? 12 : 14, weight: .semibold))
                .foregroundStyle(.white)
            Spacer(minLength: 0)

            Image(systemName: "faceid")
                .font(.system(size: isCompact ? 22 : 26, weight: .regular))
                .foregroundStyle(FaceIDIndicator.blueTint)
        }
        .padding(.horizontal, 12)
        .frame(width: isCompact ? 88 : 100, height: isCompact ? 34 : 40)
        .background(Color.black, in: Capsule())
        .overlay(Capsule().stroke(Color.white.opacity(0.12), lineWidth: 1))
        .shadow(color: .black.opacity(0.24), radius: 5, y: 2)
    }

    private var originalPreview: some View {
        Image(systemName: "faceid")
        .font(.system(size: isCompact ? 34 : 40, weight: .regular))
        .foregroundStyle(FaceIDIndicator.blueTint)
        .frame(width: isCompact ? 60 : 70, height: isCompact ? 60 : 70)
        .background(
            Color.black,
            in: RoundedRectangle(cornerRadius: isCompact ? 17 : 20, style: .continuous)
        )
    }
}
