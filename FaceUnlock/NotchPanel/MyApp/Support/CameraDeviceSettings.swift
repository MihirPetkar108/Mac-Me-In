import AVFoundation
import CoreGraphics
import Foundation

struct CameraDeviceOption: Identifiable, Hashable {
    let id: String
    let name: String
}

enum CameraDisplayProfile: String, CaseIterable, Identifiable {
    case defaultCamera
    case builtInDisplay
    case externalDisplay

    var id: String { rawValue }

    var title: String {
        switch self {
        case .defaultCamera: "Default"
        case .builtInDisplay: "Built-in display"
        case .externalDisplay: "External display"
        }
    }

    var settingKey: String {
        switch self {
        case .defaultCamera: AppSettings.defaultCameraDevice
        case .builtInDisplay: AppSettings.builtInDisplayCameraDevice
        case .externalDisplay: AppSettings.externalDisplayCameraDevice
        }
    }
}

enum CameraDeviceSettings {
    static let systemDefaultID = "system-default"

    static func availableCaptureDevices() -> [AVCaptureDevice] {
        var deviceTypes: [AVCaptureDevice.DeviceType] = [
            .builtInWideAngleCamera,
            .externalUnknown
        ]
        if #available(macOS 14.0, *) {
            deviceTypes.append(.continuityCamera)
            deviceTypes.append(.deskViewCamera)
        }
        return AVCaptureDevice.DiscoverySession(
            deviceTypes: deviceTypes,
            mediaType: .video,
            position: .unspecified
        ).devices
    }

    static func availableOptions() -> [CameraDeviceOption] {
        availableCaptureDevices()
            .map { CameraDeviceOption(id: $0.uniqueID, name: $0.localizedName) }
            .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    static func activeCameraDeviceUniqueID() -> String? {
        let defaults = UserDefaults.standard
        return activeCameraDeviceUniqueID(
            displayPreference: defaults.string(forKey: AppSettings.displayOn) ?? "Built-in Display",
            defaultCameraID: defaults.string(forKey: AppSettings.defaultCameraDevice),
            builtInDisplayCameraID: defaults.string(forKey: AppSettings.builtInDisplayCameraDevice),
            externalDisplayCameraID: defaults.string(forKey: AppSettings.externalDisplayCameraDevice)
        )
    }

    static func activeCameraDeviceUniqueID(
        displayPreference: String,
        defaultCameraID: String?,
        builtInDisplayCameraID: String?,
        externalDisplayCameraID: String?
    ) -> String? {
        let profile: CameraDisplayProfile
        if displayPreference == "Built-in Display" {
            profile = .builtInDisplay
        } else if CGDisplayIsBuiltin(CGMainDisplayID()) != 0 {
            profile = .builtInDisplay
        } else {
            profile = .externalDisplay
        }

        let profileSelection: String?
        switch profile {
        case .defaultCamera:
            profileSelection = defaultCameraID
        case .builtInDisplay:
            profileSelection = builtInDisplayCameraID
        case .externalDisplay:
            profileSelection = externalDisplayCameraID
        }
        if let profileSelection, profileSelection != systemDefaultID {
            return profileSelection
        }

        guard profile != .defaultCamera,
              let defaultCameraID,
              defaultCameraID != systemDefaultID
        else {
            return nil
        }
        return defaultCameraID
    }
}
