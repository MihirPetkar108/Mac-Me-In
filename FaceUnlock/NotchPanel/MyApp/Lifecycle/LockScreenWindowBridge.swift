import AppKit
import Darwin
import OSLog

/// Optional lock-screen visibility bridge adapted from the MIT-licensed Glance
/// project. It uses undocumented SkyLight symbols and disables lock-screen
/// scanning if the bridge cannot be initialized or delegated.
final class LockScreenWindowBridge {
    static let shared = LockScreenWindowBridge()
    private static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "Mac-Me-In", category: "LockScreenBridge")

    private typealias ConnectionID = @convention(c) () -> Int32
    private typealias CreateSpace = @convention(c) (Int32, Int32, Int32) -> Int32
    private typealias SetSpaceLevel = @convention(c) (Int32, Int32, Int32) -> Int32
    private typealias ShowSpaces = @convention(c) (Int32, CFArray) -> Int32
    private typealias AddWindows = @convention(c) (Int32, Int32, CFArray, Int32) -> Int32
    private typealias RemoveWindows = @convention(c) (Int32, CFArray, CFArray) -> Int32

    private let framework: UnsafeMutableRawPointer?
    private let connection: Int32
    private let space: Int32
    private let addWindows: AddWindows?
    private let removeWindows: RemoveWindows?
    private var delegatedWindowIDs = Set<Int>()

    var isAvailable: Bool { framework != nil && space != 0 && addWindows != nil && removeWindows != nil }

    private init() {
        framework = dlopen("/System/Library/PrivateFrameworks/SkyLight.framework/Versions/A/SkyLight", RTLD_NOW)
        guard let framework,
              let connectionSymbol = dlsym(framework, "SLSMainConnectionID"),
              let createSymbol = dlsym(framework, "SLSSpaceCreate"),
              let levelSymbol = dlsym(framework, "SLSSpaceSetAbsoluteLevel"),
              let showSymbol = dlsym(framework, "SLSShowSpaces"),
              let addSymbol = dlsym(framework, "SLSSpaceAddWindowsAndRemoveFromSpaces"),
              let removeSymbol = dlsym(framework, "SLSRemoveWindowsFromSpaces") else {
            self.connection = 0
            self.space = 0
            self.addWindows = nil
            self.removeWindows = nil
            Self.logger.error("SkyLight lock-screen bridge is unavailable: required symbols could not be resolved")
            return
        }
        let getConnection = unsafeBitCast(connectionSymbol, to: ConnectionID.self)
        let createSpace = unsafeBitCast(createSymbol, to: CreateSpace.self)
        let setLevel = unsafeBitCast(levelSymbol, to: SetSpaceLevel.self)
        let showSpaces = unsafeBitCast(showSymbol, to: ShowSpaces.self)
        self.connection = getConnection()
        self.space = createSpace(self.connection, 1, 0)
        self.addWindows = unsafeBitCast(addSymbol, to: AddWindows.self)
        self.removeWindows = unsafeBitCast(removeSymbol, to: RemoveWindows.self)
        _ = setLevel(self.connection, self.space, 400)
        _ = showSpaces(self.connection, [self.space] as CFArray)
        Self.logger.info("SkyLight lock-screen bridge initialized; available: \(self.isAvailable, privacy: .public)")
    }

    @discardableResult
    func delegate(_ window: NSWindow) -> Bool {
        guard isAvailable else {
            Self.logger.error("Cannot delegate notch: SkyLight bridge is unavailable")
            return false
        }
        guard MacLockMonitor.isActuallyLocked() else {
            Self.logger.error("Cannot delegate notch: session is not locked")
            return false
        }
        guard !delegatedWindowIDs.contains(window.windowNumber), let addWindows else {
            Self.logger.error("Cannot delegate notch: window is already delegated or API is missing")
            return false
        }
        let result = addWindows(connection, space, [window.windowNumber] as CFArray, 7)
        guard result == 0 else {
            Self.logger.error("SkyLight failed to move notch into lock space; status: \(result, privacy: .public)")
            return false
        }
        delegatedWindowIDs.insert(window.windowNumber)
        Self.logger.info("Notch window delegated into lock space")
        return true
    }

    func undelegate(_ window: NSWindow) {
        guard delegatedWindowIDs.remove(window.windowNumber) != nil,
              let removeWindows else { return }
        _ = removeWindows(connection, [window.windowNumber] as CFArray, [space] as CFArray)
    }
}
