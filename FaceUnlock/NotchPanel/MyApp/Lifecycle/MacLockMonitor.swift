import AppKit
import CoreGraphics
import Foundation
import OSLog

enum MacLockEvent: String {
    case locked
    case relocked
    case unlocked
    case willSleep
    case woke
    case screenSaverStarted
    case screenSaverStopped
}

enum MacSessionLifecycle: String {
    case sleeping
    case waking
    case locked
    case faceRecognitionActive
    case authenticationPending
    case unlocked
}

/// Notifications wake the coordinator; the CoreGraphics session query remains
/// the fail-closed authority before any scan or credential action.
@MainActor
final class MacLockMonitor {
    private static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "Mac-Me-In", category: "LockMonitor")
    var onEvent: ((MacLockEvent) -> Void)?
    private(set) var isSleeping = false
    private(set) var isScreenSaverActive = false
    private(set) var lifecycle: MacSessionLifecycle
    private var distributedObservers: [NSObjectProtocol] = []
    private var workspaceObservers: [NSObjectProtocol] = []
    private var sessionPollTimer: Timer?
    private var wakeReconciliationWorkItem: DispatchWorkItem?
    private var unlockHintReconciliationWorkItem: DispatchWorkItem?
    private var wakeStateSettlesAt = Date.distantPast
    private var hasPendingWakeReconciliation = false
    private var hasPendingUnlockNotification = false
    private var unlockHintDeadline = Date.distantPast
    private var unlockedWakeStateReadCount = 0
    private var hasEmittedWakeForCurrentSleep = false
    private var lastKnownLockedState: Bool
    private var hasLoggedLockQueryUnavailable = false

    init() {
        lastKnownLockedState = Self.isActuallyLocked()
        lifecycle = lastKnownLockedState ? .locked : .unlocked
        Self.logger.info("Lock monitor initialized; initial locked state: \(self.lastKnownLockedState, privacy: .public)")
        observeDistributedLockEvents()
        observeWorkspacePowerEvents()
        startSessionStatePolling()
    }

    deinit {
        sessionPollTimer?.invalidate()
        wakeReconciliationWorkItem?.cancel()
        unlockHintReconciliationWorkItem?.cancel()
        let distributedCenter = DistributedNotificationCenter.default()
        for observer in distributedObservers { distributedCenter.removeObserver(observer) }
        let workspaceCenter = NSWorkspace.shared.notificationCenter
        for observer in workspaceObservers { workspaceCenter.removeObserver(observer) }
    }

    nonisolated static func isActuallyLocked() -> Bool {
        currentLockState() ?? false
    }

    nonisolated static func currentSessionLockState() -> Bool? {
        currentLockState()
    }

    func markFaceRecognitionActive() {
        guard lifecycle != .sleeping, lifecycle != .waking, lifecycle != .unlocked else { return }
        lifecycle = .faceRecognitionActive
        Self.logger.info("Session lifecycle: face recognition active")
    }

    func markAuthenticationPending() {
        guard lifecycle != .sleeping, lifecycle != .waking, lifecycle != .unlocked else { return }
        lifecycle = .authenticationPending
        Self.logger.info("Session lifecycle: authentication pending")
    }

    nonisolated private static func currentLockState() -> Bool? {
        guard let values = CGSessionCopyCurrentDictionary() as? [String: Any] else { return nil }
        return values["CGSSessionScreenIsLocked"] as? Bool
    }

    func recheckCurrentState() {
        reconcileSessionState(source: "app activation")
    }

    private func observeDistributedLockEvents() {
        let center = DistributedNotificationCenter.default()
        distributedObservers.append(center.addObserver(
            forName: Notification.Name("com.apple.screenIsLocked"), object: nil, queue: .main
        ) { [weak self] _ in MainActor.assumeIsolated { self?.receiveLockNotification(.locked) } })
        distributedObservers.append(center.addObserver(
            forName: Notification.Name("com.apple.screenIsUnlocked"), object: nil, queue: .main
        ) { [weak self] _ in MainActor.assumeIsolated {
            Self.logger.info("Distributed unlock notification handler invoked")
            self?.receiveLockNotification(.unlocked)
        } })
        distributedObservers.append(center.addObserver(
            forName: Notification.Name("com.apple.screensaver.didstop"), object: nil, queue: .main
        ) { [weak self] _ in MainActor.assumeIsolated { self?.receiveScreenSaverStopped() } })
        distributedObservers.append(center.addObserver(
            forName: Notification.Name("com.apple.screensaver.didstart"), object: nil, queue: .main
        ) { [weak self] _ in MainActor.assumeIsolated { self?.receiveScreenSaverStarted() } })
    }

    private func receiveScreenSaverStarted() {
        guard !isScreenSaverActive else { return }
        isScreenSaverActive = true
        Self.logger.info("Screen saver started; suppressing face recognition until it stops")
        onEvent?(.screenSaverStarted)
        reconcileSessionState(source: "screensaver start")
    }

    private func receiveScreenSaverStopped() {
        guard isScreenSaverActive else { return }
        let wasLocked = lastKnownLockedState
        isScreenSaverActive = false
        Self.logger.info("Screen saver stopped; reconciling the current lock state")
        reconcileSessionState(source: "screensaver stop")
        if wasLocked, Self.currentLockState() == true {
            onEvent?(.screenSaverStopped)
        }
    }

    private func observeWorkspacePowerEvents() {
        let center = NSWorkspace.shared.notificationCenter
        workspaceObservers.append(center.addObserver(
            forName: NSWorkspace.willSleepNotification, object: nil, queue: .main
        ) { [weak self] _ in MainActor.assumeIsolated {
            Self.logger.info("Will-sleep notification received")
            self?.wakeReconciliationWorkItem?.cancel()
            self?.wakeReconciliationWorkItem = nil
            self?.isSleeping = true
            self?.hasPendingWakeReconciliation = false
            self?.hasPendingUnlockNotification = false
            self?.unlockHintReconciliationWorkItem?.cancel()
            self?.unlockedWakeStateReadCount = 0
            self?.hasEmittedWakeForCurrentSleep = false
            self?.lifecycle = .sleeping
            self?.onEvent?(.willSleep)
        } })
        workspaceObservers.append(center.addObserver(
            forName: NSWorkspace.didWakeNotification, object: nil, queue: .main
        ) { [weak self] _ in MainActor.assumeIsolated {
            self?.scheduleWakeReconciliation(source: "workspace did-wake")
        } })
        workspaceObservers.append(center.addObserver(
            forName: NSWorkspace.screensDidWakeNotification, object: nil, queue: .main
        ) { [weak self] _ in MainActor.assumeIsolated {
            self?.scheduleWakeReconciliation(source: "screens did-wake")
        } })
    }

    /// Lid wake and display wake can arrive separately while WindowServer and
    /// the secure-session state are still coming back. Coalesce both events and
    /// wait for the lock query to settle before treating the session as unlocked.
    private func scheduleWakeReconciliation(source: String) {
        isSleeping = false
        lifecycle = .waking
        hasPendingWakeReconciliation = true
        unlockedWakeStateReadCount = 0
        wakeStateSettlesAt = Date().addingTimeInterval(1.0)
        if !hasEmittedWakeForCurrentSleep {
            hasEmittedWakeForCurrentSleep = true
            Self.logger.info("Wake notification received from \(source, privacy: .public); notifying UI immediately")
            onEvent?(.woke)
        }
        wakeReconciliationWorkItem?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self, !self.isSleeping else { return }
            Self.logger.info("Wake state settled after \(source, privacy: .public); resuming lock monitor")
            self.reconcileSessionState(source: "settled wake")
        }
        wakeReconciliationWorkItem = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.0, execute: work)
    }

    private func startSessionStatePolling() {
        let timer = Timer(timeInterval: 0.5, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.reconcileSessionState(source: "session-state poll") }
        }
        sessionPollTimer = timer
        RunLoop.main.add(timer, forMode: .common)
        Self.logger.info("Lock-state polling started at 0.5 second intervals")
    }

    private func receiveLockNotification(_ event: MacLockEvent) {
        Self.logger.info("Distributed notification received: \(event.rawValue, privacy: .public)")
        switch event {
        case .locked:
            let startsNewLockCycle = hasPendingUnlockNotification
            if startsNewLockCycle {
                Self.logger.info("Lock signal followed an unlock hint; treating it as a new lock cycle")
            }
            hasPendingUnlockNotification = false
            unlockHintReconciliationWorkItem?.cancel()
            unlockHintReconciliationWorkItem = nil
            lastKnownLockedState = true
            unlockedWakeStateReadCount = 0
            lifecycle = .locked
            onEvent?(startsNewLockCycle ? .relocked : .locked)
        case .unlocked:
            guard lifecycle != .waking, lifecycle != .sleeping else {
                Self.logger.info("Ignoring unlock notification while lifecycle is \(self.lifecycle.rawValue, privacy: .public)")
                return
            }
            hasPendingUnlockNotification = false
            unlockHintReconciliationWorkItem?.cancel()
            unlockHintReconciliationWorkItem = nil
            lastKnownLockedState = false
            lifecycle = .unlocked
            Self.logger.info("Verified distributed unlock notification; forwarding unlocked event")
            onEvent?(.unlocked)
        case .woke:
            scheduleWakeReconciliation(source: "screensaver did-stop")
        case .relocked, .willSleep, .screenSaverStarted, .screenSaverStopped:
            break
        }
    }

    /// The Touch ID notification can precede the session dictionary update.
    /// Re-read briefly so a fast fingerprint unlock/relock is not lost between
    /// the normal half-second polling ticks.
    private func scheduleUnlockHintRecheck() {
        unlockHintReconciliationWorkItem?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self, self.hasPendingUnlockNotification else { return }
            self.reconcileSessionState(source: "unlock-hint follow-up")
            guard self.hasPendingUnlockNotification else { return }
            guard Date() < self.unlockHintDeadline else {
                self.hasPendingUnlockNotification = false
                self.unlockHintReconciliationWorkItem = nil
                return
            }
            self.scheduleUnlockHintRecheck()
        }
        unlockHintReconciliationWorkItem = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15, execute: work)
    }

    private func reconcileSessionState(source: String) {
        guard !isSleeping else { return }
        guard Date() >= wakeStateSettlesAt else { return }
        guard let locked = Self.currentLockState() else {
            unlockedWakeStateReadCount = 0
            if !hasLoggedLockQueryUnavailable {
                hasLoggedLockQueryUnavailable = true
                Self.logger.error("macOS session dictionary or CGSSessionScreenIsLocked is unavailable; lock-state polling cannot confirm transitions")
            }
            return
        }
        if hasPendingWakeReconciliation {
            guard locked else {
                unlockedWakeStateReadCount = 0
                Self.logger.info("Wake session read unlocked before a locked wake was confirmed; keeping recognition active")
                return
            }
            // A locked read completes wake reconciliation. Any false read
            // before this transition is a transient wake value, never an
            // unlock. A later unlock must be observed in the normal locked
            // state.
            hasPendingWakeReconciliation = false
            wakeStateSettlesAt = .distantPast
            unlockedWakeStateReadCount = 0
            hasPendingUnlockNotification = false
            unlockHintReconciliationWorkItem?.cancel()
            unlockHintReconciliationWorkItem = nil
            lastKnownLockedState = true
            lifecycle = .locked
            onEvent?(.locked)
            return
        }
        if locked {
            unlockedWakeStateReadCount = 0
            guard !lastKnownLockedState else { return }
            lastKnownLockedState = true
            onEvent?(.locked)
            return
        }
        guard lastKnownLockedState else { return }
        unlockedWakeStateReadCount += 1
        guard unlockedWakeStateReadCount >= 2 else { return }
        hasPendingUnlockNotification = false
        unlockHintReconciliationWorkItem?.cancel()
        unlockHintReconciliationWorkItem = nil
        lastKnownLockedState = false
        lifecycle = .unlocked
        Self.logger.info("Lock-state transition detected by \(source, privacy: .public): unlocked")
        onEvent?(.unlocked)
    }
}
