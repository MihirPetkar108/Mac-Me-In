import AppKit
import QuartzCore

final class AnimatedNotchPanel: NSPanel {

    private let expansionDuration: TimeInterval = 0.72
    private let expansionTiming = CAMediaTimingFunction(controlPoints: 0.22, 0.72, 0.24, 1)
    private let contractionTiming = CAMediaTimingFunction(controlPoints: 0.4, 0, 0.2, 1)

    var restingOrigin = CGPoint.zero
    var onCloseAnimationFinished: (() -> Void)?
    var acceptsKeyboardInput = false
    private var isClosingWithAnimation = false
    private var animationGeneration: UInt64 = 0

    override var canBecomeKey: Bool { acceptsKeyboardInput }
    override var canBecomeMain: Bool { acceptsKeyboardInput }

    func animateIn(
        from compactFrame: NSRect,
        to restingFrame: NSRect,
        transitionID: String = "unspecified",
        revealContentOnCompletion: Bool = true,
        completion: (() -> Void)? = nil
    ) {
        animationGeneration &+= 1
        let generation = animationGeneration
        let timestamp = String(format: "%.3f", Date().timeIntervalSince1970)
        NSLog("[\(timestamp)] [\(transitionID)] Notch compact geometry committed: \(NSStringFromRect(compactFrame))")
        setFrame(compactFrame, display: true)
        displayIfNeeded()
        if revealContentOnCompletion {
            contentView?.alphaValue = 1
        }
        NSLog("[\(timestamp)] [\(transitionID)] Notch window made visible at: \(NSStringFromRect(frame))")
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            guard self.animationGeneration == generation else {
                NSLog("[\(transitionID)] Ignoring stale notch expansion request")
                return
            }
            let startTimestamp = String(format: "%.3f", Date().timeIntervalSince1970)
            NSLog("[\(startTimestamp)] [\(transitionID)] Notch expansion animation started from: \(NSStringFromRect(self.frame)) to: \(NSStringFromRect(restingFrame))")
            NSAnimationContext.runAnimationGroup({ context in
                context.duration = self.expansionDuration
                context.timingFunction = self.expansionTiming
                context.allowsImplicitAnimation = true
                self.animator().setFrame(restingFrame, display: true)
            }, completionHandler: {
                guard self.animationGeneration == generation else {
                    NSLog("[\(transitionID)] Ignoring stale notch expansion completion")
                    return
                }
                let completionTimestamp = String(format: "%.3f", Date().timeIntervalSince1970)
                NSLog("[\(completionTimestamp)] [\(transitionID)] Notch expansion animation completed at: \(NSStringFromRect(self.frame))")
                if revealContentOnCompletion {
                    self.contentView?.alphaValue = 1
                }
                completion?()
            })
        }
    }

    func setContentVisible(_ visible: Bool) {
        contentView?.alphaValue = visible ? 1 : 0
    }

    func collapse(to frame: NSRect, completion: @escaping () -> Void) {
        animationGeneration &+= 1
        NSLog("[\(String(format: "%.3f", Date().timeIntervalSince1970))] Notch frame modification source=collapse target=\(NSStringFromRect(frame))")
        NSAnimationContext.runAnimationGroup({ context in
            context.duration = 0.28
            context.timingFunction = contractionTiming
            context.allowsImplicitAnimation = true
            animator().setFrame(frame, display: true)
        }, completionHandler: completion)
    }

    func cancelAnimationsAndSetFrame(_ frame: NSRect) {
        animationGeneration &+= 1
        NSAnimationContext.beginGrouping()
        NSAnimationContext.current.duration = 0
        setFrame(frame, display: true)
        NSAnimationContext.endGrouping()
        displayIfNeeded()
        NSLog("[\(String(format: "%.3f", Date().timeIntervalSince1970))] Notch frame modification source=cancelAnimationsAndSetFrame target=\(NSStringFromRect(frame))")
    }

    /// Keeps the notch visible while its content-driven height changes between
    /// setup steps. The step view itself owns the horizontal transition.
    func resize(to frame: NSRect, duration: TimeInterval = 0.24) {
        guard abs(self.frame.width - frame.width) > 1 || abs(self.frame.height - frame.height) > 1 else { return }
        NSLog("[\(String(format: "%.3f", Date().timeIntervalSince1970))] Notch frame modification source=resize target=\(NSStringFromRect(frame))")
        animateFrame(to: frame, duration: duration)
    }

    private func animateFrame(to frame: NSRect, duration: TimeInterval, completion: (() -> Void)? = nil) {
        NSLog("[\(String(format: "%.3f", Date().timeIntervalSince1970))] Notch frame modification source=animateFrame target=\(NSStringFromRect(frame))")
        NSAnimationContext.runAnimationGroup({ context in
            context.duration = duration
            context.timingFunction = expansionTiming
            animator().setFrame(frame, display: true)
        }, completionHandler: completion)
    }

    override func close() {
        guard !isClosingWithAnimation else { return }
        isClosingWithAnimation = true

        NSAnimationContext.runAnimationGroup({ context in
            context.duration = 0.20
            context.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            animator().setFrameOrigin(
                CGPoint(x: restingOrigin.x, y: restingOrigin.y + 16)
            )
        }, completionHandler: { [weak self] in
            self?.finishAnimatedClose()
        })
    }

    private func finishAnimatedClose() {
        super.close()
        onCloseAnimationFinished?()
    }
}
