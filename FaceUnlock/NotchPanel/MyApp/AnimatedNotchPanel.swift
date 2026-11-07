import AppKit
import QuartzCore

final class AnimatedNotchPanel: NSPanel {

    var restingOrigin = CGPoint.zero
    var onCloseAnimationFinished: (() -> Void)?
    var acceptsKeyboardInput = false
    private var isClosingWithAnimation = false

    override var canBecomeKey: Bool { acceptsKeyboardInput }
    override var canBecomeMain: Bool { acceptsKeyboardInput }

    func animateIn(from compactFrame: NSRect, to restingFrame: NSRect) {
        setFrame(compactFrame, display: false)
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.68
            context.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            animator().setFrame(restingFrame, display: true)
        }
    }

    func collapse(to frame: NSRect, completion: @escaping () -> Void) {
        NSAnimationContext.runAnimationGroup({ context in
            context.duration = 0.65
            context.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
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
