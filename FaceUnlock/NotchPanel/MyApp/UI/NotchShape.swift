import SwiftUI

struct NotchShape: Shape {
    var bottomCornerRadius: CGFloat? = nil
    var topFlare: CGSize? = nil

    func path(in rect: CGRect) -> Path {
        let width = rect.width
        let height = rect.height

        // Keep the top edge flush with the display. The subtle shoulder curve
        // is visible while expanded and relaxes into the hardware notch as it
        // contracts.
        let compactness = min(1, max(0, (height - 44) / 36))
        let shoulderInset = topFlare?.width ?? 7 * compactness
        let shoulderDepth = topFlare?.height ?? 18 * compactness
        let hasTopFlare = shoulderInset > 0 || shoulderDepth > 0
        let expandedBottomRadius = min(80, max(12, (height - 20) * 0.5))
        let naturalBottomRadius = 8 + (expandedBottomRadius - 8) * compactness
        let bottomRadius = min(
            bottomCornerRadius ?? naturalBottomRadius,
            min(width, height) * 0.5
        )

        var path = Path()
        path.move(to: CGPoint(x: 0, y: 0))
        path.addLine(to: CGPoint(x: width, y: 0))

        if hasTopFlare {
            path.addCurve(
                to: CGPoint(x: width - shoulderInset, y: shoulderDepth),
                control1: CGPoint(x: width - shoulderInset * 0.10, y: 0),
                control2: CGPoint(x: width - shoulderInset, y: shoulderDepth * 0.35)
            )
        }

        path.addLine(to: CGPoint(x: width - shoulderInset, y: height - bottomRadius))
        path.addQuadCurve(
            to: CGPoint(x: width - shoulderInset - bottomRadius, y: height),
            control: CGPoint(x: width - shoulderInset, y: height)
        )
        path.addLine(to: CGPoint(x: shoulderInset + bottomRadius, y: height))
        path.addQuadCurve(
            to: CGPoint(x: shoulderInset, y: height - bottomRadius),
            control: CGPoint(x: shoulderInset, y: height)
        )
        path.addLine(to: CGPoint(x: shoulderInset, y: shoulderDepth))

        if hasTopFlare {
            path.addCurve(
                to: CGPoint(x: 0, y: 0),
                control1: CGPoint(x: shoulderInset, y: shoulderDepth * 0.35),
                control2: CGPoint(x: shoulderInset * 0.10, y: 0)
            )
        }

        path.closeSubpath()
        return path
    }
}
