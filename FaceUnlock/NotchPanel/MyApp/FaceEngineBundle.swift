import Foundation

enum FaceEngineBundle {

    static var directoryURL: URL {
        Bundle.main.bundleURL
            .appendingPathComponent("Contents/Resources/FaceEngine", isDirectory: true)
    }

    static var executableURL: URL {
        directoryURL.appendingPathComponent("FaceEngine", isDirectory: false)
    }

    static var isAvailable: Bool {
        FileManager.default.isExecutableFile(atPath: executableURL.path)
    }
}
