import Foundation

enum LocalFaceStore {

    static let dataDirectory: URL = {
        let supportDirectory = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        )[0]
        return supportDirectory.appendingPathComponent("Mac-Me-In", isDirectory: true)
    }()

    static var embeddingsDirectory: URL {
        dataDirectory.appendingPathComponent("embeddings", isDirectory: true)
    }

    static func prepare() throws {
        try FileManager.default.createDirectory(
            at: dataDirectory,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o700],
            ofItemAtPath: dataDirectory.path
        )
    }

    static func hasCompletedEnrollment() -> Bool {
        guard
            let manifests = try? FileManager.default.contentsOfDirectory(
                at: embeddingsDirectory,
                includingPropertiesForKeys: nil
            )
        else {
            return false
        }

        return manifests.contains { manifestURL in
            guard
                manifestURL.pathExtension == "json",
                let data = try? Data(contentsOf: manifestURL),
                let manifest = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                manifest["status"] as? String == "complete",
                let embeddingFile = manifest["embedding_file"] as? String,
                !embeddingFile.contains("/")
            else {
                return false
            }
            return FileManager.default.fileExists(
                atPath: embeddingsDirectory.appendingPathComponent(embeddingFile).path
            )
        }
    }
}
