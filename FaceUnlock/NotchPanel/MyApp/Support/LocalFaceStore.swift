import Foundation

struct LocalFaceIdentity: Identifiable, Equatable {
    let username: String
    let displayName: String
    let isEnabled: Bool

    var id: String { username }
}

enum LocalFaceStore {
    private static let usernamePattern = "^[A-Za-z0-9_-]{3,32}$"
    static let maximumIdentityCount = 3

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

    static func hasCompletedEnrollment(for username: String? = nil) -> Bool {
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
                username == nil || manifestURL.deletingPathExtension().lastPathComponent == username,
                let data = try? Data(contentsOf: manifestURL),
                let manifest = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                manifest["status"] as? String == "complete",
                let embeddingFile = manifest["embedding_file"] as? String,
                embeddingFile == "\(manifestURL.deletingPathExtension().lastPathComponent).npy"
            else {
                return false
            }
            return FileManager.default.fileExists(
                atPath: embeddingsDirectory.appendingPathComponent(embeddingFile).path
            )
        }
    }

    static func registeredIdentities() throws -> [LocalFaceIdentity] {
        guard FileManager.default.fileExists(atPath: embeddingsDirectory.path) else { return [] }
        let manifests = try FileManager.default.contentsOfDirectory(
            at: embeddingsDirectory,
            includingPropertiesForKeys: nil
        )
        return try manifests
            .filter { $0.pathExtension == "json" }
            .compactMap { manifestURL in
                let username = manifestURL.deletingPathExtension().lastPathComponent
                guard username.range(of: usernamePattern, options: .regularExpression) != nil else { return nil }
                let metadata = try readManifest(for: username)
                guard metadata["status"] as? String == "complete",
                      metadata["embedding_file"] as? String == "\(username).npy",
                      FileManager.default.fileExists(atPath: embeddingsDirectory.appendingPathComponent("\(username).npy").path) else {
                    return nil
                }
                return LocalFaceIdentity(
                    username: username,
                    displayName: (metadata["display_name"] as? String)
                        ?? username.replacingOccurrences(of: "_", with: " ").capitalized,
                    isEnabled: metadata["enabled"] as? Bool ?? true
                )
            }
            .sorted {
                let comparison = $0.displayName.localizedCaseInsensitiveCompare($1.displayName)
                return comparison == .orderedSame ? $0.username < $1.username : comparison == .orderedAscending
            }
    }

    static func setIdentity(_ username: String, enabled: Bool) throws {
        var metadata = try readManifest(for: username)
        metadata["enabled"] = enabled
        try writeManifest(metadata, for: username)
    }

    static func removeIdentity(_ username: String) throws {
        _ = try readManifest(for: username)
        let fileManager = FileManager.default
        let embedding = embeddingsDirectory.appendingPathComponent("\(username).npy")
        let manifest = embeddingsDirectory.appendingPathComponent("\(username).json")
        let registeredFaceDirectory = dataDirectory
            .appendingPathComponent("registered_faces", isDirectory: true)
            .appendingPathComponent(username, isDirectory: true)

        for url in [embedding, manifest, registeredFaceDirectory] where fileManager.fileExists(atPath: url.path) {
            try fileManager.removeItem(at: url)
        }
    }

    private static func readManifest(for username: String) throws -> [String: Any] {
        guard username.range(of: usernamePattern, options: .regularExpression) != nil else {
            throw CocoaError(.fileReadInvalidFileName)
        }
        let manifestURL = embeddingsDirectory.appendingPathComponent("\(username).json")
        let data = try Data(contentsOf: manifestURL)
        guard let metadata = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              metadata["username"] as? String == username,
              metadata["embedding_file"] as? String == "\(username).npy",
              metadata["status"] as? String == "complete" else {
            throw CocoaError(.fileReadCorruptFile)
        }
        return metadata
    }

    private static func writeManifest(_ metadata: [String: Any], for username: String) throws {
        let data = try JSONSerialization.data(withJSONObject: metadata, options: [.prettyPrinted, .sortedKeys])
        let manifestURL = embeddingsDirectory.appendingPathComponent("\(username).json")
        try data.write(to: manifestURL, options: .atomic)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o600],
            ofItemAtPath: manifestURL.path
        )
    }
}
