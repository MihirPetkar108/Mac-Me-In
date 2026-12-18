import CryptoKit
import Foundation
@preconcurrency import LocalAuthentication
import Security

enum CredentialVaultError: LocalizedError {
    case emptyPassword
    case keyUnavailable
    case authenticationRequired
    case invalidPasswordData
    case encryptionFailed
    case decryptionFailed
    case biometricAuthorizationFailed
    case keychain(operation: String, status: OSStatus)

    var errorDescription: String? {
        switch self {
        case .emptyPassword: return "Enter your Mac login password."
        case .keyUnavailable: return "The Keychain encryption key is unavailable. Set up the credential again."
        case .authenticationRequired: return "Authorize Mac Me In with Touch ID or your Mac login password while your Mac is unlocked."
        case .invalidPasswordData: return "The stored credential is not valid UTF-8."
        case .encryptionFailed: return "The password could not be encrypted."
        case .decryptionFailed: return "The encrypted password could not be opened."
        case .biometricAuthorizationFailed: return "Touch ID or your Mac login password is required to access the saved encryption key."
        case .keychain(let operation, let status):
            let systemMessage = SecCopyErrorMessageString(status, nil) as String? ?? "unknown Keychain status"
            if status == errSecMissingEntitlement {
                return "Keychain \(operation) failed (errSecMissingEntitlement). Sign this app with a stable Apple Development or Developer ID identity so macOS can authorize its Data Protection Keychain access group."
            }

            return "Keychain \(operation) failed (OSStatus \(status)): \(systemMessage)"
        }
    }

    var isTemporaryKeychainUnavailable: Bool {
        guard case .keychain(_, let status) = self else { return false }
        return status == errSecInteractionNotAllowed || status == errSecNotAvailable
    }
}

/// Stores AES-GCM ciphertext in the Data Protection Keychain. Its separate
/// 256-bit key is protected by macOS user presence (Touch ID or the Mac
/// login password) and a stable signed-app access group.
/// The decrypted key is cached only for the current process session.
enum CredentialVault {
    nonisolated private static let service = "dev.macmein.unlock-credentials"
    nonisolated private static let keyAccount = "aes256-key-v2"
    nonisolated private static let passwordAccount = "encrypted-mac-password-v2"
    nonisolated private static let legacyKeyAccount = "aes256-key"
    nonisolated private static let legacyPasswordAccount = "encrypted-mac-password"

    private static let cacheLock = NSLock()
    private static var cachedKey: SymmetricKey?
    private static var authorizationTask: Task<SymmetricKey, Error>?

    static var isSessionAuthorized: Bool {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return cachedKey != nil
    }

    static func hasStoredPassword() throws -> Bool {
        try itemExists(account: passwordAccount, dataProtection: true)
            || itemExists(account: legacyPasswordAccount, dataProtection: false)
    }

    /// Shares one authorization task across concurrent callers. A successful
    /// user-presence context retrieves the protected key once; later
    /// face-match reads use the in-memory key and do not reopen Keychain
    /// authorization.
    static func authorizeSession(
        reason: String = "Mac Me In is trying to Authenticate to set up or use Mac Me In"
    ) async throws {
        if currentKey() != nil {
            try migrateCiphertextAccessibility()
            return
        }

        let task: Task<SymmetricKey, Error>
        if let existingTask = authorizationTask {
            task = existingTask
        } else {
            let newTask = Task { @MainActor in
                let context = try await requireUserPresenceAuthorization(reason: reason)
                return try await Task.detached(priority: .userInitiated) {
                    try loadOrMigrateKey(context: context)
                }.value
            }
            authorizationTask = newTask
            task = newTask
        }

        do {
            let key = try await task.value
            cacheKey(key)
            authorizationTask = nil
        } catch {
            authorizationTask = nil
            throw error
        }
    }

    static func savePassword(_ password: Data) async throws {
        guard !password.isEmpty else { throw CredentialVaultError.emptyPassword }

        let key: SymmetricKey
        if let existing = currentKey() {
            key = existing
        } else if try itemExists(account: keyAccount, dataProtection: true)
                    || itemExists(account: legacyKeyAccount, dataProtection: false) {
            try await authorizeSession(
                reason: "Mac Me In is trying to Authenticate to set up or use Mac Me In"
            )
            guard let authorized = currentKey() else { throw CredentialVaultError.authenticationRequired }
            key = authorized
        } else {
            let context = try await requireUserPresenceAuthorization(reason: "Protect your Mac password with Touch ID or your Mac login password")
            let newKey = SymmetricKey(size: .bits256)
            let inserted = try addProtectedKey(newKey)
            // Read through the user-presence policy with the same authenticated
            // LAContext before accepting the item as the session key.
            let verifiedKey = try readProtectedKey(context: context)
            guard keyData(verifiedKey) == keyData(newKey) else {
                // Another setup/authentication call may have created this
                // unique service/account item concurrently. Never delete a
                // key we did not create.
                if inserted {
                    try? deleteItem(account: keyAccount, dataProtection: true)
                }
                throw CredentialVaultError.keyUnavailable
            }
            cacheKey(verifiedKey)
            key = verifiedKey
        }

        do {
            guard let combined = try AES.GCM.seal(password, using: key).combined else {
                throw CredentialVaultError.encryptionFailed
            }
            try saveCiphertext(combined)
        } catch let error as CredentialVaultError {
            throw error
        } catch {
            throw CredentialVaultError.encryptionFailed
        }
    }

    /// Caller must wipe the returned bytes immediately after use.
    static func readPassword() throws -> Data {
        guard let key = currentKey() else { throw CredentialVaultError.authenticationRequired }
        let ciphertext = try readItem(account: passwordAccount, dataProtection: true)
        do {
            return try AES.GCM.open(AES.GCM.SealedBox(combined: ciphertext), using: key)
        } catch {
            throw CredentialVaultError.decryptionFailed
        }
    }

    static func lockSession() {
        authorizationTask?.cancel()
        authorizationTask = nil
        cacheLock.lock()
        cachedKey = nil
        cacheLock.unlock()
    }

    static func removeStoredCredentials() throws {
        lockSession()
        for (account, dataProtection) in [
            (keyAccount, true),
            (passwordAccount, true),
            (legacyKeyAccount, false),
            (legacyPasswordAccount, false),
        ] {
            try deleteItem(account: account, dataProtection: dataProtection)
        }
    }

    private static func currentKey() -> SymmetricKey? {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return cachedKey
    }

    private static func cacheKey(_ key: SymmetricKey) {
        cacheLock.lock()
        cachedKey = key
        cacheLock.unlock()
    }

    private static func requireUserPresenceAuthorization(reason: String) async throws -> LAContext {
        let context = LAContext()
        context.localizedReason = reason
        var policyError: NSError?
        guard context.canEvaluatePolicy(.deviceOwnerAuthentication, error: &policyError) else {
            if let policyError { throw policyError }
            throw CredentialVaultError.biometricAuthorizationFailed
        }
        return try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<LAContext, Error>) in
            context.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: reason) { success, error in
                if success {
                    continuation.resume(returning: context)
                } else {
                    continuation.resume(throwing: error ?? CredentialVaultError.biometricAuthorizationFailed)
                }
            }
        }
    }

    nonisolated private static func loadOrMigrateKey(context: LAContext) throws -> SymmetricKey {
        let key: SymmetricKey
        do {
            key = try readProtectedKey(context: context)
        } catch CredentialVaultError.keychain(_, let status) where status == errSecItemNotFound {
            key = try migrateLegacyKey(context: context)
        }

        try migrateLegacyPassword(using: key)
        try migrateCiphertextAccessibility()
        return key
    }

    nonisolated private static func readProtectedKey(context: LAContext) throws -> SymmetricKey {
        let data = try readItem(
            account: keyAccount,
            dataProtection: true,
            context: context
        )
        guard data.count == 32 else { throw CredentialVaultError.keyUnavailable }
        return SymmetricKey(data: data)
    }

    nonisolated private static func migrateLegacyKey(context: LAContext) throws -> SymmetricKey {
        let legacyData = try readItem(
            account: legacyKeyAccount,
            dataProtection: false,
            context: context
        )
        guard legacyData.count == 32 else { throw CredentialVaultError.keyUnavailable }

        let legacyKey = SymmetricKey(data: legacyData)
        _ = try addProtectedKey(legacyKey)
        let verifiedKey = try readProtectedKey(context: context)
        guard keyData(verifiedKey) == legacyData else { throw CredentialVaultError.keyUnavailable }
        return verifiedKey
    }

    nonisolated private static func migrateLegacyPassword(using key: SymmetricKey) throws {
        let hasCurrentCiphertext = try itemExists(account: passwordAccount, dataProtection: true)
        let hasLegacyCiphertext = try itemExists(account: legacyPasswordAccount, dataProtection: false)

        if !hasCurrentCiphertext, hasLegacyCiphertext {
            let ciphertext = try readItem(account: legacyPasswordAccount, dataProtection: false)
            do {
                _ = try AES.GCM.open(AES.GCM.SealedBox(combined: ciphertext), using: key)
            } catch {
                throw CredentialVaultError.decryptionFailed
            }
            try saveCiphertext(ciphertext)
            let verifiedCiphertext = try readItem(account: passwordAccount, dataProtection: true)
            do {
                _ = try AES.GCM.open(AES.GCM.SealedBox(combined: verifiedCiphertext), using: key)
            } catch {
                throw CredentialVaultError.decryptionFailed
            }
        }

        // Keep the old items until the protected key and its ciphertext have
        // both been verified in the Data Protection Keychain.
        let currentCiphertextExists = try itemExists(account: passwordAccount, dataProtection: true)
        let legacyCiphertextStillExists = try itemExists(account: legacyPasswordAccount, dataProtection: false)
        if currentCiphertextExists || !legacyCiphertextStillExists {
            try deleteItem(account: legacyPasswordAccount, dataProtection: false)
            try deleteItem(account: legacyKeyAccount, dataProtection: false)
        }
    }

    /// Returns false if a concurrent call already inserted the unique item.
    /// The caller must read and verify that existing key before using it.
    nonisolated private static func addProtectedKey(_ key: SymmetricKey) throws -> Bool {
        let data = keyData(key)
        var accessError: Unmanaged<CFError>?
        guard let accessControl = SecAccessControlCreateWithFlags(
            kCFAllocatorDefault,
            kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
            .userPresence,
            &accessError
        ) else {
            let message = accessError?.takeRetainedValue().localizedDescription ?? "unknown access-control error"
            throw CredentialVaultError.keychain(operation: "create user-presence access control (\(message))", status: errSecParam)
        }

        let add: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: keyAccount,
            kSecAttrAccessControl as String: accessControl,
            kSecUseDataProtectionKeychain as String: true,
            kSecValueData as String: data,
        ]
        let status = SecItemAdd(add as CFDictionary, nil)
        if status == errSecSuccess { return true }
        if status == errSecDuplicateItem { return false }
        throw CredentialVaultError.keychain(operation: "add user-presence protected encryption key", status: status)
    }

    nonisolated private static func saveCiphertext(_ ciphertext: Data) throws {
        try saveItem(account: passwordAccount, data: ciphertext, dataProtection: true)
    }

    /// The ciphertext is not useful without the separately protected AES key.
    /// Allowing this encrypted blob after the first unlock lets the cached,
    /// user-presence-authorized key decrypt it during the locked-screen flow.
    nonisolated private static func migrateCiphertextAccessibility() throws {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: passwordAccount,
            kSecUseDataProtectionKeychain as String: true,
        ]
        let status = SecItemUpdate(
            query as CFDictionary,
            [kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly] as CFDictionary
        )
        guard status == errSecSuccess || status == errSecItemNotFound else {
            throw CredentialVaultError.keychain(operation: "migrate encrypted password accessibility", status: status)
        }
    }

    nonisolated private static func saveItem(account: String, data: Data, dataProtection: Bool) throws {
        guard dataProtection else { throw CredentialVaultError.keyUnavailable }
        let lookup: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecUseDataProtectionKeychain as String: true,
        ]
        let updateStatus = SecItemUpdate(
            lookup as CFDictionary,
            [
                kSecValueData as String: data,
                kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
            ] as CFDictionary
        )
        if updateStatus == errSecSuccess { return }
        guard updateStatus == errSecItemNotFound else {
            throw CredentialVaultError.keychain(operation: "update \(account)", status: updateStatus)
        }

        var add = lookup
        add[kSecValueData as String] = data
        add[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        let status = SecItemAdd(add as CFDictionary, nil)
        guard status == errSecSuccess else {
            throw CredentialVaultError.keychain(operation: "add \(account)", status: status)
        }
    }

    nonisolated private static func itemExists(account: String, dataProtection: Bool) throws -> Bool {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecUseDataProtectionKeychain as String: dataProtection,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var result: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        if status == errSecSuccess { return true }
        if status == errSecItemNotFound { return false }
        throw CredentialVaultError.keychain(operation: "check for \(account)", status: status)
    }

    nonisolated private static func readItem(
        account: String,
        dataProtection: Bool,
        context: LAContext? = nil
    ) throws -> Data {
        var query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
            kSecUseAuthenticationUI as String: kSecUseAuthenticationUISkip,
        ]
        if dataProtection {
            query[kSecUseDataProtectionKeychain as String] = true
        }
        if let context {
            query[kSecUseAuthenticationContext as String] = context
        }
        var result: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        guard status == errSecSuccess else {
            throw CredentialVaultError.keychain(operation: "read \(account)", status: status)
        }
        guard let data = result as? Data else { throw CredentialVaultError.keyUnavailable }
        return data
    }

    nonisolated private static func deleteItem(account: String, dataProtection: Bool) throws {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecUseDataProtectionKeychain as String: dataProtection,
        ]
        let status = SecItemDelete(query as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else {
            throw CredentialVaultError.keychain(operation: "delete \(account)", status: status)
        }
    }

    nonisolated private static func keyData(_ key: SymmetricKey) -> Data {
        key.withUnsafeBytes { Data($0) }
    }
}
