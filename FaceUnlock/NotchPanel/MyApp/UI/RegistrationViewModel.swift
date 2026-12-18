import AVFoundation
import Combine
import Foundation

@MainActor
final class RegistrationViewModel: ObservableObject {

    enum Step: Equatable {
        case welcome
        case capturing
        case complete
    }

    @Published var step: Step = .welcome
    @Published var username = ""
    @Published var status = "Preparing local face registration…"
    @Published var errorMessage: String?
    @Published var isRunning = false
    @Published var poseIndex = 0
    @Published var poseCount = 0
    @Published var isPoseAligned = false
    @Published var targetPrompt = "Look straight ahead"
    @Published var instruction = "Center your face in the camera."
    @Published var headYaw: CGFloat = 0
    @Published var headPitch: CGFloat = 0
    @Published var capturedPoseIndices: Set<Int> = []
    @Published var recentlyCapturedPoseIndex: Int?
    @Published var isShowingFinalConfirmation = false
    @Published var isCameraReady = false
    @Published var previewSession: AVCaptureSession?

    private let onFinished: (String) -> Void
    private let replacesExistingIdentity: Bool
    private var profileID: String?
    private var process: Process?
    private var outputPipe: Pipe?
    private var outputBuffer = Data()
    private var inputPipe: Pipe?
    private var camera: BackgroundCameraCapture?
    private var completionTransitionWorkItem: DispatchWorkItem?

    init(
        username: String = "",
        profileID: String? = nil,
        replacesExistingIdentity: Bool = false,
        onFinished: @escaping (String) -> Void
    ) {
        self.username = username
        self.profileID = profileID
        self.replacesExistingIdentity = replacesExistingIdentity
        self.onFinished = onFinished
    }

    var registrationTitle: String {
        replacesExistingIdentity ? "Recapture face profile" : "Set up face recognition"
    }

    var registrationDescription: String {
        replacesExistingIdentity
            ? "Capture this identity again to replace its existing face profile."
            : "Create a local profile to get started."
    }

    var isUsernameValid: Bool {
        username.range(of: "^[A-Za-z0-9_-]{3,32}$", options: .regularExpression) != nil
    }

    func requestCameraPermission() {
        guard isUsernameValid else {
            errorMessage = "Enter a name using 3–32 letters, numbers, underscores, or hyphens."
            return
        }
        errorMessage = nil
        let authorization = MacPermissions.cameraAuthorizationStatus
        switch authorization {
        case .authorized:
            startRegistration()
        case .notDetermined:
            Task { @MainActor [weak self] in
                guard let self else { return }
                if await MacPermissions.requestCameraAccess() {
                    self.startRegistration()
                } else {
                    self.status = "Camera permission is required to register a face."
                    self.errorMessage = MacPermissions.cameraPermissionGuidance(for: MacPermissions.cameraAuthorizationStatus)
                }
            }
        case .denied, .restricted:
            status = "Camera permission is required to register a face."
            errorMessage = MacPermissions.cameraPermissionGuidance(for: authorization)
        @unknown default:
            errorMessage = MacPermissions.cameraPermissionGuidance(for: authorization)
        }
    }

    private func startRegistration() {
        do {
            try LocalFaceStore.prepare()
            guard FaceEngineBundle.isAvailable else {
                errorMessage = "The bundled face engine is missing. Rebuild the app in Xcode so it can package the local engine."
                return
            }

            let profileID = self.profileID
                ?? UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
            self.profileID = profileID

            let process = Process()
            let inputPipe = Pipe()
            let outputPipe = Pipe()
            process.executableURL = FaceEngineBundle.executableURL
            process.arguments = ["register", profileID, "--display-name", username]
            if replacesExistingIdentity {
                process.arguments?.append("--replace")
            }
            process.currentDirectoryURL = FaceEngineBundle.directoryURL
            process.standardInput = inputPipe
            process.standardOutput = outputPipe
            process.standardError = outputPipe
            var environment = ProcessInfo.processInfo.environment
            environment["MAC_ME_DATA_DIR"] = LocalFaceStore.dataDirectory.path
            environment["MAC_ME_FRAME_STREAM"] = "1"
            environment["PYTHONUNBUFFERED"] = "1"
            process.environment = environment

            outputPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
                let data = handle.availableData
                guard !data.isEmpty else {
                    handle.readabilityHandler = nil
                    return
                }
                Task { @MainActor in
                    self?.consumeOutput(data)
                }
            }
            process.terminationHandler = { [weak self] process in
                Task { @MainActor in
                    self?.finishRegistration(
                        exitCode: process.terminationStatus,
                        process: process,
                        pipe: outputPipe
                    )
                }
            }

            try process.run()
            self.process = process
            self.inputPipe = inputPipe
            self.outputPipe = outputPipe
            isRunning = true
            step = .capturing
            status = "Starting the camera and preparing the local ArcFace model…"
            poseIndex = 0
            poseCount = 0
            targetPrompt = "Look straight ahead"
            instruction = "Center your face in the camera."
            headYaw = 0
            headPitch = 0
            capturedPoseIndices = []
            recentlyCapturedPoseIndex = nil
            isShowingFinalConfirmation = false
            completionTransitionWorkItem?.cancel()
            completionTransitionWorkItem = nil
            errorMessage = nil

            let camera = BackgroundCameraCapture(
                detectEveryFrame: true,
                deviceUniqueID: CameraDeviceSettings.activeCameraDeviceUniqueID()
            )
            camera.onReady = { [weak self] in
                Task { @MainActor in
                    self?.isCameraReady = true
                    self?.status = "Camera ready. Look straight at the camera."
                }
            }
            camera.onFailure = { [weak self] message in
                Task { @MainActor in self?.failRegistration(message) }
            }
            self.camera = camera
            previewSession = camera.previewSession
            camera.start()
        } catch {
            errorMessage = "Could not start local registration: \(error.localizedDescription)"
        }
    }

    func finishSetup() {
        guard let profileID, LocalFaceStore.hasCompletedEnrollment(for: profileID) else {
            errorMessage = "Registration data is incomplete. Please finish the guided capture first."
            return
        }
        onFinished(profileID)
    }

    func cancelRegistration() {
        completionTransitionWorkItem?.cancel()
        completionTransitionWorkItem = nil
        isShowingFinalConfirmation = false
        camera?.stop()
        camera = nil
        previewSession = nil
        isCameraReady = false
        try? inputPipe?.fileHandleForWriting.close()
        inputPipe = nil
        guard let process, process.isRunning else { return }
        process.terminate()
        status = "Registration cancelled. You can try again when ready."
        isRunning = false
        step = .welcome
        self.process = nil
        outputPipe?.fileHandleForReading.readabilityHandler = nil
        outputPipe = nil
    }

    private func consumeOutput(_ data: Data) {
        outputBuffer.append(data)
        let newline = Data([0x0A])

        while let lineRange = outputBuffer.range(of: newline) {
            let lineData = outputBuffer.subdata(in: outputBuffer.startIndex..<lineRange.lowerBound)
            outputBuffer.removeSubrange(outputBuffer.startIndex..<lineRange.upperBound)
            guard let line = String(data: lineData, encoding: .utf8) else { continue }

            if let event = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any],
               let eventName = event["event"] as? String {
                if eventName == "frame_request" {
                    requestCameraFrame()
                    continue
                }
                guard eventName == "registration_status",
                      let phase = event["phase"] as? String else { continue }
                if let target = event["target_text"] as? String { targetPrompt = target }
                if let prompt = event["prompt"] as? String { instruction = prompt }
                if let yaw = event["head_yaw"] as? Double { headYaw = CGFloat(yaw) }
                if let pitch = event["head_pitch"] as? Double { headPitch = CGFloat(pitch) }
                if let faceVisible = event["face_visible"] as? Bool, !faceVisible {
                    headYaw = 0
                    headPitch = 0
                    isPoseAligned = false
                }
                if let index = event["pose_index"] as? Int { poseIndex = index }
                if let aligned = event["aligned"] as? Bool { isPoseAligned = aligned }
                if phase == "pose_progress",
                   let index = event["pose_index"] as? Int,
                   let count = event["count"] as? Int,
                   let total = event["total"] as? Int,
                   count >= total {
                    capturedPoseIndices.insert(index)
                    recentlyCapturedPoseIndex = index
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.38) { [weak self] in
                        guard self?.recentlyCapturedPoseIndex == index else { return }
                        self?.recentlyCapturedPoseIndex = nil
                    }
                }
                if phase == "pose_started" {
                    poseCount = 0
                    isPoseAligned = false
                    instruction = "Move into this position."
                }
                if let count = event["count"] as? Int { poseCount = count }
                switch phase {
                case "capture_started": status = "Starting native camera registration…"
                case "engine_loading": status = "Loading the local ArcFace model…"
                case "camera_ready":
                    status = "Camera ready"
                    instruction = "Center your face in the camera."
                case "calibrating": status = event["prompt"] as? String ?? "Calibrating your natural position…"
                case "pose_started": status = "Follow the pose guide."
                case "guidance": status = event["prompt"] as? String ?? "Adjust your head position."
                case "pose_progress":
                    let pose = event["pose"] as? String ?? "Pose"
                    let count = event["count"] as? Int ?? 0
                    isPoseAligned = true
                    status = "\(pose): \(count) of 3 captured"
                    instruction = "Captured \(count) of 3. Hold still."
                case "capture_complete": status = "Face capture complete. Building your local face template…"
                case "embedding_generation": status = "Processing face samples on this Mac…"
                case "complete":
                    status = "Your local face profile is ready."
                    instruction = "All eight directions confirmed."
                case "error":
                    errorMessage = event["message"] as? String ?? "Registration failed."
                    camera?.stop()
                    camera = nil
                    previewSession = nil
                    isCameraReady = false
                default: break
                }
            } else if line.contains("Images saved:") {
                status = line.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
    }

    private func finishRegistration(exitCode: Int32, process: Process, pipe: Pipe) {
        try? inputPipe?.fileHandleForWriting.close()
        inputPipe = nil
        pipe.fileHandleForReading.readabilityHandler = nil
        outputPipe = nil
        self.process = nil
        isRunning = false

        if let profileID, exitCode == 0 && LocalFaceStore.hasCompletedEnrollment(for: profileID) {
            // The successful enrollment manifest is written only after all
            // nine pose captures complete. Keep the full eight-direction dial
            // visible for one second before advancing to the completion view.
            capturedPoseIndices.formUnion(1...8)
            isShowingFinalConfirmation = true
            status = "Your local face profile is ready."
            instruction = "All eight directions confirmed."

            let transition = DispatchWorkItem { [weak self] in
                guard let self, self.step == .capturing else { return }
                self.camera?.stop()
                self.camera = nil
                self.previewSession = nil
                self.isCameraReady = false
                self.isShowingFinalConfirmation = false
                self.step = .complete
                self.completionTransitionWorkItem = nil
            }
            completionTransitionWorkItem = transition
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.0, execute: transition)
        } else {
            camera?.stop()
            camera = nil
            previewSession = nil
            isCameraReady = false
            step = .welcome
            if errorMessage == nil {
                errorMessage = "Registration did not finish. Check camera access and try again."
            }
        }
    }

    private func requestCameraFrame() {
        camera?.requestFrame { [weak self] result in
            guard let self else { return }
            switch result {
            case .success(let frame):
                self.send(frame)
            case .failure(let error):
                Task { @MainActor in self.failRegistration(error.localizedDescription) }
            }
        }
    }

    private func send(_ frame: CapturedRecognitionFrame) {
        guard let inputPipe else { return }
        do {
            let metadata = try JSONSerialization.data(withJSONObject: [
                "faces": frame.faces,
                "width": frame.width,
                "height": frame.height,
                "bytes_per_row": frame.bytesPerRow,
            ])
            var metadataLength = UInt32(metadata.count).bigEndian
            var packet = Data()
            withUnsafeBytes(of: &metadataLength) { packet.append(contentsOf: $0) }
            packet.append(metadata)
            packet.append(frame.bgraData)
            guard packet.count <= 16 * 1024 * 1024 else {
                failRegistration("The camera frame is too large to process safely.")
                return
            }
            var packetLength = UInt32(packet.count).bigEndian
            var header = Data()
            withUnsafeBytes(of: &packetLength) { header.append(contentsOf: $0) }
            try inputPipe.fileHandleForWriting.write(contentsOf: header)
            try inputPipe.fileHandleForWriting.write(contentsOf: packet)
        } catch {
            Task { @MainActor in
                self.failRegistration("Could not send a camera frame to the local engine: \(error.localizedDescription)")
            }
        }
    }

    private func failRegistration(_ message: String) {
        completionTransitionWorkItem?.cancel()
        completionTransitionWorkItem = nil
        isShowingFinalConfirmation = false
        errorMessage = message
        camera?.stop()
        camera = nil
        previewSession = nil
        isCameraReady = false
        process?.terminate()
        isRunning = false
        step = .welcome
    }

}
