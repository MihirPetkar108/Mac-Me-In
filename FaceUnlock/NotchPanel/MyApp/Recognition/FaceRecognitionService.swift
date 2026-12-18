import AVFoundation
import Darwin
import Foundation
import OSLog

struct FaceMatchSample {
    let username: String?
    let displayName: String?
    let faceCount: Int
    let livenessPending: Bool
}

/// Owns one background camera session and one long-lived Python recognition process.
final class FaceRecognitionService {
    private static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "Mac-Me-In", category: "FaceRecognition")

    private var process: Process?
    private var inputPipe: Pipe?
    private var outputPipe: Pipe?
    private var outputBuffer = Data()
    private let inputPipeWriteLock = NSLock()
    private var lastFrameSentAt: DispatchTime?
    private var roundTripFrameCount = 0
    private var roundTripMilliseconds = 0.0
    private let frameTimingLock = NSLock()
    private let outputQueue = DispatchQueue(label: "dev.macmein.face-engine.output")
    private var camera: BackgroundCameraCapture?
    private var launchTime: DispatchTime?
    private var cameraStartTime: DispatchTime?
    private var didReportEngineReady = false
    private var didCameraBecomeReady = false
    private var didStart = false
    private var isStopping = false
    private var hasFinishedStopping = false
    private var stopCompletions: [() -> Void] = []

    var onRecognitionChange: ((String?) -> Void)?
    var onRecognitionSample: ((FaceMatchSample) -> Void)?
    var onStatusChange: ((String) -> Void)?
    var onError: ((String) -> Void)?
    var onPermissionUnavailable: ((String) -> Void)?
    var onCameraReady: (() -> Void)?

    func start() {
        guard !didStart else { return }
        didStart = true
        Self.logger.info("Face recognition service start requested")
        publishStatus("Initializing")

        let authorization = AVCaptureDevice.authorizationStatus(for: .video)
        Self.logger.info("Camera authorization before recognition: \(MacPermissions.cameraStatusName(authorization), privacy: .public)")
        switch authorization {
        case .authorized:
            launchRecognizerAndCamera()
        case .notDetermined:
            Self.logger.error("Camera is notDetermined; refusing to request permission during a face scan")
            fail("Camera permission hasn’t been requested. Unlock your Mac and allow Camera access in Face Unlock setup.", permissionUnavailable: true)
        case .denied:
            Self.logger.error("Camera authorization is denied")
            fail("Camera access is denied. Unlock your Mac, then enable Mac Me In in System Settings → Privacy & Security → Camera.", permissionUnavailable: true)
        case .restricted:
            Self.logger.error("Camera authorization is restricted")
            fail("Camera access is restricted by macOS or device management. Unlock your Mac and remove the restriction before using Face Unlock.", permissionUnavailable: true)
        @unknown default:
            Self.logger.error("Camera authorization has an unknown state: \(authorization.rawValue, privacy: .public)")
            fail("macOS returned an unknown Camera permission state. Unlock your Mac and check Face Unlock setup.", permissionUnavailable: true)
        }
    }

    private func launchRecognizerAndCamera() {
        guard process?.isRunning != true else { return }
        // A camera frame can race with engine shutdown. Treat a closed pipe as
        // a write error instead of allowing SIGPIPE to terminate this app.
        _ = signal(SIGPIPE, SIG_IGN)
        guard FaceEngineBundle.isAvailable else {
            fail("The bundled face engine is missing. Rebuild the app in Xcode.")
            return
        }

        publishStatus("Starting Camera")
        let process = Process()
        let inputPipe = Pipe()
        let outputPipe = Pipe()
        process.executableURL = FaceEngineBundle.executableURL
        process.arguments = ["recognize"]
        process.currentDirectoryURL = FaceEngineBundle.directoryURL

        var environment = ProcessInfo.processInfo.environment
        environment["MAC_ME_DATA_DIR"] = LocalFaceStore.dataDirectory.path
        environment["MAC_ME_FRAME_STREAM"] = "1"
        environment["MAC_ME_SIMILARITY_THRESHOLD"] = String(
            format: "%.2f",
            AppSettings.matchConfidenceThreshold()
        )
        environment["MAC_ME_LIVENESS_DETECTION"] = AppSettings.bool(
            AppSettings.livenessDetection,
            default: true
        ) ? "1" : "0"
        environment["PYTHONUNBUFFERED"] = "1"
        process.environment = environment
        process.standardInput = inputPipe
        process.standardOutput = outputPipe
        process.standardError = FileHandle.standardError

        outputPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else {
                handle.readabilityHandler = nil
                return
            }
            self?.outputQueue.async { [weak self] in self?.consumeOutput(data) }
        }
        process.terminationHandler = { [weak self] process in
            DispatchQueue.main.async {
                guard let self, !self.isStopping else { return }
                let message = "The face engine stopped unexpectedly (status \(process.terminationStatus))."
                self.fail(message)
            }
        }

        launchTime = .now()
        do {
            try process.run()
            Self.logger.info("Bundled ArcFace recognition process started")
        } catch {
            outputPipe.fileHandleForReading.readabilityHandler = nil
            fail("Could not start the bundled face engine: \(error.localizedDescription)")
            return
        }
        self.process = process
        self.inputPipe = inputPipe
        self.outputPipe = outputPipe

        // Capture is active only during the confirmed locked-screen scan; each
        // frame is sent through the existing Vision and ArcFace pipeline.
        let camera = BackgroundCameraCapture(
            detectEveryFrame: true,
            deviceUniqueID: CameraDeviceSettings.activeCameraDeviceUniqueID()
        )
        cameraStartTime = .now()
        camera.onFailure = { [weak self] message in self?.fail(message) }
        camera.onPermissionFailure = { [weak self] message in
            self?.fail(message, permissionUnavailable: true)
        }
        camera.onReady = { [weak self] in
            guard let self else { return }
            Self.logger.info("Camera frame source is ready")
            if let cameraStartTime = self.cameraStartTime {
                let elapsed = Double(DispatchTime.now().uptimeNanoseconds - cameraStartTime.uptimeNanoseconds) / 1_000_000
                fputs(String(format: "[Startup] Camera initialization: %.1f ms\n", elapsed), stderr)
            }
            self.didCameraBecomeReady = true
            DispatchQueue.main.async { [weak self] in self?.onCameraReady?() }
            if self.didReportEngineReady {
                self.publishStatus("Ready")
            }
        }
        self.camera = camera
        camera.start()
    }

    private func consumeOutput(_ data: Data) {
        outputBuffer.append(data)
        let newline = Data([0x0A])

        while let lineRange = outputBuffer.range(of: newline) {
            let lineData = outputBuffer.subdata(in: outputBuffer.startIndex..<lineRange.lowerBound)
            outputBuffer.removeSubrange(outputBuffer.startIndex..<lineRange.upperBound)
            guard
                let event = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any],
                let eventName = event["event"] as? String
            else {
                continue
            }

            DispatchQueue.main.async { [weak self] in self?.handle(eventName: eventName, event: event) }
        }
    }

    private func handle(eventName: String, event: [String: Any]) {
        switch eventName {
        case "engine_state":
            guard let state = event["state"] as? String else { return }
            switch state {
            case "initializing":
                if let launchTime {
                    let elapsed = Double(DispatchTime.now().uptimeNanoseconds - launchTime.uptimeNanoseconds) / 1_000_000
                    fputs(String(format: "[Startup] Python process startup: %.1f ms\n", elapsed), stderr)
                }
                publishStatus("Starting Camera")
            case "loading_engine": publishStatus("Loading Engine")
            case "ready":
                didReportEngineReady = true
                if let launchTime {
                    let elapsed = Double(DispatchTime.now().uptimeNanoseconds - launchTime.uptimeNanoseconds) / 1_000_000
                    fputs(String(format: "[Startup] Python process to Ready: %.1f ms\n", elapsed), stderr)
                }
                if didCameraBecomeReady { publishStatus("Ready") }
            case "recognizing": publishStatus("Recognizing")
            default: break
            }
        case "timing":
            let stage = event["stage"] as? String ?? "Engine startup"
            let milliseconds = event["milliseconds"] as? Double ?? 0
            fputs(String(format: "[Startup] %@: %.1f ms\n", stage, milliseconds), stderr)
        case "frame_request":
            publishStatus("Recognizing")
            camera?.requestFrame { [weak self] result in
                switch result {
                case .success(let frame):
                    guard let self else { return }
                    self.frameTimingLock.lock()
                    self.lastFrameSentAt = .now()
                    self.frameTimingLock.unlock()
                    self.send(frame)
                case .failure(let error):
                    DispatchQueue.main.async { [weak self] in
                        self?.fail("Camera capture failed: \(error.localizedDescription)")
                    }
                }
            }
        case "recognition_status":
            let username = (event["username"] as? String).flatMap { $0.isEmpty ? nil : $0 }
            onRecognitionChange?(username)
        case "recognition_sample":
            let sample = FaceMatchSample(
                username: (event["username"] as? String).flatMap { $0.isEmpty ? nil : $0 },
                displayName: event["display_name"] as? String,
                faceCount: event["face_count"] as? Int ?? 0,
                livenessPending: event["liveness_pending"] as? Bool ?? false
            )
            DispatchQueue.main.async { [weak self] in self?.onRecognitionSample?(sample) }
        case "frame_processed":
            frameTimingLock.lock()
            let lastFrameSentAt = self.lastFrameSentAt
            frameTimingLock.unlock()
            guard let lastFrameSentAt else { return }
            let elapsed = Double(DispatchTime.now().uptimeNanoseconds - lastFrameSentAt.uptimeNanoseconds) / 1_000_000
            roundTripMilliseconds += elapsed
            roundTripFrameCount += 1
            if roundTripFrameCount % 30 == 0 {
                let average = roundTripMilliseconds / Double(roundTripFrameCount)
                fputs(String(format: "[Performance] Camera-to-ArcFace round trip average (%d frames): %.1f ms\n", roundTripFrameCount, average), stderr)
                logHostProcessUsage()
            }
        case "engine_error":
            fail(event["message"] as? String ?? "The recognition engine could not start.")
        default:
            break
        }
    }

    private func send(_ frame: CapturedRecognitionFrame) {
        let metadata: Data
        do {
            metadata = try JSONSerialization.data(withJSONObject: [
                "faces": frame.faces,
                "width": frame.width,
                "height": frame.height,
                "bytes_per_row": frame.bytesPerRow,
            ])
        } catch {
            fail("Vision results could not be encoded for the local recognition engine.")
            return
        }

        var metadataLength = UInt32(metadata.count).bigEndian
        var packet = Data()
        withUnsafeBytes(of: &metadataLength) { packet.append(contentsOf: $0) }
        packet.append(metadata)
        packet.append(frame.bgraData)
        guard packet.count <= 16 * 1024 * 1024 else {
            fail("The camera frame is too large to process safely.")
            return
        }

        var packetLength = UInt32(packet.count).bigEndian
        var framedPacket = Data()
        withUnsafeBytes(of: &packetLength) { framedPacket.append(contentsOf: $0) }
        framedPacket.append(packet)

        inputPipeWriteLock.lock()
        defer { inputPipeWriteLock.unlock() }
        guard !isStopping, let inputPipe else { return }
        do {
            // Serialize full-frame writes with shutdown, so stop() cannot
            // close the pipe between a frame header and its payload.
            try inputPipe.fileHandleForWriting.write(contentsOf: framedPacket)
        } catch {
            guard !isStopping else { return }
            DispatchQueue.main.async { [weak self] in
                self?.fail("Could not send a camera frame to the local engine: \(error.localizedDescription)")
            }
        }
    }

    private func publishStatus(_ status: String) {
        DispatchQueue.main.async { [weak self] in self?.onStatusChange?(status) }
    }

    private func logHostProcessUsage() {
        var usage = rusage()
        guard getrusage(RUSAGE_SELF, &usage) == 0 else { return }
        let cpuSeconds = Double(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec)
            + Double(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1_000_000
        let memoryMB = Double(usage.ru_maxrss) / (1024 * 1024)
        fputs(String(format: "[Performance] App CPU time: %.2f s, peak memory: %.1f MB\n", cpuSeconds, memoryMB), stderr)
    }

    private func fail(_ message: String, permissionUnavailable: Bool = false) {
        DispatchQueue.main.async { [weak self] in
            guard let self, !self.isStopping else { return }
            if permissionUnavailable {
                self.onPermissionUnavailable?(message)
            } else {
                self.onError?(message)
            }
            self.stop()
        }
    }

    func stop(completion: (() -> Void)? = nil) {
        let timestamp = String(format: "%.3f", Date().timeIntervalSince1970)
        if let completion {
            if hasFinishedStopping {
                DispatchQueue.main.async(execute: completion)
                return
            }
            stopCompletions.append(completion)
        }
        inputPipeWriteLock.lock()
        guard !isStopping else {
            inputPipeWriteLock.unlock()
            return
        }
        isStopping = true
        let inputPipeToClose = inputPipe
        inputPipe = nil
        inputPipeWriteLock.unlock()
        Self.logger.info("[\(timestamp, privacy: .public)] Recognition service teardown started")
        let group = DispatchGroup()

        if let camera {
            group.enter()
            camera.stop {
                Self.logger.info("Camera teardown acknowledged by AVFoundation")
                group.leave()
            }
        } else {
            Self.logger.info("Recognition teardown has no active camera session")
        }
        camera = nil

        inputPipeToClose?.fileHandleForWriting.closeFile()
        if let process {
            self.process = nil
            if process.isRunning {
                group.enter()
                process.terminate()
                DispatchQueue.global(qos: .utility).async {
                    process.waitUntilExit()
                    Self.logger.info("ArcFace process termination acknowledged; status: \(process.terminationStatus, privacy: .public)")
                    group.leave()
                }
            } else {
                Self.logger.info("ArcFace process had already exited")
            }
        } else {
            Self.logger.info("Recognition teardown has no active ArcFace process")
        }
        outputPipe?.fileHandleForReading.readabilityHandler = nil
        outputPipe = nil

        // Keep the service alive until both camera teardown and engine exit
        // have acknowledged completion. The coordinator drops its reference
        // immediately after requesting stop.
        group.notify(queue: .main) { [self] in
            self.hasFinishedStopping = true
            Self.logger.info("Recognition service teardown fully acknowledged")
            let completions = self.stopCompletions
            self.stopCompletions.removeAll()
            completions.forEach { $0() }
        }
    }
}
