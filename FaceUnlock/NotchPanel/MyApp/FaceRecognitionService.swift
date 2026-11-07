import AVFoundation
import Darwin
import Foundation

/// Owns one background camera session and one long-lived Python recognition process.
final class FaceRecognitionService {

    private var process: Process?
    private var inputPipe: Pipe?
    private var outputPipe: Pipe?
    private var outputBuffer = Data()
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

    var onRecognitionChange: ((String?) -> Void)?
    var onStatusChange: ((String) -> Void)?
    var onError: ((String) -> Void)?

    func start() {
        guard !didStart else { return }
        didStart = true
        publishStatus("Initializing")

        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            launchRecognizerAndCamera()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    guard let self else { return }
                    if granted {
                        self.launchRecognizerAndCamera()
                    } else {
                        self.fail("Camera permission was denied. Enable access in System Settings > Privacy & Security > Camera.")
                    }
                }
            }
        case .denied, .restricted:
            fail("Camera access is disabled. Enable Mac-Me-In in System Settings > Privacy & Security > Camera.")
        @unknown default:
            fail("macOS could not determine camera authorization.")
        }
    }

    private func launchRecognizerAndCamera() {
        guard process?.isRunning != true else { return }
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
        } catch {
            outputPipe.fileHandleForReading.readabilityHandler = nil
            fail("Could not start the bundled face engine: \(error.localizedDescription)")
            return
        }
        self.process = process
        self.inputPipe = inputPipe
        self.outputPipe = outputPipe

        let camera = BackgroundCameraCapture()
        cameraStartTime = .now()
        camera.onFailure = { [weak self] message in self?.fail(message) }
        camera.onReady = { [weak self] in
            guard let self else { return }
            if let cameraStartTime = self.cameraStartTime {
                let elapsed = Double(DispatchTime.now().uptimeNanoseconds - cameraStartTime.uptimeNanoseconds) / 1_000_000
                fputs(String(format: "[Startup] Camera initialization: %.1f ms\n", elapsed), stderr)
            }
            self.didCameraBecomeReady = true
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
        guard let inputPipe else {
            fail("The camera produced an invalid frame.")
            return
        }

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
        var header = Data()
        withUnsafeBytes(of: &packetLength) { header.append(contentsOf: $0) }
        do {
            try inputPipe.fileHandleForWriting.write(contentsOf: header)
            try inputPipe.fileHandleForWriting.write(contentsOf: packet)
        } catch {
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

    private func fail(_ message: String) {
        DispatchQueue.main.async { [weak self] in
            guard let self, !self.isStopping else { return }
            self.onError?(message)
            self.stop()
        }
    }

    func stop() {
        guard !isStopping else { return }
        isStopping = true
        camera?.stop()
        camera = nil

        if let inputPipe {
            inputPipe.fileHandleForWriting.closeFile()
        }
        if let process, process.isRunning {
            DispatchQueue.global().asyncAfter(deadline: .now() + 1.0) { [weak process] in
                if process?.isRunning == true { process?.terminate() }
            }
        }
        outputPipe?.fileHandleForReading.readabilityHandler = nil
    }
}
