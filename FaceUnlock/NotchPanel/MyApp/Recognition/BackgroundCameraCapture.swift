import AVFoundation
import OSLog
import Vision

struct CapturedRecognitionFrame {
    let bgraData: Data
    let width: Int
    let height: Int
    let bytesPerRow: Int
    let faces: [[String: Any]]
}

/// Captures raw BGRA frames from the selected camera without saving recordings.
final class BackgroundCameraCapture: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "Mac-Me-In", category: "CameraCapture")

    enum CaptureError: LocalizedError, Equatable {
        case cameraUnavailable
        case selectedCameraUnavailable
        case cannotCreateInput
        case cannotAddInput
        case cannotAddOutput
        case missingPixelBuffer
        case cameraPermissionDenied

        var errorDescription: String? {
            switch self {
            case .cameraUnavailable:
                return "No video camera is currently available."
            case .selectedCameraUnavailable:
                return "The selected camera is unavailable. Choose a connected camera in Camera settings."
            case .cannotCreateInput:
                return "macOS could not prepare the selected camera."
            case .cannotAddInput:
                return "The selected camera could not be added to the capture session."
            case .cannotAddOutput:
                return "The camera could not provide video frames."
            case .missingPixelBuffer:
                return "The camera returned an empty video frame."
            case .cameraPermissionDenied:
                return "Camera permission is not authorized for Mac Me In."
            }
        }
    }

    private let captureQueue = DispatchQueue(label: "dev.macmein.camera.capture")
    // Session lifecycle operations (especially stopRunning) use a separate
    // queue from the sample-buffer delegate queue. stopRunning is synchronous
    // and can wait for delegate work; running it on captureQueue can deadlock
    // teardown and leave every later lock scan queued forever.
    private let sessionQueue = DispatchQueue(label: "dev.macmein.camera.session")
    private let stateLock = NSLock()
    private let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private var pendingFrameHandler: ((Result<CapturedRecognitionFrame, Error>) -> Void)?
    private var sessionObservers: [NSObjectProtocol] = []
    private var isConfigured = false
    private var isRunning = false
    private var isInterrupted = false
    private var isStopped = false
    private var stopWasScheduled = false
    private var stopDidFinish = false
    private var stopCompletions: [() -> Void] = []
    private var startAttempt = 0
    private let maximumStartAttempts = 4
    private var runtimeRecoveryAttempts = 0
    private let maximumRuntimeRecoveryAttempts = 3
    private let faceRectanglesRequest = VNDetectFaceRectanglesRequest()
    private let faceLandmarksRequest = VNDetectFaceLandmarksRequest()
    private let sequenceHandler = VNSequenceRequestHandler()
    private var trackingRequests: [VNTrackObjectRequest] = []
    private var framesSinceFaceDetection = 0
    private let faceDetectionInterval = 5
    private let detectEveryFrame: Bool
    private let deviceUniqueID: String?
    private var visionFrameCount = 0
    private var totalVisionMilliseconds = 0.0

    var onReady: (() -> Void)?
    var onFailure: ((String) -> Void)?
    var onPermissionFailure: ((String) -> Void)?
    var previewSession: AVCaptureSession { session }

    init(detectEveryFrame: Bool = false, deviceUniqueID: String? = nil) {
        self.detectEveryFrame = detectEveryFrame
        self.deviceUniqueID = deviceUniqueID
        super.init()
        observeCaptureSessionLifecycle()
    }

    func start() {
        sessionQueue.async { [weak self] in
            self?.startCaptureOnSessionQueue()
        }
    }

    private func startCaptureOnSessionQueue() {
        dispatchPrecondition(condition: .onQueue(sessionQueue))
        stateLock.lock()
        let shouldStart = !isStopped
            && (!isRunning || isInterrupted || !session.isRunning)
        stateLock.unlock()
        guard shouldStart else { return }
        startAttempt += 1
        Self.logger.info("Starting camera; initialization attempt \(self.startAttempt, privacy: .public) of \(self.maximumStartAttempts, privacy: .public)")

        do {
            try configureSessionIfNeeded()
            if !session.isRunning { session.startRunning() }
            guard session.isRunning else { throw CaptureError.cameraUnavailable }
            stateLock.lock()
            isRunning = true
            isInterrupted = false
            startAttempt = 0
            stateLock.unlock()
            Self.logger.info("AVFoundation camera capture started or resumed")
            DispatchQueue.main.async { [weak self] in self?.onReady?() }
        } catch {
            let permissionFailure = (error as? CaptureError) == .cameraPermissionDenied
            Self.logger.error("AVFoundation camera initialization failed (permission failure: \(permissionFailure, privacy: .public)): \(error.localizedDescription, privacy: .public)")
            resetSessionGraphForRecovery()
            stateLock.lock()
            isRunning = false
            isInterrupted = false
            let shouldRetry = !isStopped && !permissionFailure && startAttempt < maximumStartAttempts
            let attempt = startAttempt
            if !shouldRetry { startAttempt = 0 }
            stateLock.unlock()

            guard shouldRetry else {
                let message = permissionFailure
                    ? error.localizedDescription
                    : "The camera could not be initialized after \(maximumStartAttempts) attempts: \(error.localizedDescription)"
                DispatchQueue.main.async { [weak self] in
                    if permissionFailure {
                        self?.onPermissionFailure?(message)
                    } else {
                        self?.onFailure?(message)
                    }
                }
                return
            }
            // Brief bounded backoff gives macOS time to publish the camera
            // device again after wake/media-service recovery. Each attempt
            // rediscovers the device and rebuilds the input/output graph.
            let delay = DispatchTimeInterval.milliseconds(250 * attempt)
            Self.logger.info("Retrying camera initialization after temporary unavailability")
            sessionQueue.asyncAfter(deadline: .now() + delay) { [weak self] in
                self?.startCaptureOnSessionQueue()
            }
        }
    }

    private func resetSessionGraphForRecovery() {
        dispatchPrecondition(condition: .onQueue(sessionQueue))
        if session.isRunning { session.stopRunning() }
        videoOutput.setSampleBufferDelegate(nil, queue: nil)
        session.beginConfiguration()
        session.inputs.forEach { session.removeInput($0) }
        session.outputs.forEach { session.removeOutput($0) }
        session.commitConfiguration()
        stateLock.lock()
        isConfigured = false
        stateLock.unlock()
    }

    /// Holds one frame request until the next capture callback, avoiding frame backlog.
    func requestFrame(_ handler: @escaping (Result<CapturedRecognitionFrame, Error>) -> Void) {
        captureQueue.async { [weak self] in
            guard let self else {
                handler(.failure(CaptureError.cameraUnavailable))
                return
            }
            self.stateLock.lock()
            // Keep the engine's single outstanding frame request pending while
            // AVFoundation reports an interruption; the interruption-ended
            // observer restarts this same session and supplies the frame.
            let canWaitForFrame = !self.isStopped && (self.isRunning || self.isInterrupted)
            self.stateLock.unlock()
            guard canWaitForFrame else {
                handler(.failure(CaptureError.cameraUnavailable))
                return
            }
            self.pendingFrameHandler = handler
        }
    }

    func stop(completion: (() -> Void)? = nil) {
        stateLock.lock()
        if let completion { stopCompletions.append(completion) }
        if stopWasScheduled {
            let alreadyFinished = stopDidFinish
            let completions = alreadyFinished ? stopCompletions : []
            if alreadyFinished { stopCompletions.removeAll() }
            stateLock.unlock()
            if alreadyFinished { DispatchQueue.main.async { completions.forEach { $0() } } }
            return
        }
        stopWasScheduled = true
        isStopped = true
        stateLock.unlock()

        // Retain the capture owner until cleanup has run. The service releases
        // its camera property as soon as stop() returns; a weak queued closure
        // would otherwise lose the owner and silently drop the completion.
        sessionQueue.async { [self] in
            self.removeCaptureSessionObservers()
            if self.session.isRunning { self.session.stopRunning() }
            self.videoOutput.setSampleBufferDelegate(nil, queue: nil)
            self.session.beginConfiguration()
            self.session.inputs.forEach { self.session.removeInput($0) }
            self.session.outputs.forEach { self.session.removeOutput($0) }
            self.session.commitConfiguration()
            self.stateLock.lock()
            self.isRunning = false
            self.isInterrupted = false
            self.isConfigured = false
            self.stateLock.unlock()

            // Drain any delegate callback already enqueued before acknowledging
            // teardown, so a subsequent scan cannot overlap this camera.
            self.captureQueue.async { [self] in
                self.pendingFrameHandler = nil
                self.trackingRequests.removeAll()
                self.framesSinceFaceDetection = 0
                self.stateLock.lock()
                self.stopDidFinish = true
                let completions = self.stopCompletions
                self.stopCompletions.removeAll()
                self.stateLock.unlock()
                Self.logger.info("AVFoundation camera teardown completed and acknowledged")
                DispatchQueue.main.async { completions.forEach { $0() } }
            }
        }
    }

    private func configureSessionIfNeeded() throws {
        stateLock.lock()
        let alreadyConfigured = isConfigured
        stateLock.unlock()
        guard !alreadyConfigured else { return }
        guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else {
            throw CaptureError.cameraPermissionDenied
        }
        let availableCameras = CameraDeviceSettings.availableCaptureDevices()
        let camera: AVCaptureDevice
        if let deviceUniqueID {
            guard let selectedCamera = availableCameras.first(where: { $0.uniqueID == deviceUniqueID }) else {
                Self.logger.error("The selected camera is no longer available")
                throw CaptureError.selectedCameraUnavailable
            }
            camera = selectedCamera
        } else if let systemCamera = AVCaptureDevice.default(for: .video) {
            camera = systemCamera
        } else if let availableCamera = availableCameras.first(where: { $0.position == .front })
            ?? availableCameras.first {
            camera = availableCamera
        } else {
            Self.logger.error("No video camera is currently discoverable")
            throw CaptureError.cameraUnavailable
        }
        Self.logger.info("Selected camera: \(camera.localizedName, privacy: .public)")
        guard let input = try? AVCaptureDeviceInput(device: camera) else {
            throw CaptureError.cannotCreateInput
        }

        session.beginConfiguration()
        defer { session.commitConfiguration() }
        if session.canSetSessionPreset(.vga640x480) {
            session.sessionPreset = .vga640x480
        }
        guard session.canAddInput(input) else { throw CaptureError.cannotAddInput }
        session.addInput(input)

        videoOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        guard session.canAddOutput(videoOutput) else { throw CaptureError.cannotAddOutput }
        session.addOutput(videoOutput)
        videoOutput.setSampleBufferDelegate(self, queue: captureQueue)
        stateLock.lock()
        isConfigured = true
        stateLock.unlock()
    }

    private func observeCaptureSessionLifecycle() {
        let center = NotificationCenter.default
        sessionObservers.append(center.addObserver(
            forName: AVCaptureSession.wasInterruptedNotification,
            object: session,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.sessionQueue.async { [weak self] in
                guard let self else { return }
                self.stateLock.lock()
                guard !self.isStopped else { self.stateLock.unlock(); return }
                self.isInterrupted = true
                self.isRunning = false
                self.stateLock.unlock()
                Self.logger.error("Camera capture session was interrupted")
            }
        })
        sessionObservers.append(center.addObserver(
            forName: AVCaptureSession.interruptionEndedNotification,
            object: session,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.sessionQueue.async { [weak self] in
                guard let self else { return }
                self.stateLock.lock()
                let canResume = !self.isStopped && self.isConfigured
                if canResume { self.isInterrupted = true }
                self.stateLock.unlock()
                guard canResume else { return }
                Self.logger.info("Camera interruption ended; restarting the existing capture session")
                self.startCaptureOnSessionQueue()
            }
        })
        sessionObservers.append(center.addObserver(
            forName: AVCaptureSession.runtimeErrorNotification,
            object: session,
            queue: nil
        ) { [weak self] notification in
            guard let self else { return }
            self.sessionQueue.async { [weak self] in
                guard let self else { return }
                self.stateLock.lock()
                let stopped = self.isStopped
                self.stateLock.unlock()
                guard !stopped else { return }
                let error = notification.userInfo?[AVCaptureSessionErrorKey] as? NSError
                let reason = error?.code == -11819
                    ? "media services reset"
                    : "runtime error: \(String(describing: error))"
                self.recoverSession(reason: reason)
            }
        })
        sessionObservers.append(center.addObserver(
            forName: AVCaptureSession.didStopRunningNotification,
            object: session,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.sessionQueue.async { [weak self] in
                guard let self else { return }
                self.stateLock.lock()
                let shouldRecover = !self.isStopped && self.isConfigured && !self.isInterrupted
                self.stateLock.unlock()
                guard shouldRecover else { return }
                self.recoverSession(reason: "unexpected session stop")
            }
        })
    }

    private func recoverSession(reason: String) {
        dispatchPrecondition(condition: .onQueue(sessionQueue))
        stateLock.lock()
        guard !isStopped else { stateLock.unlock(); return }
        runtimeRecoveryAttempts += 1
        let attempt = runtimeRecoveryAttempts
        isRunning = false
        isInterrupted = false
        startAttempt = 0
        stateLock.unlock()

        Self.logger.error("Recovering camera after \(reason, privacy: .public); recovery attempt \(attempt, privacy: .public) of \(self.maximumRuntimeRecoveryAttempts, privacy: .public)")
        guard attempt <= maximumRuntimeRecoveryAttempts else {
            DispatchQueue.main.async { [weak self] in
                self?.onFailure?("The camera kept stopping after wake. Unlock the Mac and retry face recognition.")
            }
            return
        }

        resetSessionGraphForRecovery()
        let delay = DispatchTimeInterval.milliseconds(250 * attempt)
        sessionQueue.asyncAfter(deadline: .now() + delay) { [weak self] in
            self?.startCaptureOnSessionQueue()
        }
    }

    private func removeCaptureSessionObservers() {
        for observer in sessionObservers {
            NotificationCenter.default.removeObserver(observer)
        }
        sessionObservers.removeAll()
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        stateLock.lock()
        let shouldDeliverFrame = !isStopped && isRunning
        stateLock.unlock()
        guard shouldDeliverFrame, let handler = pendingFrameHandler else { return }
        pendingFrameHandler = nil

        do {
            handler(.success(try recognitionFrame(from: sampleBuffer)))
            stateLock.lock()
            runtimeRecoveryAttempts = 0
            stateLock.unlock()
        } catch {
            handler(.failure(error))
        }
    }

    private func recognitionFrame(from sampleBuffer: CMSampleBuffer) throws -> CapturedRecognitionFrame {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            throw CaptureError.missingPixelBuffer
        }
        let started = DispatchTime.now().uptimeNanoseconds
        let requestHandler = VNImageRequestHandler(
            cvPixelBuffer: pixelBuffer,
            orientation: .up,
            options: [:]
        )
        let observations: [VNFaceObservation]
        if detectEveryFrame || trackingRequests.isEmpty || framesSinceFaceDetection >= faceDetectionInterval - 1 {
            try requestHandler.perform([faceRectanglesRequest])
            observations = faceRectanglesRequest.results ?? []
            trackingRequests = observations.map { observation in
                let request = VNTrackObjectRequest(detectedObjectObservation: observation)
                request.trackingLevel = .accurate
                return request
            }
            framesSinceFaceDetection = 0
        } else {
            try sequenceHandler.perform(
                trackingRequests,
                on: pixelBuffer,
                orientation: .up
            )
            var nextTrackingRequests: [VNTrackObjectRequest] = []
            let trackedObservations: [VNFaceObservation] = trackingRequests.compactMap { request in
                guard
                    !request.isLastFrame,
                    let tracked = request.results?.first as? VNDetectedObjectObservation,
                    tracked.confidence >= 0.3
                else {
                    return nil
                }
                request.inputObservation = tracked
                nextTrackingRequests.append(request)
                return VNFaceObservation(
                    requestRevision: VNDetectFaceRectanglesRequest.currentRevision,
                    boundingBox: tracked.boundingBox,
                    roll: nil,
                    yaw: nil,
                    pitch: nil
                )
            }
            if trackedObservations.isEmpty {
                try requestHandler.perform([faceRectanglesRequest])
                observations = faceRectanglesRequest.results ?? []
                trackingRequests = observations.map { observation in
                    let request = VNTrackObjectRequest(detectedObjectObservation: observation)
                    request.trackingLevel = .accurate
                    return request
                }
                framesSinceFaceDetection = 0
            } else {
                observations = trackedObservations
                trackingRequests = nextTrackingRequests
            }
            framesSinceFaceDetection += 1
        }

        faceLandmarksRequest.inputFaceObservations = observations
        try requestHandler.perform([faceLandmarksRequest])
        let landmarkObservations = faceLandmarksRequest.results ?? []

        let imageWidth = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let imageHeight = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        let faces = landmarkObservations.compactMap {
            facePacket(for: $0, imageWidth: imageWidth, imageHeight: imageHeight)
        }
        let latency = Double(DispatchTime.now().uptimeNanoseconds - started) / 1_000_000
        visionFrameCount += 1
        totalVisionMilliseconds += latency
        if visionFrameCount == 1 {
            fputs("[Startup] Vision face detection initialization: \(String(format: "%.1f", latency)) ms\n", stderr)
        } else if visionFrameCount % 30 == 0 {
            let average = totalVisionMilliseconds / Double(visionFrameCount)
            fputs("[Performance] Vision detection average (\(visionFrameCount) frames): \(String(format: "%.1f", average)) ms\n", stderr)
        }

        let raw = try packedBGRA(from: pixelBuffer)
        return CapturedRecognitionFrame(
            bgraData: raw.data,
            width: raw.width,
            height: raw.height,
            bytesPerRow: raw.bytesPerRow,
            faces: faces
        )
    }

    private func facePacket(
        for observation: VNFaceObservation,
        imageWidth: CGFloat,
        imageHeight: CGFloat
    ) -> [String: Any]? {
        guard
            let landmarks = observation.landmarks,
            let leftEye = landmarks.leftEye,
            let rightEye = landmarks.rightEye,
            let nose = landmarks.nose,
            let outerLips = landmarks.outerLips
        else {
            return nil
        }

        let eyes = (leftEye.normalizedPoints + rightEye.normalizedPoints)
            .map { imagePoint($0, in: observation.boundingBox, imageWidth: imageWidth, imageHeight: imageHeight) }
        let lipPoints = outerLips.normalizedPoints
            .map { imagePoint($0, in: observation.boundingBox, imageWidth: imageWidth, imageHeight: imageHeight) }
        let nosePoints = nose.normalizedPoints
            .map { imagePoint($0, in: observation.boundingBox, imageWidth: imageWidth, imageHeight: imageHeight) }
        guard eyes.count >= 2, lipPoints.count >= 2, !nosePoints.isEmpty else { return nil }

        let eyeLeft = eyes.min { $0.x < $1.x }!
        let eyeRight = eyes.max { $0.x < $1.x }!
        let mouthLeft = lipPoints.min { $0.x < $1.x }!
        let mouthRight = lipPoints.max { $0.x < $1.x }!
        let faceCenterX: CGFloat = (eyeLeft.x + eyeRight.x) * 0.5
        let eyeMidY: CGFloat = (eyeLeft.y + eyeRight.y) * 0.5
        let mouthMidY: CGFloat = (mouthLeft.y + mouthRight.y) * 0.5
        let expectedNoseY: CGFloat = (eyeMidY + mouthMidY) * 0.5
        let noseTip: CGPoint = nosePoints.min { first, second in
            let firstX = first.x - faceCenterX
            let firstY = first.y - expectedNoseY
            let secondX = second.x - faceCenterX
            let secondY = second.y - expectedNoseY
            return firstX * firstX + firstY * firstY < secondX * secondX + secondY * secondY
        }!

        let box = observation.boundingBox
        let pixelBox = [
            Int(box.minX * imageWidth),
            Int((1 - box.maxY) * imageHeight),
            Int(box.maxX * imageWidth),
            Int((1 - box.minY) * imageHeight),
        ]
        let points = [eyeLeft, eyeRight, noseTip, mouthLeft, mouthRight]
            .flatMap { [Double($0.x), Double($0.y)] }
        // Head pose is needed by the guided enrollment poses. It is not used
        // as an unlock liveness signal.
        let yaw = observation.yaw.map { Double(truncating: $0) }
        let pitch = observation.pitch.map { Double(truncating: $0) }
        let packet: [String: Any] = [
            "box": pixelBox,
            "landmarks": points,
            "yaw": yaw ?? 0.0,
            "pitch": pitch ?? 0.0,
            "pose_valid": yaw != nil && pitch != nil,
        ]
        return packet
    }

    /// Vision points are face-local with a lower-left origin; ArcFace uses image pixels.
    private func imagePoint(
        _ point: CGPoint,
        in faceBox: CGRect,
        imageWidth: CGFloat,
        imageHeight: CGFloat
    ) -> CGPoint {
        CGPoint(
            x: (faceBox.minX + point.x * faceBox.width) * imageWidth,
            y: (1 - faceBox.minY - point.y * faceBox.height) * imageHeight
        )
    }

    private func packedBGRA(from pixelBuffer: CVPixelBuffer) throws -> (
        data: Data,
        width: Int,
        height: Int,
        bytesPerRow: Int
    ) {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw CaptureError.missingPixelBuffer
        }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let sourceBytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let packedBytesPerRow = width * 4
        if sourceBytesPerRow == packedBytesPerRow {
            let data = Data(bytes: baseAddress, count: sourceBytesPerRow * height)
            return (data, width, height, packedBytesPerRow)
        }

        var packed = Data(count: packedBytesPerRow * height)
        packed.withUnsafeMutableBytes { destination in
            guard let destinationBase = destination.baseAddress else { return }
            for row in 0..<height {
                memcpy(
                    destinationBase.advanced(by: row * packedBytesPerRow),
                    baseAddress.advanced(by: row * sourceBytesPerRow),
                    packedBytesPerRow
                )
            }
        }
        return (packed, width, height, packedBytesPerRow)
    }
}
