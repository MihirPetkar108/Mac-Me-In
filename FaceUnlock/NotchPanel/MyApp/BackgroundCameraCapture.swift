import AVFoundation
import Vision

struct CapturedRecognitionFrame {
    let bgraData: Data
    let width: Int
    let height: Int
    let bytesPerRow: Int
    let faces: [[String: Any]]
}

/// Captures raw BGRA frames from the built-in camera without a preview window.
final class BackgroundCameraCapture: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {

    enum CaptureError: LocalizedError {
        case builtInCameraUnavailable
        case cannotCreateInput
        case cannotAddInput
        case cannotAddOutput
        case missingPixelBuffer

        var errorDescription: String? {
            switch self {
            case .builtInCameraUnavailable:
                return "The Mac's built-in camera is unavailable."
            case .cannotCreateInput:
                return "macOS could not prepare the built-in camera."
            case .cannotAddInput:
                return "The built-in camera could not be added to the capture session."
            case .cannotAddOutput:
                return "The camera could not provide video frames."
            case .missingPixelBuffer:
                return "The camera returned an empty video frame."
            }
        }
    }

    private let captureQueue = DispatchQueue(label: "dev.macmein.camera.capture")
    private let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private var pendingFrameHandler: ((Result<CapturedRecognitionFrame, Error>) -> Void)?
    private var isConfigured = false
    private var isRunning = false
    private let faceRectanglesRequest = VNDetectFaceRectanglesRequest()
    private let faceLandmarksRequest = VNDetectFaceLandmarksRequest()
    private let sequenceHandler = VNSequenceRequestHandler()
    private var trackingRequests: [VNTrackObjectRequest] = []
    private var framesSinceFaceDetection = 0
    private let faceDetectionInterval = 5
    private let detectEveryFrame: Bool
    private var visionFrameCount = 0
    private var totalVisionMilliseconds = 0.0

    var onReady: (() -> Void)?
    var onFailure: ((String) -> Void)?
    var previewSession: AVCaptureSession { session }

    init(detectEveryFrame: Bool = false) {
        self.detectEveryFrame = detectEveryFrame
        super.init()
    }

    func start() {
        captureQueue.async { [weak self] in
            guard let self, !self.isRunning else { return }

            do {
                try self.configureSessionIfNeeded()
                self.session.startRunning()
                guard self.session.isRunning else {
                    throw CaptureError.builtInCameraUnavailable
                }
                self.isRunning = true
                DispatchQueue.main.async { [weak self] in self?.onReady?() }
            } catch {
                DispatchQueue.main.async { [weak self] in
                    self?.onFailure?(error.localizedDescription)
                }
            }
        }
    }

    /// Holds one frame request until the next capture callback, avoiding frame backlog.
    func requestFrame(_ handler: @escaping (Result<CapturedRecognitionFrame, Error>) -> Void) {
        captureQueue.async { [weak self] in
            guard let self, self.isRunning else {
                handler(.failure(CaptureError.builtInCameraUnavailable))
                return
            }
            self.pendingFrameHandler = handler
        }
    }

    func stop(completion: (() -> Void)? = nil) {
        captureQueue.async { [weak self] in
            guard let self else {
                completion?()
                return
            }
            self.pendingFrameHandler = nil
            if self.isRunning {
                self.session.stopRunning()
            }
            self.isRunning = false
            self.videoOutput.setSampleBufferDelegate(nil, queue: nil)
            self.session.inputs.forEach { self.session.removeInput($0) }
            self.session.outputs.forEach { self.session.removeOutput($0) }
            self.isConfigured = false
            self.trackingRequests.removeAll()
            self.framesSinceFaceDetection = 0
            DispatchQueue.main.async { completion?() }
        }
    }

    private func configureSessionIfNeeded() throws {
        guard !isConfigured else { return }
        guard let camera = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera],
            mediaType: .video,
            position: .front
        ).devices.first else {
            throw CaptureError.builtInCameraUnavailable
        }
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
        isConfigured = true
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let handler = pendingFrameHandler else { return }
        pendingFrameHandler = nil

        do {
            handler(.success(try recognitionFrame(from: sampleBuffer)))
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

        return [
            "box": pixelBox,
            "landmarks": points,
            "yaw": observation.yaw.map { Double(truncating: $0) } ?? 0.0,
            "pitch": observation.pitch.map { Double(truncating: $0) } ?? 0.0,
            "pose_valid": observation.yaw != nil && observation.pitch != nil,
        ]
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
