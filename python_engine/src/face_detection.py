import cv2
import mediapipe as mp


class FaceDetector:

    def __init__(self):

        self.mp_face_detection = mp.solutions.face_detection

        self.detector = self.mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.6
        )

    def detect_faces(self, frame):

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        results = self.detector.process(rgb_frame)

        faces = []

        detections = getattr(results, "detections", None)
        if detections:

            for detection in detections:

                bbox = detection.location_data.relative_bounding_box

                h, w, _ = frame.shape

                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)

                width = int(bbox.width * w)
                height = int(bbox.height * h)

                confidence = detection.score[0]

                faces.append({
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height,
                    "confidence": confidence
                })

        return faces

    def close(self):

        self.detector.close()
