import cv2

from src.face_detection import FaceDetector


def start_camera():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Cannot access camera")
        return

    face_detector = FaceDetector()

    print("Camera started successfully!")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Detect faces
            faces = face_detector.detect_faces(frame)

            # Draw bounding boxes
            for face in faces:

                x = face["x"]
                y = face["y"]
                w = face["width"]
                h = face["height"]

                confidence = face["confidence"]

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                label = f"Face: {confidence:.2f}"

                cv2.putText(
                    frame,
                    label,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            cv2.imshow("Face Unlock - Face Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:

        cap.release()
        face_detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    start_camera()