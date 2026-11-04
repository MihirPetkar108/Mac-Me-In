import cv2

def start_camera():

    # Access default camera
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Cannot access camera")
        return

    print("Camera started successfully!")

    while True:

        # Capture frame
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame")
            break

        # Display video
        cv2.imshow("Face Unlock - Camera", frame)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_camera()