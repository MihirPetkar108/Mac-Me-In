from python_engine.src.face_recognition import FaceRecognition, RecognitionError


def main():
    try:
        with FaceRecognition() as recognizer:
            recognizer.run()
    except RecognitionError as error:
        print(f"Face recognition could not continue: {error}")
    except KeyboardInterrupt:
        print("Face recognition stopped.")


if __name__ == "__main__":
    main()
