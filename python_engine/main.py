import json
import sys
import time


_MODULE_IMPORT_STARTED = time.perf_counter()


def main(frame_stream=None, status_callback=None, native_vision=False):
    startup_started = time.perf_counter()
    if __package__:
        from .src.face_recognition import FaceRecognition, RecognitionError
    else:
        from src.face_recognition import FaceRecognition, RecognitionError

    print(
        f"[Startup] Python engine imports: "
        f"{(time.perf_counter() - startup_started) * 1000:.1f} ms "
        f"(module load elapsed "
        f"{(time.perf_counter() - _MODULE_IMPORT_STARTED) * 1000:.1f} ms)",
        file=sys.stderr,
        flush=True,
    )

    if status_callback is None:
        def status_callback(state):
            print(json.dumps({"event": "engine_state", "state": state}), flush=True)

    try:
        with FaceRecognition(status_callback=status_callback) as recognizer:
            recognizer.run(frame_stream=frame_stream, native_vision=native_vision)
    except RecognitionError as error:
        print(
            json.dumps({"event": "engine_error", "message": str(error)}),
            flush=True,
        )
        print(f"Face recognition could not continue: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("[Startup] Face recognition stopped.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    main()
