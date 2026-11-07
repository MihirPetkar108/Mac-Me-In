"""Single executable entry point for the bundled macOS face engine."""

import json
import os
import sys
import time


def _emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def main():
    startup_started = time.perf_counter()
    _emit("engine_state", state="initializing")

    if len(sys.argv) < 2:
        raise SystemExit("Usage: FaceEngine {recognize|register [username]}")

    command = sys.argv.pop(1)
    if command == "register":
        if os.environ.get("MAC_ME_FRAME_STREAM") == "1":
            sys.argv.append("--frame-stream")
        import register_face as registration_app

        return registration_app.main()
    if command == "recognize":
        if len(sys.argv) != 1:
            raise SystemExit("Usage: FaceEngine recognize")

        import main as recognition_app

        _emit(
            "timing",
            stage="Python entrypoint",
            milliseconds=round((time.perf_counter() - startup_started) * 1000, 1),
        )
        _emit("engine_state", state="loading_engine")

        def status_callback(state):
            if state == "ready":
                _emit(
                    "timing",
                    stage="Total engine startup",
                    milliseconds=round(
                        (time.perf_counter() - startup_started) * 1000, 1
                    ),
                )
            _emit("engine_state", state=state)

        frame_stream = (
            sys.stdin.buffer
            if os.environ.get("MAC_ME_FRAME_STREAM") == "1"
            else None
        )
        return recognition_app.main(
            frame_stream=frame_stream,
            status_callback=status_callback,
        )

    raise SystemExit("Unknown FaceEngine command. Use recognize or register.")


if __name__ == "__main__":
    result = main()
    if result is not None:
        raise SystemExit(result)
