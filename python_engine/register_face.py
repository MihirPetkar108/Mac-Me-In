"""Consume native camera frames for guided local face registration."""

import argparse
import json

if __package__:
    from .src.vision_registration import run_vision_registration
else:
    from src.vision_registration import run_vision_registration


def main():
    parser = argparse.ArgumentParser(
        description="Register a user with guided face-pose capture."
    )
    parser.add_argument(
        "username",
        nargs="?",
        help="Username (prompted for if omitted).",
    )
    parser.add_argument(
        "--frame-stream",
        action="store_true",
        help="Read AVFoundation/Vision frames from standard input.",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace an existing identity after a successful recapture.",
    )
    parser.add_argument(
        "--display-name",
        help="Name shown for this profile; the positional username is its unique profile ID.",
    )
    args = parser.parse_args()
    username = args.username or input("Username: ").strip()

    try:
        if not args.frame_stream:
            parser.error("--frame-stream is required; camera capture is provided by the Mac app.")
        print(json.dumps({"event": "registration_status", "phase": "capture_started"}), flush=True)
        return run_vision_registration(
            username,
            __import__("sys").stdin.buffer,
            replace_existing=args.replace,
            display_name=args.display_name,
        )
    except (ValueError, FileExistsError, FileNotFoundError, OSError, RuntimeError) as error:
        print(
            json.dumps({
                "event": "registration_status",
                "phase": "error",
                "message": str(error),
            }),
            flush=True,
        )
        print(f"[REGISTRATION ERROR] {error}")
        return 1
    except Exception as error:
        print(
            json.dumps({
                "event": "registration_status",
                "phase": "error",
                "message": str(error),
            }),
            flush=True,
        )
        print(f"[REGISTRATION ERROR] {error}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
