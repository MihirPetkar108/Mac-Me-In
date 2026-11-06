"""Run guided face registration, then generate that user's embeddings."""

import argparse
import json

if __package__:
    from .generate_embeddings import (
        EmbeddingGenerationError,
        generate_user_embeddings,
    )
    from .src.face_registration import FaceRegistrar
else:
    from generate_embeddings import EmbeddingGenerationError, generate_user_embeddings
    from src.face_registration import FaceRegistrar


def main():
    parser = argparse.ArgumentParser(
        description="Register a user with guided face-pose capture."
    )
    parser.add_argument(
        "username",
        nargs="?",
        help="Username (prompted for if omitted).",
    )
    args = parser.parse_args()
    username = args.username or input("Username: ").strip()

    try:
        print(
            json.dumps({"event": "registration_status", "phase": "capture_started"}),
            flush=True,
        )
        registrar = FaceRegistrar(username)
        registrar.register()
        expected_images = len(registrar.POSES) * registrar.IMAGES_PER_POSE
        captured_images = sum(registrar.pose_counts)
        if captured_images != expected_images:
            print(
                json.dumps({
                    "event": "registration_status",
                    "phase": "error",
                    "message": f"Registration incomplete ({captured_images}/{expected_images} images).",
                }),
                flush=True,
            )
            print(
                f"Registration incomplete ({captured_images}/{expected_images} images); "
                "embeddings were not generated."
            )
            return 1

        print(
            json.dumps({"event": "registration_status", "phase": "capture_complete"}),
            flush=True,
        )
        print(
            json.dumps({"event": "registration_status", "phase": "embedding_generation"}),
            flush=True,
        )
        generate_user_embeddings(username)
        print(
            json.dumps({"event": "registration_status", "phase": "complete"}),
            flush=True,
        )
    except (ValueError, FileExistsError, FileNotFoundError) as error:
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
    except EmbeddingGenerationError as error:
        print(
            json.dumps({
                "event": "registration_status",
                "phase": "error",
                "message": str(error),
            }),
            flush=True,
        )
        print(f"[EMBEDDING ERROR] Registration completed, but embeddings failed: {error}")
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
