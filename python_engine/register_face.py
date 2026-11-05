"""Run guided face registration, then generate that user's embeddings."""

import argparse

from python_engine.generate_embeddings import EmbeddingGenerationError, generate_user_embeddings
from python_engine.src.face_registration import FaceRegistrar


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
        registrar = FaceRegistrar(username)
        registrar.register()
        expected_images = len(registrar.POSES) * registrar.IMAGES_PER_POSE
        captured_images = sum(registrar.pose_counts)
        if captured_images != expected_images:
            print(
                f"Registration incomplete ({captured_images}/{expected_images} images); "
                "embeddings were not generated."
            )
            return 1

        generate_user_embeddings(username)
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        print(f"[REGISTRATION ERROR] {error}")
        return 1
    except EmbeddingGenerationError as error:
        print(f"[EMBEDDING ERROR] Registration completed, but embeddings failed: {error}")
        return 1
    except Exception as error:
        print(f"[REGISTRATION ERROR] {error}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
