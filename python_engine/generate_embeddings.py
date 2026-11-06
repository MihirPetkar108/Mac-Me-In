import argparse
from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .src.face_embeddings import (
        get_embedding,
        get_model_fingerprint,
        load_model,
    )
    from .src.embedding_config import (
        ALIGNMENT_VERSION,
        PREPROCESSING_VERSION,
        UNMIRRORED_CROP_MARKER,
    )
    from .src.local_paths import engine_resource_directory, local_data_directory
    from .src.mediapipe_runtime import mp
else:
    from src.face_embeddings import (
        get_embedding,
        get_model_fingerprint,
        load_model,
    )
    from src.embedding_config import (
        ALIGNMENT_VERSION,
        PREPROCESSING_VERSION,
        UNMIRRORED_CROP_MARKER,
    )
    from src.local_paths import engine_resource_directory, local_data_directory
    from src.mediapipe_runtime import mp


ROOT_DIR = engine_resource_directory(Path(__file__).resolve().parent)
DATA_DIR = local_data_directory(ROOT_DIR)
REGISTERED_FACES_DIR = DATA_DIR / "registered_faces"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
LANDMARKER_MODEL_PATH = ROOT_DIR / "models" / "face_landmarker.task"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class EmbeddingGenerationError(RuntimeError):
    """Raised when a user's embeddings could not be fully generated."""


def create_landmarker():
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(LANDMARKER_MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def invalidate_legacy_embeddings(username):
    """Move embeddings without the current alignment metadata out of use."""
    embedding_path = EMBEDDINGS_DIR / f"{username}.npy"
    metadata_path = EMBEDDINGS_DIR / f"{username}.json"

    if not embedding_path.exists():
        return

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        metadata = {}

    if metadata.get("alignment_version") == ALIGNMENT_VERSION:
        return

    stale_path = EMBEDDINGS_DIR / f"{username}.legacy_mirrored.npy"
    suffix = 1
    while stale_path.exists():
        stale_path = EMBEDDINGS_DIR / f"{username}.legacy_mirrored_{suffix}.npy"
        suffix += 1

    try:
        embedding_path.replace(stale_path)
        if metadata_path.exists():
            metadata["status"] = "stale"
            metadata["alignment_version"] = "legacy-mirrored-crops"
            metadata["invalidated_by_alignment_version"] = ALIGNMENT_VERSION
            metadata_path.write_text(
                json.dumps(metadata, indent=2),
                encoding="utf-8",
            )
    except OSError as error:
        raise EmbeddingGenerationError(
            f"Could not invalidate legacy embeddings for '{username}': "
            f"{error}"
        ) from error

    print(
        f"[INFO] Moved legacy mirrored embeddings to {stale_path.name}; "
        "they will not be used as current embeddings."
    )


def generate_user_embeddings(username):
    """Generate ArcFace embeddings and metadata for one registered user."""
    username = username.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,32}", username):
        raise EmbeddingGenerationError(
            "Username must contain 3-32 letters, numbers, _ or -."
        )

    user_directory = REGISTERED_FACES_DIR / username
    if not user_directory.is_dir():
        raise EmbeddingGenerationError(
            f"Registered image directory not found for '{username}': "
            f"{user_directory}"
        )

    image_paths = sorted(
        path for path in user_directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not image_paths:
        raise EmbeddingGenerationError(
            f"No registered face images found for '{username}'."
        )

    try:
        EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(EMBEDDINGS_DIR, 0o700)
        invalidate_legacy_embeddings(username)
    except OSError as error:
        raise EmbeddingGenerationError(
            f"Could not prepare embedding output for '{username}': {error}"
        ) from error
    except EmbeddingGenerationError:
        raise

    crop_marker = user_directory / UNMIRRORED_CROP_MARKER
    try:
        marker_version = crop_marker.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        marker_version = None
    except OSError as error:
        raise EmbeddingGenerationError(
            f"Could not read crop-orientation marker for '{username}': {error}"
        ) from error

    # Empty markers were written by the immediately preceding implementation,
    # which already stored crops unmirrored.
    crops_are_unmirrored = marker_version in ("", ALIGNMENT_VERSION)
    if marker_version not in (None, "", ALIGNMENT_VERSION):
        raise EmbeddingGenerationError(
            f"Unsupported crop alignment version for '{username}': "
            f"{marker_version}"
        )

    try:
        load_model()
        arcface_model_sha256 = get_model_fingerprint()
    except Exception as error:
        raise EmbeddingGenerationError(
            f"Could not load the ArcFace model: {error}"
        ) from error

    try:
        landmarker = create_landmarker()
    except Exception as error:
        raise EmbeddingGenerationError(
            f"Could not initialize the MediaPipe face landmarker: {error}"
        ) from error

    embeddings = []
    processed_files = []
    failed_files = []

    try:
        for image_path in image_paths:
            try:
                image = cv2.imread(str(image_path))
                if image is None:
                    raise ValueError("Image could not be read.")

                # Existing registrations were saved from the mirrored preview.
                # Normalize those in memory; new registrations carry the marker
                # and are already stored unmirrored.
                if not crops_are_unmirrored:
                    image = cv2.flip(image, 1)

                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_image,
                )
                result = landmarker.detect(mp_image)
                if not result.face_landmarks:
                    raise ValueError("No face landmarks detected.")

                embedding = np.asarray(
                    get_embedding(image, result.face_landmarks[0]),
                    dtype=np.float32,
                )
                if embedding.shape != (512,):
                    raise ValueError(
                        f"Expected a 512-dimensional embedding, got "
                        f"{embedding.shape}."
                    )
                if not np.all(np.isfinite(embedding)):
                    raise ValueError("Embedding contains invalid values.")

                embeddings.append(embedding)
                processed_files.append(image_path.name)
                print(f"[SUCCESS] {image_path.name}: embedding generated")
            except Exception as error:
                failed_files.append({
                    "file": image_path.name,
                    "error": str(error),
                })
                print(f"[ERROR] {image_path.name}: {error}")
    finally:
        landmarker.close()

    try:
        EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise EmbeddingGenerationError(
            f"Could not create embedding output directory "
            f"'{EMBEDDINGS_DIR}': {error}"
        ) from error
    embedding_path = EMBEDDINGS_DIR / f"{username}.npy"
    metadata_path = EMBEDDINGS_DIR / f"{username}.json"

    embeddings_array = np.asarray(embeddings, dtype=np.float32).reshape(-1, 512)
    output_error = None
    if embeddings:
        try:
            np.save(embedding_path, embeddings_array)
            os.chmod(embedding_path, 0o600)
        except OSError as error:
            output_error = f"Could not save embeddings: {error}"

    status = "complete" if not failed_files and not output_error else "partial"
    metadata = {
        "username": username,
        "status": status,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_images": len(image_paths),
        "successful_embeddings": len(embeddings),
        "failed_images": failed_files,
        "processed_images": processed_files,
        "embedding_dimensions": 512,
        "alignment_version": ALIGNMENT_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "arcface_model_sha256": arcface_model_sha256,
        "source_crop_orientation": (
            "unmirrored" if crops_are_unmirrored else "legacy_mirrored"
        ),
        "embedding_file": (
            embedding_path.name if embeddings and not output_error else None
        ),
        "output_error": output_error,
    }
    try:
        with metadata_path.open("w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, indent=2)
        os.chmod(metadata_path, 0o600)
    except OSError as error:
        raise EmbeddingGenerationError(
            f"Could not save processing metadata for '{username}': {error}"
        ) from error

    if failed_files or not embeddings or output_error:
        failure_summary = output_error or (
            f"{len(embeddings)}/{len(image_paths)} images processed"
        )
        raise EmbeddingGenerationError(
            f"Embedding generation for '{username}' was {status}: "
            f"{failure_summary}. "
            f"Details saved to {metadata_path}."
        )

    print(
        f"[SUCCESS] Generated {len(embeddings)} embeddings for '{username}' "
        f"with shape {embeddings_array.shape}."
    )
    print(f"Embeddings: {embedding_path}")
    print(f"Metadata: {metadata_path}")
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Generate ArcFace embeddings for one registered user."
    )
    parser.add_argument(
        "username",
        nargs="?",
        help="Registered username (prompted for if omitted).",
    )
    args = parser.parse_args()
    username = args.username or input("Username to process: ").strip()

    try:
        generate_user_embeddings(username)
    except EmbeddingGenerationError as error:
        print(f"[EMBEDDING ERROR] {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
