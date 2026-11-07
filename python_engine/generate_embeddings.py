"""Generate ArcFace embeddings from native Vision aligned registration samples."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

import cv2
import numpy as np

if __package__:
    from .src.embedding_config import ALIGNMENT_VERSION, PREPROCESSING_VERSION
    from .src.face_embeddings import get_embedding, get_model_fingerprint, load_model
    from .src.local_paths import engine_resource_directory, local_data_directory
    from .src.vision_registration import VISION_ALIGNED_MARKER
else:
    from src.embedding_config import ALIGNMENT_VERSION, PREPROCESSING_VERSION
    from src.face_embeddings import get_embedding, get_model_fingerprint, load_model
    from src.local_paths import engine_resource_directory, local_data_directory
    from src.vision_registration import VISION_ALIGNED_MARKER

ROOT_DIR = engine_resource_directory(Path(__file__).resolve().parent)
DATA_DIR = local_data_directory(ROOT_DIR)
REGISTERED_FACES_DIR = DATA_DIR / "registered_faces"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"


class EmbeddingGenerationError(RuntimeError):
    """Raised when a user's embeddings could not be generated safely."""


def generate_user_embeddings(username):
    username = username.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,32}", username):
        raise EmbeddingGenerationError("Username must contain 3-32 letters, numbers, _ or -.")

    user_directory = REGISTERED_FACES_DIR / username
    marker = user_directory / VISION_ALIGNED_MARKER
    if not marker.is_file():
        raise EmbeddingGenerationError(
            "These are legacy face crops without saved Vision alignment points. "
            "Their existing embedding remains usable; re-register this profile to rebuild it."
        )
    image_paths = sorted(user_directory.glob("*.png"))
    if not image_paths:
        raise EmbeddingGenerationError(f"No aligned face samples found for '{username}'.")

    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(EMBEDDINGS_DIR, 0o700)
    load_model()
    model_fingerprint = get_model_fingerprint()
    embeddings = []
    failures = []
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None or image.shape[:2] != (112, 112):
            failures.append({"file": image_path.name, "error": "Expected a 112x112 aligned PNG."})
            continue
        try:
            vector = np.asarray(get_embedding(image), dtype=np.float32)
            if vector.shape != (512,) or not np.all(np.isfinite(vector)):
                raise ValueError("ArcFace returned an invalid 512-dimensional vector.")
            embeddings.append(vector)
        except Exception as error:
            failures.append({"file": image_path.name, "error": str(error)})

    if failures or not embeddings:
        raise EmbeddingGenerationError(
            f"Could not process all aligned samples: {json.dumps(failures)}"
        )

    matrix = np.asarray(embeddings, dtype=np.float32)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    embedding_path = EMBEDDINGS_DIR / f"{username}.npy"
    metadata_path = EMBEDDINGS_DIR / f"{username}.json"
    np.save(embedding_path, matrix)
    os.chmod(embedding_path, 0o600)
    metadata = {
        "username": username,
        "status": "complete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_images": len(image_paths),
        "successful_embeddings": len(embeddings),
        "failed_images": [],
        "processed_images": [path.name for path in image_paths],
        "embedding_dimensions": 512,
        "alignment_version": ALIGNMENT_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "arcface_model_sha256": model_fingerprint,
        "source_crop_orientation": "unmirrored",
        "registration_pipeline": "AVFoundation+AppleVision",
        "embedding_file": embedding_path.name,
        "output_error": None,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.chmod(metadata_path, 0o600)
    return metadata


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate ArcFace embeddings for a Vision face profile.")
    parser.add_argument("username")
    args = parser.parse_args()
    try:
        metadata = generate_user_embeddings(args.username)
    except (EmbeddingGenerationError, OSError, ValueError) as error:
        print(f"[EMBEDDING ERROR] {error}")
        return 1
    print(f"[SUCCESS] Generated {metadata['successful_embeddings']} embeddings for {args.username}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
