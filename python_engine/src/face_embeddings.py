import cv2
import hashlib
import numpy as np
import onnxruntime as ort
from pathlib import Path

from .local_paths import engine_resource_directory


# ArcFace model configuration
PROJECT_ROOT = engine_resource_directory(Path(__file__).resolve().parents[1])
MODEL_PATH = PROJECT_ROOT / "models" / "arcface.onnx"

INPUT_SIZE = (112, 112)

# Five-point facial landmark indices from MediaPipe Face Mesh
LANDMARK_INDICES = [33, 263, 1, 61, 291]

# Standard ArcFace five-point reference coordinates
ARC_FACE_TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041]
], dtype=np.float32)


# Global model session
session = None

input_name = None
output_name = None


def get_model_fingerprint():
    """Return a content hash so embeddings from another ArcFace model are rejected."""
    digest = hashlib.sha256()
    with MODEL_PATH.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model():

    global session, input_name, output_name

    if session is not None:
        return session

    print("[ArcFace] Loading model...")

    session = ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]

    input_name = input_info.name
    output_name = output_info.name

    # Verify model input dimensions
    if input_info.shape[1:] != [112, 112, 3]:
        raise ValueError(
            f"Unexpected ArcFace input shape: {input_info.shape}"
        )

    print("[ArcFace] Model loaded successfully.")

    print("Input:", input_info.shape)
    print("Output:", output_info.shape)

    return session


def align_face(image, landmarks=None, source_points=None):

    """
    Align face using five facial landmarks.

    landmarks: MediaPipe Face Landmarker landmarks
    """

    h, w = image.shape[:2]

    if source_points is None:
        if landmarks is None:
            raise ValueError("Face landmarks are required for ArcFace alignment.")
        # Keep the existing MediaPipe landmark mapping for enrollment and fallback.
        source_points = np.array([
            [landmarks[index].x * w, landmarks[index].y * h]
            for index in LANDMARK_INDICES
        ], dtype=np.float32)
    else:
        source_points = np.asarray(source_points, dtype=np.float32)
        if source_points.shape != (5, 2) or not np.all(np.isfinite(source_points)):
            raise ValueError("source_points must contain five finite (x, y) points.")

    # Calculate transformation matrix
    transformation_matrix, _ = cv2.estimateAffinePartial2D(
        source_points,
        ARC_FACE_TEMPLATE
    )

    if transformation_matrix is None:
        raise ValueError("Face alignment failed.")

    # Align face to 112 x 112
    aligned_face = cv2.warpAffine(
        image,
        transformation_matrix,
        INPUT_SIZE,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    return aligned_face


def preprocess_face(face_image):

    """
    Convert face image into ArcFace input format.

    Expected output:
    [1, 112, 112, 3]
    """

    # Convert BGR to RGB
    face_image = cv2.cvtColor(
        face_image,
        cv2.COLOR_BGR2RGB
    )

    # Resize to 112 x 112
    face_image = cv2.resize(
        face_image,
        INPUT_SIZE
    )

    # Convert to float32
    face_image = face_image.astype(np.float32)

    # Normalize pixel values
    face_image = (face_image - 127.5) / 128.0

    # Add batch dimension
    face_image = np.expand_dims(
        face_image,
        axis=0
    )

    return face_image


def normalize_embedding(embedding):

    """
    Apply L2 normalization to embedding.
    """

    norm = np.linalg.norm(embedding)

    if norm == 0:
        raise ValueError("Cannot normalize zero embedding.")

    return embedding / norm


def get_embedding(face_image, landmarks=None, source_points=None):

    """
    Generate ArcFace embedding for a face.

    face_image: BGR image
    landmarks: MediaPipe facial landmarks (optional)
    """

    global session

    # Load model if not already loaded
    if session is None:
        load_model()

    # Align face if landmarks are provided
    if landmarks is not None or source_points is not None:

        face_image = align_face(
            face_image,
            landmarks,
            source_points=source_points,
        )

    # Preprocess image
    processed_face = preprocess_face(face_image)

    # Run ArcFace inference
    result = session.run(
        [output_name],
        {
            input_name: processed_face
        }
    )

    # Extract 512-dimensional embedding
    embedding = result[0][0]

    # Normalize embedding
    embedding = normalize_embedding(embedding)

    return embedding


def compare_embeddings(embedding1, embedding2):

    """
    Calculate cosine similarity between two embeddings.
    """

    embedding1 = normalize_embedding(
        np.asarray(embedding1, dtype=np.float32)
    )

    embedding2 = normalize_embedding(
        np.asarray(embedding2, dtype=np.float32)
    )

    similarity = np.dot(
        embedding1,
        embedding2
    )

    return float(similarity)
