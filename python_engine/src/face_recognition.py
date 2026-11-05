"""Real-time face recognition using the project's MediaPipe and ArcFace models."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
import warnings

import cv2
import mediapipe as mp
import numpy as np

from python_engine.src.embedding_config import ALIGNMENT_VERSION, PREPROCESSING_VERSION
from python_engine.src.face_embeddings import (
    get_embedding,
    get_model_fingerprint,
    load_model,
    normalize_embedding,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
EMBEDDINGS_DIR = ROOT_DIR / "data" / "embeddings"
LANDMARKER_MODEL_PATH = ROOT_DIR / "models" / "face_landmarker.task"
EMBEDDING_SIZE = 512
# Provisional starting values from the refreshed enrollment comparison:
# observed genuine Tanmai was about 0.65 and impostor Mihir about 0.23.
# Keep these configurable and recalibrate with more genuine/impostor sessions.
DEFAULT_SIMILARITY_THRESHOLD = 0.50
DEFAULT_MINIMUM_MARGIN = 0.10
_THRESHOLD_UNSET = object()
ROW_NORM_TOLERANCE = 1e-3


class RecognitionError(RuntimeError):
    """Raised when the recognition session cannot be started or continued."""


class CameraError(RecognitionError):
    """Raised when the webcam cannot provide frames."""


@dataclass(frozen=True)
class RecognitionMatch:
    username: str | None
    similarity: float | None
    margin: float | None
    scores: dict[str, float]
    reason: str


def validate_embedding_matrix(embeddings, source="embeddings"):
    """Validate a stored (N, 512) matrix and return float32 values."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] != EMBEDDING_SIZE:
        raise ValueError(
            f"{source} must have shape (N, {EMBEDDING_SIZE}); "
            f"got {matrix.shape}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{source} contains non-finite values.")

    norms = np.linalg.norm(matrix, axis=1)
    if not np.allclose(norms, 1.0, rtol=ROW_NORM_TOLERANCE, atol=ROW_NORM_TOLERANCE):
        raise ValueError(f"{source} contains rows that are not L2-normalized.")
    return matrix


def load_registered_embeddings(embeddings_dir=EMBEDDINGS_DIR):
    """Load only complete, current-version user arrays named by JSON manifests."""
    embeddings_dir = Path(embeddings_dir)
    users = {}

    if not embeddings_dir.is_dir():
        warnings.warn(f"Embeddings directory is missing: {embeddings_dir}")
        return users

    manifests = sorted(embeddings_dir.glob("*.json"))
    if not manifests:
        warnings.warn(f"No embedding metadata manifests found in {embeddings_dir}")

    try:
        current_model_sha256 = get_model_fingerprint()
    except OSError as error:
        warnings.warn(f"Cannot verify the ArcFace model fingerprint: {error}")
        return users

    for manifest_path in manifests:
        try:
            metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            warnings.warn(f"Skipping unreadable metadata {manifest_path.name}: {error}")
            continue
        if not isinstance(metadata, dict):
            warnings.warn(f"Skipping malformed metadata manifest: {manifest_path.name}")
            continue

        username = metadata.get("username")
        if (
            not isinstance(username, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{3,32}", username)
            or manifest_path.stem != username
        ):
            warnings.warn(f"Skipping invalid username metadata: {manifest_path.name}")
            continue

        if metadata.get("status") != "complete":
            warnings.warn(f"Skipping {username}: metadata status is not complete.")
            continue
        if metadata.get("alignment_version") != ALIGNMENT_VERSION:
            warnings.warn(f"Skipping {username}: alignment version is stale or missing.")
            continue
        if metadata.get("preprocessing_version") != PREPROCESSING_VERSION:
            warnings.warn(f"Skipping {username}: preprocessing version is stale or missing.")
            continue
        if metadata.get("arcface_model_sha256") != current_model_sha256:
            warnings.warn(
                f"Skipping {username}: embeddings were generated with a different "
                "ArcFace model. Regenerate embeddings from the registered images."
            )
            continue

        expected_filename = f"{username}.npy"
        if metadata.get("embedding_file") != expected_filename:
            warnings.warn(f"Skipping {username}: metadata does not name {expected_filename}.")
            continue

        embedding_path = embeddings_dir / expected_filename
        try:
            matrix = validate_embedding_matrix(
                np.load(embedding_path, allow_pickle=False),
                source=embedding_path.name,
            )
        except Exception as error:
            warnings.warn(f"Skipping {username}: invalid embedding file: {error}")
            continue

        if metadata.get("embedding_dimensions") != EMBEDDING_SIZE:
            warnings.warn(f"Skipping {username}: metadata embedding dimension is invalid.")
            continue
        if metadata.get("successful_embeddings") != matrix.shape[0]:
            warnings.warn(f"Skipping {username}: metadata count does not match the array.")
            continue

        users[username] = matrix

    return users


def aggregate_similarity(query_embedding, references, top_k=3):
    """Return the mean of a user's top-k reference cosine similarities."""
    query = np.asarray(query_embedding, dtype=np.float32)
    if query.shape != (EMBEDDING_SIZE,) or not np.all(np.isfinite(query)):
        raise ValueError(f"Query embedding must be a finite ({EMBEDDING_SIZE},) vector.")
    query = normalize_embedding(query)
    matrix = validate_embedding_matrix(references, source="reference embeddings")

    similarities = matrix @ query
    count = min(max(1, int(top_k)), similarities.size)
    best = np.partition(similarities, similarities.size - count)[-count:]
    return float(np.mean(best))


def _environment_threshold(name, explicit_value, default_value=None):
    value = explicit_value
    if value is _THRESHOLD_UNSET:
        raw_value = os.getenv(name)
        if raw_value is None:
            value = default_value
        else:
            try:
                value = float(raw_value)
            except ValueError as error:
                raise RecognitionError(f"{name} must be a number.") from error
    elif value is None:
        raw_value = os.getenv(name)
        if raw_value is not None:
            try:
                value = float(raw_value)
            except ValueError as error:
                raise RecognitionError(f"{name} must be a number.") from error
    if value is not None:
        try:
            value = float(value)
        except (TypeError, ValueError) as error:
            raise RecognitionError(f"{name} must be a number.") from error
    return value


def _environment_bool(name, explicit_value):
    if explicit_value is not None:
        return bool(explicit_value)
    value = os.getenv(name, "").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"", "0", "false", "no", "off"}:
        return False
    raise RecognitionError(f"{name} must be set to 1/0, true/false, yes/no, or on/off.")


def create_landmarker(max_faces):
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(LANDMARKER_MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=max_faces,
        min_face_detection_confidence=0.6,
        min_face_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def face_box_from_landmarks(landmarks, frame_shape, padding=0.15):
    """Return a clamped (x1, y1, x2, y2) box in the landmark frame's pixels."""
    height, width = frame_shape[:2]
    if not landmarks or width <= 0 or height <= 0:
        return None

    xs = np.asarray([point.x for point in landmarks], dtype=np.float32)
    ys = np.asarray([point.y for point in landmarks], dtype=np.float32)
    if not np.all(np.isfinite(xs)) or not np.all(np.isfinite(ys)):
        return None

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    pad_x = (x_max - x_min) * padding
    pad_y = (y_max - y_min) * padding

    x1 = max(0, int((x_min - pad_x) * width))
    y1 = max(0, int((y_min - pad_y) * height))
    x2 = min(width, int((x_max + pad_x) * width))
    y2 = min(height, int((y_max + pad_y) * height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


class FaceRecognition:
    """Own an ArcFace/MediaPipe session and run recognition on webcam frames."""

    def __init__(
        self,
        camera_index=0,
        embeddings_dir=EMBEDDINGS_DIR,
        similarity_threshold=_THRESHOLD_UNSET,
        minimum_margin=_THRESHOLD_UNSET,
        max_faces=5,
        top_k=3,
        diagnostic_mode=None,
        diagnostic_subject=None,
        diagnostic_interval_seconds=1.0,
        landmarker=None,
    ):
        if not isinstance(max_faces, int) or max_faces < 1:
            raise ValueError("max_faces must be a positive integer.")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        self.camera_index = camera_index
        self.max_faces = max_faces
        self.top_k = top_k
        self.diagnostic_mode = _environment_bool(
            "MAC_ME_DIAGNOSTICS", diagnostic_mode
        )
        self.diagnostic_subject = (
            diagnostic_subject
            if diagnostic_subject is not None
            else os.getenv("MAC_ME_DIAGNOSTIC_SUBJECT")
        )
        try:
            self.diagnostic_interval_seconds = float(diagnostic_interval_seconds)
        except (TypeError, ValueError) as error:
            raise RecognitionError("Diagnostic interval must be a number of seconds.") from error
        if self.diagnostic_interval_seconds < 0:
            raise RecognitionError("Diagnostic interval cannot be negative.")
        self._last_diagnostic_at = {}
        self.similarity_threshold = _environment_threshold(
            "MAC_ME_SIMILARITY_THRESHOLD",
            similarity_threshold,
            DEFAULT_SIMILARITY_THRESHOLD,
        )
        self.minimum_margin = _environment_threshold(
            "MAC_ME_MINIMUM_MARGIN",
            minimum_margin,
            DEFAULT_MINIMUM_MARGIN,
        )
        if self.similarity_threshold is not None and not -1 <= self.similarity_threshold <= 1:
            raise RecognitionError("Similarity threshold must be between -1 and 1.")
        if self.minimum_margin is not None and not 0 <= self.minimum_margin <= 2:
            raise RecognitionError("Minimum margin must be between 0 and 2.")

        self.registered_users = load_registered_embeddings(embeddings_dir)
        if not self.registered_users:
            raise RecognitionError(
                "No valid registered embeddings were found. Regenerate embeddings "
                "for at least one user with the current alignment version."
            )

        if self.similarity_threshold is None:
            warnings.warn(
                "Similarity threshold is not calibrated; all faces will be Unknown. "
                "Set MAC_ME_SIMILARITY_THRESHOLD after evaluating validation data."
            )
        if self.minimum_margin is None and len(self.registered_users) > 1:
            warnings.warn(
                "Minimum margin is not calibrated; matches will be Unknown when "
                "multiple users are enrolled. Set MAC_ME_MINIMUM_MARGIN."
            )

        try:
            load_model()
            self.landmarker = landmarker or create_landmarker(max_faces)
        except Exception as error:
            raise RecognitionError(f"Could not initialize recognition models: {error}") from error

        self._owns_landmarker = landmarker is None
        self.last_timestamp_ms = -1
        self._closed = False

    def classify_embedding(self, embedding):
        query = np.asarray(embedding, dtype=np.float32)
        if query.shape != (EMBEDDING_SIZE,) or not np.all(np.isfinite(query)):
            raise ValueError(f"Query embedding must be a finite ({EMBEDDING_SIZE},) vector.")
        query = normalize_embedding(query)

        scores = {
            username: aggregate_similarity(query, references, self.top_k)
            for username, references in self.registered_users.items()
        }
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_username, best_score = ranked[0]
        margin = best_score - ranked[1][1] if len(ranked) > 1 else None

        if self.similarity_threshold is None:
            return RecognitionMatch(None, best_score, margin, scores, "confidence threshold is uncalibrated")
        if best_score < self.similarity_threshold:
            return RecognitionMatch(None, best_score, margin, scores, "similarity is below threshold")
        if margin is not None:
            if self.minimum_margin is None:
                return RecognitionMatch(None, best_score, margin, scores, "minimum margin is uncalibrated")
            if margin < self.minimum_margin:
                return RecognitionMatch(None, best_score, margin, scores, "best and second-best scores are too close")

        return RecognitionMatch(best_username, best_score, margin, scores, "matched")

    def recognize_frame(self, frame, timestamp_ms=None):
        """Recognize every face in an unmirrored BGR frame."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR image with three channels.")

        if timestamp_ms is None:
            timestamp_ms = time.monotonic_ns() // 1_000_000
        timestamp_ms = max(int(timestamp_ms), self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        try:
            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception as error:
            raise RecognitionError(f"MediaPipe face detection failed: {error}") from error

        recognitions = []
        for face_index, landmarks in enumerate(result.face_landmarks):
            box = face_box_from_landmarks(landmarks, frame.shape)
            try:
                # Use the same unmirrored BGR frame that produced these
                # normalized landmarks so alignment coordinates stay consistent.
                embedding = get_embedding(frame, landmarks)
                match = self.classify_embedding(embedding)
                ranked = sorted(
                    match.scores.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
                recognition = {
                    "box": box,
                    "username": match.username,
                    "similarity": match.similarity,
                    "margin": match.margin,
                    "scores": match.scores,
                    "best_candidate": ranked[0] if ranked else None,
                    "second_candidate": ranked[1] if len(ranked) > 1 else None,
                    "reason": match.reason,
                }
                recognitions.append(recognition)
                self._log_diagnostic(face_index, recognition)
            except Exception as error:
                recognition = {
                    "box": box,
                    "username": None,
                    "similarity": None,
                    "margin": None,
                    "scores": {},
                    "best_candidate": None,
                    "second_candidate": None,
                    "reason": f"embedding failed: {error}",
                }
                recognitions.append(recognition)
                self._log_diagnostic(face_index, recognition)
        return recognitions

    def _log_diagnostic(self, face_index, recognition):
        """Emit calibration data without changing the authentication result."""
        if not getattr(self, "diagnostic_mode", False):
            return

        now = time.monotonic()
        if not hasattr(self, "_last_diagnostic_at"):
            self._last_diagnostic_at = {}
        last_logged = self._last_diagnostic_at.get(face_index)
        interval = getattr(self, "diagnostic_interval_seconds", 1.0)
        if last_logged is not None and now - last_logged < interval:
            return
        self._last_diagnostic_at[face_index] = now

        best = recognition.get("best_candidate")
        second = recognition.get("second_candidate")
        record = {
            "event": "face_recognition_diagnostic",
            "timestamp": time.time(),
            "face_index": face_index,
            "subject_label": getattr(self, "diagnostic_subject", None) or "unspecified",
            "scores": recognition.get("scores", {}),
            "best_candidate": (
                {"username": best[0], "score": best[1]} if best else None
            ),
            "second_candidate": (
                {"username": second[0], "score": second[1]} if second else None
            ),
            "margin": recognition.get("margin"),
            "similarity_threshold": getattr(self, "similarity_threshold", None),
            "minimum_margin": getattr(self, "minimum_margin", None),
            "decision": recognition.get("username") or "Unknown",
            "reason": recognition.get("reason"),
        }
        print(json.dumps(record, sort_keys=True), flush=True)

    @staticmethod
    def draw_recognitions(frame, recognitions, mirrored=False):
        output = frame.copy()
        frame_width = output.shape[1]
        for recognition in recognitions:
            box = recognition["box"]
            if box is None:
                continue
            x1, y1, x2, y2 = box
            if mirrored:
                x1, x2 = frame_width - x2, frame_width - x1
            username = recognition["username"] or "Unknown"
            similarity = recognition["similarity"]
            label = username if similarity is None else f"{username} ({similarity:.2f})"
            color = (0, 200, 0) if recognition["username"] else (0, 0, 255)
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                output,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )
        return output

    def run(self):
        camera = None
        try:
            camera = cv2.VideoCapture(self.camera_index)
            if not camera.isOpened():
                raise CameraError(f"Cannot access camera {self.camera_index}.")

            while True:
                ok, frame = camera.read()
                if not ok or frame is None:
                    raise CameraError("Camera stopped returning frames.")

                recognitions = self.recognize_frame(frame)
                # Draw on the mirrored preview copy so the labels stay
                # readable; reflect box coordinates to keep them on the face.
                preview = cv2.flip(frame, 1)
                preview = self.draw_recognitions(
                    preview, recognitions, mirrored=True
                )
                if not recognitions:
                    cv2.putText(
                        preview,
                        "No face detected",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                    )

                cv2.imshow("Mac-Me-In Face Recognition", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            if camera is not None:
                camera.release()
            self.close()
            cv2.destroyAllWindows()

    def close(self):
        if not self._closed and self._owns_landmarker:
            self.landmarker.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
