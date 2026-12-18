"""Real-time face recognition using native Vision landmarks and ArcFace."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import resource
import time
import warnings
import struct
import sys

import cv2
import numpy as np

from .embedding_config import ALIGNMENT_VERSION, PREPROCESSING_VERSION
from .local_paths import engine_resource_directory, local_data_directory
from .face_embeddings import (
    get_embedding,
    get_model_fingerprint,
    load_model,
    normalize_embedding,
)


ROOT_DIR = engine_resource_directory(Path(__file__).resolve().parents[1])
EMBEDDINGS_DIR = local_data_directory(ROOT_DIR) / "embeddings"
EMBEDDING_SIZE = 512
# Provisional starting values from the refreshed enrollment comparison:
# observed genuine Tanmai was about 0.75 and impostor Mihir about 0.23.
# Keep these configurable and recalibrate with more genuine/impostor sessions.
DEFAULT_SIMILARITY_THRESHOLD = 0.65
DEFAULT_MINIMUM_MARGIN = 0.10
LIVENESS_POSE_CHANGE_THRESHOLD = 0.12
LIVENESS_POSE_TIMEOUT_SECONDS = 5.0
_THRESHOLD_UNSET = object()
ROW_NORM_TOLERANCE = 1e-3


class RecognitionError(RuntimeError):
    """Raised when the recognition session cannot be started or continued."""


class CameraError(RecognitionError):
    """Raised when the webcam cannot provide frames."""


def _read_exact(stream, length):
    chunks = bytearray()
    while len(chunks) < length:
        chunk = stream.read(length - len(chunks))
        if not chunk:
            return None if not chunks else bytes(chunks)
        chunks.extend(chunk)
    return bytes(chunks)


def iter_camera_frame_stream(stream):
    """Read a length-prefixed metadata/raw-BGRA packet from native camera capture."""
    while True:
        print(json.dumps({"event": "frame_request"}), flush=True)
        header = _read_exact(stream, 4)
        if header is None:
            return
        if len(header) != 4:
            raise CameraError("Camera frame stream ended during a frame header.")

        packet_size = struct.unpack(">I", header)[0]
        if packet_size < 4 or packet_size > 16 * 1024 * 1024:
            raise CameraError("Camera sent an invalid frame size.")

        packet = _read_exact(stream, packet_size)
        if packet is None or len(packet) != packet_size:
            raise CameraError("Camera frame stream ended during a frame.")

        metadata_size = struct.unpack(">I", packet[:4])[0]
        if metadata_size > packet_size - 4:
            raise CameraError("Camera sent invalid face landmark metadata.")
        try:
            metadata = json.loads(packet[4:4 + metadata_size])
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise CameraError("Camera sent unreadable face landmark metadata.") from error

        raw_bgra = packet[4 + metadata_size:]
        try:
            width = int(metadata["width"])
            height = int(metadata["height"])
            bytes_per_row = int(metadata["bytes_per_row"])
        except (KeyError, TypeError, ValueError) as error:
            raise CameraError("Camera sent invalid frame dimensions.") from error
        if (
            width < 1 or width > 3840
            or height < 1 or height > 2160
            or bytes_per_row < width * 4
            or bytes_per_row > width * 4 + 4096
            or len(raw_bgra) != bytes_per_row * height
        ):
            raise CameraError("Camera sent invalid frame dimensions or pixel data.")
        raw_rows = np.frombuffer(raw_bgra, dtype=np.uint8).reshape(height, bytes_per_row)
        bgra = raw_rows[:, :width * 4].reshape(height, width, 4)
        frame = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        raw_faces = metadata.get("faces", [])
        if not isinstance(raw_faces, list):
            raise CameraError("Camera sent invalid face data.")
        faces = []
        for face in raw_faces:
            if not isinstance(face, dict):
                raise CameraError("Camera sent invalid face data.")
            flat_points = face.get("landmarks")
            box = face.get("box")
            try:
                points = np.asarray(flat_points, dtype=np.float32).reshape((5, 2))
                pixel_box = tuple(int(value) for value in box)
                yaw = float(face.get("yaw", 0.0))
                pitch = float(face.get("pitch", 0.0))
                pose_valid = bool(face.get("pose_valid", True))
            except (TypeError, ValueError) as error:
                raise CameraError("Camera sent invalid face landmarks.") from error
            if (
                not np.all(np.isfinite(points))
                or len(pixel_box) != 4
                or not np.isfinite(yaw)
                or not np.isfinite(pitch)
            ):
                raise CameraError("Camera sent invalid face landmarks.")
            faces.append({
                "landmarks": points,
                "box": pixel_box,
                "yaw": yaw,
                "pitch": pitch,
                "pose_valid": pose_valid,
            })
        yield frame, faces


@dataclass(frozen=True)
class RecognitionMatch:
    username: str | None
    similarity: float | None
    margin: float | None
    scores: dict[str, float]
    reason: str


class LivenessVerifier:
    """Require a small, time-bounded head-pose change before accepting a match."""

    def __init__(
        self,
        pose_change_threshold=LIVENESS_POSE_CHANGE_THRESHOLD,
        timeout_seconds=LIVENESS_POSE_TIMEOUT_SECONDS,
    ):
        self.pose_change_threshold = pose_change_threshold
        self.timeout_seconds = timeout_seconds
        self.reset()

    def reset(self):
        self.candidate_username = None
        self.initial_pose = None
        self.started_at = None
        self.verified_username = None

    def observe(self, username, face, now=None):
        now = time.monotonic() if now is None else now
        if (
            not username
            or not face
            or not face.get("pose_valid", False)
        ):
            self.reset()
            return False

        if self.verified_username == username:
            return True

        yaw = float(face["yaw"])
        pitch = float(face["pitch"])
        if (
            self.candidate_username != username
            or self.started_at is None
            or now - self.started_at > self.timeout_seconds
        ):
            self.candidate_username = username
            self.initial_pose = (yaw, pitch)
            self.started_at = now
            return False

        initial_yaw, initial_pitch = self.initial_pose
        if (
            abs(yaw - initial_yaw) >= self.pose_change_threshold
            or abs(pitch - initial_pitch) >= self.pose_change_threshold
        ):
            self.verified_username = username
            return True
        return False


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


def load_registered_embeddings(embeddings_dir=EMBEDDINGS_DIR, display_names=None):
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
        if metadata.get("enabled", True) is not True:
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
        if display_names is not None:
            display_name = metadata.get("display_name")
            display_names[username] = display_name if isinstance(display_name, str) else username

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


def _environment_bool(name, explicit_value, default_value=False):
    if explicit_value is not None:
        return bool(explicit_value)
    raw_value = os.getenv(name)
    if raw_value is None:
        return default_value
    value = raw_value.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"", "0", "false", "no", "off"}:
        return False
    raise RecognitionError(f"{name} must be set to 1/0, true/false, yes/no, or on/off.")


class FaceRecognition:
    """Run ArcFace recognition on native Vision face observations."""

    def __init__(
        self,
        embeddings_dir=EMBEDDINGS_DIR,
        similarity_threshold=_THRESHOLD_UNSET,
        minimum_margin=_THRESHOLD_UNSET,
        max_faces=5,
        top_k=3,
        diagnostic_mode=None,
        diagnostic_subject=None,
        diagnostic_interval_seconds=1.0,
        status_callback=None,
    ):
        self._engine_started_at = time.perf_counter()
        if not isinstance(max_faces, int) or max_faces < 1:
            raise ValueError("max_faces must be a positive integer.")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        self.status_callback = status_callback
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
        self.liveness_detection = _environment_bool(
            "MAC_ME_LIVENESS_DETECTION",
            None,
            default_value=True,
        )
        self.liveness_verifier = LivenessVerifier()
        if self.similarity_threshold is not None and not -1 <= self.similarity_threshold <= 1:
            raise RecognitionError("Similarity threshold must be between -1 and 1.")
        if self.minimum_margin is not None and not 0 <= self.minimum_margin <= 2:
            raise RecognitionError("Minimum margin must be between 0 and 2.")

        embedding_validation_started = time.perf_counter()
        self.registered_display_names = {}
        self.registered_users = load_registered_embeddings(
            embeddings_dir,
            display_names=self.registered_display_names,
        )
        self._log_startup_timing("Registered embedding validation", embedding_validation_started)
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

        self._models_initialized = False
        self._closed = False

    def initialize_models(self):
        """Load ArcFace once; face detection and landmarks come from Vision."""
        if self._models_initialized:
            return

        arcface_started = time.perf_counter()
        try:
            load_model()
        except Exception as error:
            raise RecognitionError(f"Could not initialize ArcFace: {error}") from error
        self._log_startup_timing("ArcFace initialization", arcface_started)

        self._models_initialized = True
        self._log_startup_timing("Total engine startup", self._engine_started_at)

    @staticmethod
    def _log_startup_timing(stage, started):
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(f"[Startup] {stage}: {elapsed_ms:.1f} ms", file=sys.stderr, flush=True)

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

    def recognize_frame(self, frame, vision_faces):
        """Recognize every face in an unmirrored BGR frame."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR image with three channels.")

        recognitions = []
        for face_index, face in enumerate(vision_faces):
            landmarks = face.get("landmarks")
            box = face.get("box")
            try:
                embedding = get_embedding(frame, source_points=landmarks)
                match = self.classify_embedding(embedding)
                ranked = sorted(
                    match.scores.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
                recognition = {
                    "box": box,
                    "yaw": face.get("yaw", 0.0),
                    "pitch": face.get("pitch", 0.0),
                    "pose_valid": face.get("pose_valid", False),
                    "username": match.username,
                    "display_name": (
                        self.registered_display_names.get(match.username, match.username)
                        if match.username else None
                    ),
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
                    "display_name": None,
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

    def run(self, frame_stream=None):
        verified_username = None
        try:
            self.initialize_models()
            if self.status_callback:
                self.status_callback("ready")

            if frame_stream is None:
                raise CameraError("Camera frames must be supplied by the macOS AVFoundation camera service.")
            frames = iter_camera_frame_stream(frame_stream)

            if self.status_callback:
                self.status_callback("recognizing")
            processed_frames = 0
            cpu_started = time.process_time()
            for frame, vision_faces in frames:
                liveness_pending = False
                started = time.perf_counter()
                recognitions = self.recognize_frame(frame, vision_faces)
                elapsed_ms = (time.perf_counter() - started) * 1000
                processed_frames += 1
                print(
                    json.dumps({
                        "event": "frame_processed",
                        "faces": len(recognitions),
                        "recognition_ms": round(elapsed_ms, 1),
                    }),
                    flush=True,
                )
                if processed_frames % 30 == 0:
                    usage = resource.getrusage(resource.RUSAGE_SELF)
                    cpu_seconds = time.process_time() - cpu_started
                    max_rss = usage.ru_maxrss
                    if sys.platform != "darwin":
                        max_rss *= 1024
                    print(
                        f"[Performance] Python CPU (last 30 frames): {cpu_seconds:.2f} s, "
                        f"peak memory: {max_rss / (1024 * 1024):.1f} MB",
                        file=sys.stderr,
                        flush=True,
                    )
                    cpu_started = time.process_time()
                current_verified_username = next(
                    (
                        result["username"]
                        for result in recognitions
                        if result.get("username")
                    ),
                    None,
                )
                if self.liveness_detection:
                    if len(recognitions) == 1 and current_verified_username:
                        live = self.liveness_verifier.observe(
                            current_verified_username,
                            recognitions[0],
                        )
                        liveness_pending = not live
                        if not live:
                            current_verified_username = None
                    else:
                        self.liveness_verifier.reset()
                # One compact status sample per frame supports the Swift
                # consecutive face-match check. No frame pixels or password
                # data enter this event.
                print(json.dumps({
                    "event": "recognition_sample",
                    "username": current_verified_username,
                    "display_name": (
                        recognitions[0].get("display_name")
                        if len(recognitions) == 1 and current_verified_username else None
                    ),
                    "face_count": len(recognitions),
                    "liveness_pending": liveness_pending,
                }), flush=True)
                if current_verified_username != verified_username:
                    verified_username = current_verified_username
                    print(
                        json.dumps(
                            {
                                "event": "recognition_status",
                                "username": verified_username,
                            }
                        ),
                        flush=True,
                    )
        finally:
            self.close()

    def close(self):
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
