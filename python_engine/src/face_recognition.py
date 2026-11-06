"""Real-time face recognition using the project's MediaPipe and ArcFace models."""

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
LANDMARKER_MODEL_PATH = ROOT_DIR / "models" / "face_landmarker.task"
EMBEDDING_SIZE = 512
# Provisional starting values from the refreshed enrollment comparison:
# observed genuine Tanmai was about 0.75 and impostor Mihir about 0.23.
# Keep these configurable and recalibrate with more genuine/impostor sessions.
DEFAULT_SIMILARITY_THRESHOLD = 0.65
DEFAULT_MINIMUM_MARGIN = 0.10
_THRESHOLD_UNSET = object()
ROW_NORM_TOLERANCE = 1e-3
BLINK_OPEN_THRESHOLD = 0.25
BLINK_CLOSED_THRESHOLD = 0.60
BLINK_MIN_CLOSED_SECONDS = 0.05
BLINK_MAX_CLOSED_SECONDS = 0.70
BLINKS_REQUIRED_FOR_LIVENESS = 1
LIVENESS_LEASE_SECONDS = 10.0
LIVENESS_TRACK_TIMEOUT_SECONDS = 2.0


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
    """Read a length-prefixed metadata/JPEG packet from the native camera."""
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
            except (TypeError, ValueError) as error:
                raise CameraError("Camera sent invalid face landmarks.") from error
            if not np.all(np.isfinite(points)) or len(pixel_box) != 4:
                raise CameraError("Camera sent invalid face landmarks.")
            faces.append({"landmarks": points, "box": pixel_box})
        yield frame, faces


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
    from .mediapipe_runtime import mp

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(LANDMARKER_MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=max_faces,
        min_face_detection_confidence=0.6,
        min_face_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        output_face_blendshapes=False,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


class PassiveLivenessGate:
    """Require one plausible, synchronized blink before accepting a face."""

    def __init__(self, lease_seconds=LIVENESS_LEASE_SECONDS):
        self.lease_seconds = float(lease_seconds)
        self.eye_state = "unknown"
        self.closed_at = None
        self.blink_count = 0
        self.live_until = 0.0

    @property
    def prompt(self):
        return "Liveness passed" if self.live_until > 0 else "Blink once to verify"

    def update(self, blendshape_scores, now=None):
        """Pass briefly after one bilateral blink with plausible timing."""
        now = time.monotonic() if now is None else float(now)
        if now < self.live_until:
            return True

        left = blendshape_scores.get("eyeBlinkLeft")
        right = blendshape_scores.get("eyeBlinkRight")
        if left is None or right is None:
            return False

        eyes_open = left <= BLINK_OPEN_THRESHOLD and right <= BLINK_OPEN_THRESHOLD
        eyes_closed = left >= BLINK_CLOSED_THRESHOLD and right >= BLINK_CLOSED_THRESHOLD

        if eyes_open:
            if self.eye_state == "closed" and self.closed_at is not None:
                closed_duration = now - self.closed_at
                if BLINK_MIN_CLOSED_SECONDS <= closed_duration <= BLINK_MAX_CLOSED_SECONDS:
                    self.blink_count += 1
                    if self.blink_count >= BLINKS_REQUIRED_FOR_LIVENESS:
                        self.live_until = now + self.lease_seconds
                        return True
            self.eye_state = "open"
            self.closed_at = None
        elif eyes_closed and self.eye_state == "open":
            self.eye_state = "closed"
            self.closed_at = now
        elif self.eye_state == "closed" and self.closed_at is not None:
            if now - self.closed_at > BLINK_MAX_CLOSED_SECONDS:
                self.eye_state = "unknown"
                self.closed_at = None
        return False


def _blendshape_scores(categories):
    """Return the MediaPipe category scores needed by the liveness gate."""
    return {
        category.category_name: float(category.score)
        for category in (categories or ())
        if category.category_name in {"eyeBlinkLeft", "eyeBlinkRight"}
    }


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
        status_callback=None,
    ):
        self._engine_started_at = time.perf_counter()
        if not isinstance(max_faces, int) or max_faces < 1:
            raise ValueError("max_faces must be a positive integer.")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        self.camera_index = camera_index
        self.status_callback = status_callback
        self.compare_detectors = os.getenv("MAC_ME_BENCHMARK_DETECTORS") == "1"
        self.benchmark_condition = os.getenv("MAC_ME_BENCHMARK_CONDITION", "unspecified")
        self.benchmark_expected_user = os.getenv("MAC_ME_BENCHMARK_EXPECTED_USER")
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

        embedding_validation_started = time.perf_counter()
        self.registered_users = load_registered_embeddings(embeddings_dir)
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

        self.landmarker = landmarker
        self._owns_landmarker = landmarker is None
        self._models_initialized = False
        self.last_timestamp_ms = -1
        self._closed = False
        self._liveness_tracks = {}
        self._next_liveness_track_id = 0

    def initialize_models(self, native_vision=False):
        """Load ArcFace and the selected detector once before frame processing."""
        if self._models_initialized:
            return

        arcface_started = time.perf_counter()
        try:
            load_model()
        except Exception as error:
            raise RecognitionError(f"Could not initialize ArcFace: {error}") from error
        self._log_startup_timing("ArcFace initialization", arcface_started)

        if (not native_vision or self.compare_detectors) and self.landmarker is None:
            mediapipe_started = time.perf_counter()
            try:
                self.landmarker = create_landmarker(self.max_faces)
            except Exception as error:
                raise RecognitionError(f"Could not initialize MediaPipe: {error}") from error
            self._owns_landmarker = True
            self._log_startup_timing("MediaPipe initialization", mediapipe_started)
        self._models_initialized = True
        self._log_startup_timing("Total engine startup", self._engine_started_at)

    @staticmethod
    def _log_startup_timing(stage, started):
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(f"[Startup] {stage}: {elapsed_ms:.1f} ms", file=sys.stderr, flush=True)

    def _liveness_for_face(self, box, frame_shape, categories, now, used_tracks):
        """Associate a face with its own passive liveness history."""
        if not hasattr(self, "_liveness_tracks"):
            self._liveness_tracks = {}
            self._next_liveness_track_id = 0

        expired = [
            track_id
            for track_id, track in self._liveness_tracks.items()
            if now - track["last_seen"] > LIVENESS_TRACK_TIMEOUT_SECONDS
        ]
        for track_id in expired:
            del self._liveness_tracks[track_id]

        if box is None:
            return False, "Keep your face visible and blink to verify", None

        height, width = frame_shape[:2]
        center = (
            ((box[0] + box[2]) * 0.5) / max(width, 1),
            ((box[1] + box[3]) * 0.5) / max(height, 1),
        )
        candidates = []
        for track_id, track in self._liveness_tracks.items():
            if track_id in used_tracks:
                continue
            dx = center[0] - track["center"][0]
            dy = center[1] - track["center"][1]
            distance = (dx * dx + dy * dy) ** 0.5
            if distance <= 0.18:
                candidates.append((distance, track_id))

        if candidates:
            _, track_id = min(candidates)
            track = self._liveness_tracks[track_id]
            track["center"] = center
        else:
            track_id = self._next_liveness_track_id
            self._next_liveness_track_id += 1
            track = {
                "center": center,
                "last_seen": now,
                "gate": PassiveLivenessGate(),
            }
            self._liveness_tracks[track_id] = track

        used_tracks.add(track_id)
        track["last_seen"] = now
        gate = track["gate"]
        passed = gate.update(
            _blendshape_scores(categories),
            now=now,
        )
        return passed, gate.prompt, track_id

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

    def recognize_frame(self, frame, timestamp_ms=None, vision_faces=None):
        """Recognize every face in an unmirrored BGR frame."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR image with three channels.")

        if vision_faces is None:
            if self.landmarker is None:
                raise RecognitionError("MediaPipe fallback detector is not initialized.")
            if timestamp_ms is None:
                timestamp_ms = time.monotonic_ns() // 1_000_000
            timestamp_ms = max(int(timestamp_ms), self.last_timestamp_ms + 1)
            self.last_timestamp_ms = timestamp_ms

            from .mediapipe_runtime import mp

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            try:
                result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
            except Exception as error:
                raise RecognitionError(f"MediaPipe face detection failed: {error}") from error
            faces = [
                {
                    "landmarks": landmarks,
                    "box": face_box_from_landmarks(landmarks, frame.shape),
                }
                for landmarks in result.face_landmarks
            ]
        else:
            faces = vision_faces

        recognitions = []
        for face_index, face in enumerate(faces):
            landmarks = face.get("landmarks")
            box = face.get("box")
            try:
                if vision_faces is None:
                    embedding = get_embedding(frame, landmarks)
                else:
                    embedding = get_embedding(frame, source_points=landmarks)
                # Authentication currently uses face similarity only; no blink
                # or head-motion liveness gate is applied to the match.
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

    def compare_vision_with_mediapipe(self, frame, vision_faces):
        """Compare both landmark paths on this same frame without changing auth."""
        if self.landmarker is None:
            return
        timestamp_ms = max(time.monotonic_ns() // 1_000_000, self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms
        from .mediapipe_runtime import mp

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_started = time.perf_counter()
        try:
            mp_result = self.landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame),
                timestamp_ms,
            )
        except Exception as error:
            print(f"[Benchmark] MediaPipe comparison failed: {error}", file=sys.stderr, flush=True)
            return
        mediapipe_detection_ms = (time.perf_counter() - mp_started) * 1000

        mp_faces = [
            {
                "landmarks": points,
                "box": face_box_from_landmarks(points, frame.shape),
            }
            for points in mp_result.face_landmarks
        ]
        matches = []
        arcface_comparison_started = time.perf_counter()
        for vision_face in vision_faces:
            vision_box = vision_face["box"]
            vision_center = ((vision_box[0] + vision_box[2]) / 2, (vision_box[1] + vision_box[3]) / 2)
            candidates = []
            for mp_face in mp_faces:
                mp_box = mp_face["box"]
                if mp_box is None:
                    continue
                mp_center = ((mp_box[0] + mp_box[2]) / 2, (mp_box[1] + mp_box[3]) / 2)
                distance = ((vision_center[0] - mp_center[0]) ** 2 + (vision_center[1] - mp_center[1]) ** 2) ** 0.5
                candidates.append((distance, mp_face))
            if not candidates:
                continue
            distance, mp_face = min(candidates, key=lambda item: item[0])
            if distance > max(frame.shape[:2]) * 0.20:
                continue

            try:
                vision_embedding = get_embedding(frame, source_points=vision_face["landmarks"])
                mp_embedding = get_embedding(frame, mp_face["landmarks"])
                vision_match = self.classify_embedding(vision_embedding)
                mp_match = self.classify_embedding(mp_embedding)
            except Exception as error:
                print(f"[Benchmark] Embedding comparison failed: {error}", file=sys.stderr, flush=True)
                continue

            expected = self.benchmark_expected_user
            matches.append({
                "embedding_cosine": round(float(np.dot(vision_embedding, mp_embedding)), 5),
                "decision_agrees": vision_match.username == mp_match.username,
                "vision_correct": None if expected is None else vision_match.username == expected,
                "mediapipe_correct": None if expected is None else mp_match.username == expected,
            })

        print(json.dumps({
            "event": "detector_comparison",
            "condition": self.benchmark_condition,
            "vision_face_count": len(vision_faces),
            "mediapipe_face_count": len(mp_faces),
            "mediapipe_detection_ms": round(mediapipe_detection_ms, 1),
            "arcface_comparison_ms": round(
                (time.perf_counter() - arcface_comparison_started) * 1000, 1
            ),
            "matches": matches,
        }), flush=True)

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
            similarity = recognition["similarity"]
            username = recognition["username"] or "Unknown"
            label = (
                username
                if similarity is None
                else f"{username} ({similarity:.2f})"
            )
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

    def run(self, frame_stream=None, native_vision=False):
        camera = None
        verified_username = None
        try:
            self.initialize_models(native_vision=native_vision)
            if self.status_callback:
                self.status_callback("ready")

            if frame_stream is None:
                camera = cv2.VideoCapture(self.camera_index)
                if not camera.isOpened():
                    raise CameraError(f"Cannot access camera {self.camera_index}.")

                def frames_from_development_camera():
                    while True:
                        ok, frame = camera.read()
                        if not ok or frame is None:
                            raise CameraError("Camera stopped returning frames.")
                        yield frame, None

                frames = frames_from_development_camera()
            else:
                frames = iter_camera_frame_stream(frame_stream)

            if self.status_callback:
                self.status_callback("recognizing")
            processed_frames = 0
            cpu_started = time.process_time()
            for frame, vision_faces in frames:
                started = time.perf_counter()
                recognitions = self.recognize_frame(
                    frame,
                    vision_faces=vision_faces if native_vision else None,
                )
                if native_vision and self.compare_detectors:
                    self.compare_vision_with_mediapipe(frame, vision_faces or [])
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
            if camera is not None:
                camera.release()
            self.close()

    def close(self):
        if not self._closed and self._owns_landmarker and self.landmarker is not None:
            self.landmarker.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
