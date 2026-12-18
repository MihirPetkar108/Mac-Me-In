"""Guided registration from AVFoundation frames and Apple Vision landmarks."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import cv2
import numpy as np

from .embedding_config import ALIGNMENT_VERSION, PREPROCESSING_VERSION
from .face_embeddings import (
    align_face,
    get_embedding,
    get_model_fingerprint,
    load_model,
)
from .local_paths import engine_resource_directory, local_data_directory
from .face_recognition import CameraError, iter_camera_frame_stream


ROOT_DIR = engine_resource_directory(Path(__file__).resolve().parents[1])
DATA_DIR = local_data_directory(ROOT_DIR)
REGISTERED_FACES_DIR = DATA_DIR / "registered_faces"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
VISION_ALIGNED_MARKER = ".vision_aligned_arcface_112_v1"
POSES = (
    ("Straight", 0.0, 0.0),
    # Vision's unmirrored camera yaw is opposite the user's mirrored selfie
    # direction: positive yaw is a physical turn to the user's left.
    ("Left", 0.40, 0.0),
    ("Top left", 0.40, -0.35),
    ("Up", 0.0, -0.35),
    ("Top right", -0.40, -0.35),
    ("Right", -0.40, 0.0),
    ("Bottom right", -0.40, 0.30),
    ("Down", 0.0, 0.30),
    ("Bottom left", 0.40, 0.30),
)
IMAGES_PER_POSE = 3
NEUTRAL_READINGS_REQUIRED = 30
HOLD_SECONDS = 0.5
CAPTURE_INTERVAL = 0.5
YAW_NEUTRAL_TOLERANCE = 0.14
YAW_TARGET_TOLERANCE = 0.12
# Keep the former screen-level downward range inside neutral; actual down and
# diagonal poses now require a clearly distinct pitch from that baseline.
PITCH_NEUTRAL_TOLERANCE = 0.18
PITCH_UP_TARGET_TOLERANCE = 0.10
PITCH_DOWN_TARGET_TOLERANCE = 0.12
POSE_LABELS = {
    "Straight": "Look straight ahead",
    "Left": "Look left",
    "Right": "Look right",
    "Up": "Look up",
    "Down": "Look down",
    "Top left": "Look up and left",
    "Top right": "Look up and right",
    "Bottom left": "Look down and left",
    "Bottom right": "Look down and right",
}


def _emit(phase, **fields):
    print(json.dumps({"event": "registration_status", "phase": phase, **fields}), flush=True)


def _aligned_frame(frame, points):
    aligned = align_face(frame, source_points=points)
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 18:
        raise ValueError("Hold still so the camera can capture a sharp image.")
    return aligned


def evaluate_pose(yaw, pitch, neutral_yaw, neutral_pitch, target_yaw, target_pitch):
    """Compare filtered Vision angles with the original guided pose targets."""
    # On the front-facing camera Vision's yaw sign is opposite the physical
    # left/right turn labels used by the guided setup.
    relative_yaw = _angle_delta(float(yaw), float(neutral_yaw))
    relative_pitch = _angle_delta(float(pitch), float(neutral_pitch))
    yaw_ok = (
        abs(relative_yaw) <= YAW_NEUTRAL_TOLERANCE
        if target_yaw == 0
        else abs(relative_yaw - target_yaw) <= YAW_TARGET_TOLERANCE
    )
    pitch_target_tolerance = (
        PITCH_UP_TARGET_TOLERANCE
        if target_pitch < 0
        else PITCH_DOWN_TARGET_TOLERANCE
    )
    pitch_ok = (
        abs(relative_pitch) <= PITCH_NEUTRAL_TOLERANCE
        if target_pitch == 0
        else abs(relative_pitch - target_pitch) <= pitch_target_tolerance
    )
    if yaw_ok and pitch_ok:
        return True, "Hold position"

    adjustments = []
    yaw_error = _angle_delta(float(target_yaw), relative_yaw)
    if target_yaw and abs(yaw_error) > YAW_TARGET_TOLERANCE:
        # Match the mirrored selfie preview: positive Vision yaw asks for left.
        # Base the cue on the remaining error, not the target sign.
        direction = "left" if yaw_error > 0 else "right"
        adjustments.append(f"turn your head slightly {direction}")
    elif not target_yaw and abs(relative_yaw) > YAW_NEUTRAL_TOLERANCE:
        adjustments.append("face the camera more directly")
    pitch_error = _angle_delta(float(target_pitch), relative_pitch)
    if target_pitch and abs(pitch_error) > pitch_target_tolerance:
        direction = "down" if pitch_error > 0 else "up"
        adjustments.append(f"tilt your chin slightly {direction}")
    elif not target_pitch and abs(relative_pitch) > PITCH_NEUTRAL_TOLERANCE:
        adjustments.append("level your head")
    return False, " and ".join(adjustments).capitalize() or "Adjust your head position"


def _smooth_angle(previous, current, alpha=0.30):
    if previous is None:
        return current
    delta = (current - previous + np.pi) % (2 * np.pi) - np.pi
    return (previous + alpha * delta + np.pi) % (2 * np.pi) - np.pi


def _angle_delta(current, reference):
    return (current - reference + np.pi) % (2 * np.pi) - np.pi


def _robust_angle_center(samples, column):
    """Use a median neutral estimate so brief pose jitter cannot skew setup."""
    values = np.asarray([sample[column] for sample in samples], dtype=np.float64)
    anchor = float(values[0])
    unwrapped = anchor + np.asarray([_angle_delta(float(value), anchor) for value in values])
    center = float(np.median(unwrapped))
    return _angle_delta(center, 0.0)


def run_vision_registration(username, frame_stream, replace_existing=False, display_name=None):
    username = username.strip()
    display_name = username if display_name is None else display_name.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,32}", username):
        raise ValueError("Profile ID must contain 3-32 letters, numbers, _ or -.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,32}", display_name):
        raise ValueError("Name must contain 3-32 letters, numbers, _ or -.")

    user_dir = REGISTERED_FACES_DIR / username
    embedding_path = EMBEDDINGS_DIR / f"{username}.npy"
    metadata_path = EMBEDDINGS_DIR / f"{username}.json"
    previous_metadata = None
    previous_embedding = None
    if replace_existing:
        try:
            previous_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            previous_embedding = embedding_path.read_bytes()
        except (OSError, json.JSONDecodeError) as error:
            raise FileNotFoundError(f"Cannot recapture {username}: its existing profile is incomplete.") from error
        if (
            not isinstance(previous_metadata, dict)
            or previous_metadata.get("username") != username
            or previous_metadata.get("status") != "complete"
            or previous_metadata.get("embedding_file") != embedding_path.name
        ):
            raise FileNotFoundError(f"Cannot recapture {username}: its existing profile is invalid.")
    else:
        if user_dir.exists() and any(user_dir.iterdir()):
            raise FileExistsError(f"User {username} is already registered.")
        if metadata_path.exists() or embedding_path.exists():
            raise FileExistsError(f"An embedding profile for {username} already exists.")
        completed_profiles = 0
        if EMBEDDINGS_DIR.is_dir():
            for existing_manifest in EMBEDDINGS_DIR.glob("*.json"):
                try:
                    existing_metadata = json.loads(existing_manifest.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(existing_metadata, dict) and existing_metadata.get("status") == "complete":
                    completed_profiles += 1
        if completed_profiles >= 3:
            raise ValueError("Up to three face identities can be registered.")

    user_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(DATA_DIR, 0o700)
    os.chmod(REGISTERED_FACES_DIR, 0o700)
    os.chmod(user_dir, 0o700)
    os.chmod(EMBEDDINGS_DIR, 0o700)

    started = time.perf_counter()
    arcface_started = time.perf_counter()
    load_model()
    print(
        f"[Startup] ArcFace registration initialization: "
        f"{(time.perf_counter() - arcface_started) * 1000:.1f} ms",
        file=sys.stderr,
        flush=True,
    )
    model_fingerprint = get_model_fingerprint()
    _emit("engine_loading", prompt="Loading the local ArcFace model")
    _emit("camera_ready", prompt="Look straight at the camera")

    frames = iter(iter_camera_frame_stream(frame_stream))
    neutral_samples = []
    filtered_yaw = None
    filtered_pitch = None
    stable_since = None
    pose_index = 0
    pose_samples = 0
    captured = []
    last_capture_at = 0.0
    last_prompt = None
    last_guidance_at = 0.0

    try:
        while True:
            try:
                frame, faces = next(frames)
            except StopIteration:
                raise CameraError("Camera stream ended before registration completed.")

            if len(faces) != 1:
                stable_since = None
                filtered_yaw = None
                filtered_pitch = None
                if len(faces) > 1:
                    prompt = "Only one face should be visible"
                else:
                    prompt = "Move into the camera view"
                if prompt != last_prompt:
                    target_name = POSES[pose_index][0]
                    _emit(
                        "guidance", prompt=prompt, pose_index=pose_index,
                        pose=target_name, target_text=POSE_LABELS[target_name],
                        count=pose_samples, face_visible=False, aligned=False,
                    )
                    last_prompt = prompt
                continue

            face = faces[0]
            points = face["landmarks"]
            if not face.get("pose_valid", True):
                stable_since = None
                prompt = "Hold still while I find your face position"
                if prompt != last_prompt:
                    target_name = POSES[pose_index][0]
                    _emit(
                        "guidance", prompt=prompt, pose_index=pose_index,
                        pose=target_name, target_text=POSE_LABELS[target_name],
                        count=pose_samples, face_visible=False, aligned=False,
                    )
                    last_prompt = prompt
                continue
            raw_yaw = float(face["yaw"])
            raw_pitch = float(face["pitch"])
            filtered_yaw = _smooth_angle(filtered_yaw, raw_yaw)
            filtered_pitch = _smooth_angle(filtered_pitch, raw_pitch)

            if len(neutral_samples) < NEUTRAL_READINGS_REQUIRED:
                neutral_samples.append((filtered_yaw, filtered_pitch))
                prompt = (
                    "Calibrating your natural position "
                    f"({len(neutral_samples)}/{NEUTRAL_READINGS_REQUIRED})"
                )
                if prompt != last_prompt:
                    _emit(
                        "calibrating", prompt=prompt, count=len(neutral_samples),
                        pose_index=0, pose="Straight",
                        target_text=POSE_LABELS["Straight"],
                        head_yaw=0.0, head_pitch=0.0,
                        face_visible=True, aligned=False,
                    )
                    last_prompt = prompt
                continue

            neutral_yaw = _robust_angle_center(neutral_samples, 0)
            neutral_pitch = _robust_angle_center(neutral_samples, 1)
            target_name, target_yaw, target_pitch = POSES[pose_index]
            matched, prompt = evaluate_pose(
                filtered_yaw, filtered_pitch,
                neutral_yaw, neutral_pitch, target_yaw, target_pitch,
            )
            relative_yaw = _angle_delta(filtered_yaw, neutral_yaw)
            relative_pitch = _angle_delta(filtered_pitch, neutral_pitch)
            target_text = POSE_LABELS[target_name]
            now = time.monotonic()

            if matched:
                if stable_since is None:
                    stable_since = now
                held = now - stable_since
                if held < HOLD_SECONDS:
                    prompt = f"Hold position: {HOLD_SECONDS - held:.1f}s"
                else:
                    prompt = "Hold position"
            else:
                stable_since = None
                held = 0.0

            if now - last_guidance_at >= 0.05 or prompt != last_prompt:
                _emit(
                    "guidance", prompt=prompt, pose_index=pose_index,
                    pose=target_name, target_text=target_text,
                    count=pose_samples,
                    head_yaw=float(relative_yaw),
                    head_pitch=float(relative_pitch),
                    face_visible=True,
                    aligned=matched,
                )
                last_guidance_at = now
                last_prompt = prompt
            if not matched:
                continue

            if held < HOLD_SECONDS:
                continue
            if now - last_capture_at < CAPTURE_INTERVAL:
                continue

            try:
                aligned = _aligned_frame(frame, points)
            except ValueError as error:
                _emit(
                    "guidance", prompt=str(error), pose_index=pose_index,
                    pose=target_name, target_text=target_text,
                    count=pose_samples,
                    head_yaw=float(relative_yaw),
                    head_pitch=float(relative_pitch),
                    face_visible=True,
                    aligned=True,
                )
                continue

            filename = f"{pose_index + 1:02d}_{target_name.lower().replace(' ', '_')}_{pose_samples + 1:02d}.png"
            image_path = user_dir / filename
            if not cv2.imwrite(str(image_path), aligned):
                raise OSError(f"Could not save local capture {filename}.")
            os.chmod(image_path, 0o600)
            embedding = np.asarray(get_embedding(aligned), dtype=np.float32)
            if embedding.shape != (512,) or not np.all(np.isfinite(embedding)):
                raise ValueError("ArcFace returned an invalid face embedding.")
            captured.append(embedding)
            pose_samples += 1
            last_capture_at = now
            last_prompt = None
            _emit(
                "pose_progress",
                pose_index=pose_index,
                pose=target_name,
                count=pose_samples,
                total=IMAGES_PER_POSE,
                prompt=f"Captured {pose_samples} of {IMAGES_PER_POSE}",
                target_text=target_text,
                head_yaw=float(relative_yaw),
                head_pitch=float(relative_pitch),
                aligned=True,
            )
            if pose_samples == IMAGES_PER_POSE:
                pose_index += 1
                pose_samples = 0
                stable_since = None
                if pose_index < len(POSES):
                    next_name = POSES[pose_index][0]
                    _emit(
                        "pose_started",
                        pose_index=pose_index,
                        pose=next_name,
                        target_text=POSE_LABELS[next_name],
                        prompt=f"Now {POSE_LABELS[next_name].lower()}",
                    )
                else:
                    break

    except BaseException:
        for path in user_dir.glob("*.png"):
            path.unlink(missing_ok=True)
        raise

    marker_path = user_dir / VISION_ALIGNED_MARKER
    temporary_embedding = embedding_path.with_suffix(".npy.tmp")
    temporary_manifest = metadata_path.with_suffix(".json.tmp")
    try:
        matrix = np.asarray(captured, dtype=np.float32).reshape(-1, 512)
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        with temporary_embedding.open("wb") as embedding_file:
            np.save(embedding_file, matrix)
        os.chmod(temporary_embedding, 0o600)
        os.replace(temporary_embedding, embedding_path)
        os.chmod(embedding_path, 0o600)
        marker_path.write_text(ALIGNMENT_VERSION, encoding="utf-8")
        os.chmod(marker_path, 0o600)

        # The durable 512D embeddings are now written locally. Remove captured
        # source photos before publishing the completed enrollment manifest.
        source_images = [
            path for path in user_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]
        for image_path in source_images:
            image_path.unlink()

        metadata = {
            "username": username,
            "display_name": display_name,
            "status": "complete",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_images": len(captured),
            "successful_embeddings": len(captured),
            "failed_images": [],
            "processed_images": [],
            "source_images_retained": False,
            "embedding_dimensions": 512,
            "alignment_version": ALIGNMENT_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "arcface_model_sha256": model_fingerprint,
            "source_crop_orientation": "unmirrored",
            "registration_pipeline": "AVFoundation+AppleVision",
            "embedding_file": embedding_path.name,
            "enabled": previous_metadata.get("enabled", True) if previous_metadata else True,
            "output_error": None,
        }
        temporary_manifest.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        os.chmod(temporary_manifest, 0o600)
        os.replace(temporary_manifest, metadata_path)
        os.chmod(metadata_path, 0o600)
        shutil.rmtree(user_dir)
    except Exception:
        if previous_embedding is not None and previous_metadata is not None:
            embedding_path.write_bytes(previous_embedding)
            metadata_path.write_text(json.dumps(previous_metadata, indent=2), encoding="utf-8")
            os.chmod(embedding_path, 0o600)
            os.chmod(metadata_path, 0o600)
        else:
            embedding_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            marker_path.unlink(missing_ok=True)
        temporary_embedding.unlink(missing_ok=True)
        temporary_manifest.unlink(missing_ok=True)
        if user_dir.is_dir():
            for image_path in user_dir.iterdir():
                if image_path.is_file() and image_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    image_path.unlink(missing_ok=True)
        raise

    _emit(
        "complete",
        prompt="Your local face profile is ready",
        milliseconds=round((time.perf_counter() - started) * 1000, 1),
    )
    return 0
