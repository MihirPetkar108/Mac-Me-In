import json
from pathlib import Path
import struct
import tempfile
import unittest
import warnings
from unittest.mock import patch

import cv2
import numpy as np

try:
    from python_engine.src.embedding_config import ALIGNMENT_VERSION, PREPROCESSING_VERSION
    from python_engine.src.face_embeddings import align_face
    from python_engine.src.face_recognition import (
        FaceRecognition,
        LivenessVerifier,
        aggregate_similarity,
        iter_camera_frame_stream,
        load_registered_embeddings,
        validate_embedding_matrix,
    )
    from python_engine.src.vision_registration import POSES, evaluate_pose, run_vision_registration
    import python_engine.src.vision_registration as registration_module
    import python_engine.src.face_recognition as recognition_module
except ModuleNotFoundError:
    from src.embedding_config import ALIGNMENT_VERSION, PREPROCESSING_VERSION
    from src.face_embeddings import align_face
    from src.face_recognition import (
        FaceRecognition,
        LivenessVerifier,
        aggregate_similarity,
        iter_camera_frame_stream,
        load_registered_embeddings,
        validate_embedding_matrix,
    )
    from src.vision_registration import POSES, evaluate_pose, run_vision_registration
    import src.vision_registration as registration_module
    import src.face_recognition as recognition_module


def _manifest(username, count, **overrides):
    result = {
        "username": username,
        "status": "complete",
        "alignment_version": ALIGNMENT_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "arcface_model_sha256": "test-model-sha256",
        "embedding_dimensions": 512,
        "successful_embeddings": count,
        "embedding_file": f"{username}.npy",
    }
    result.update(overrides)
    return result


class EmbeddingTests(unittest.TestCase):
    def test_validates_shape_finite_values_and_unit_norm(self):
        vector = np.eye(1, 512, dtype=np.float32)[0]
        self.assertEqual(validate_embedding_matrix(vector[None]).shape, (1, 512))
        with self.assertRaisesRegex(ValueError, "shape"):
            validate_embedding_matrix(vector)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_embedding_matrix(np.full((1, 512), np.nan, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "L2-normalized"):
            validate_embedding_matrix(np.ones((1, 512), dtype=np.float32))

    def test_alignment_uses_five_vision_image_points_and_arcface_size(self):
        points = np.array([
            [135, 120], [185, 120], [160, 150], [140, 180], [180, 180]
        ], dtype=np.float32)
        frame = np.zeros((300, 320, 3), dtype=np.uint8)
        aligned = align_face(frame, source_points=points)
        self.assertEqual(aligned.shape, (112, 112, 3))
        with self.assertRaisesRegex(ValueError, "five finite"):
            align_face(frame, source_points=np.array([[1, 2]], dtype=np.float32))

    def test_manifest_loader_filters_incomplete_and_wrong_norm_profiles(self):
        vector = np.eye(1, 512, dtype=np.float32)[0]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            np.save(root / "Alice.npy", vector[None])
            (root / "Alice.json").write_text(json.dumps(_manifest("Alice", 1)))
            np.save(root / "Bad.npy", np.ones((1, 512), dtype=np.float32))
            (root / "Bad.json").write_text(json.dumps(_manifest("Bad", 1)))
            with warnings.catch_warnings(), patch.object(
                recognition_module, "get_model_fingerprint", return_value="test-model-sha256"
            ):
                warnings.simplefilter("ignore")
                users = load_registered_embeddings(root)
        self.assertEqual(set(users), {"Alice"})

    def test_manifest_loader_ignores_disabled_profiles(self):
        vector = np.eye(1, 512, dtype=np.float32)[0]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            np.save(root / "Alice.npy", vector[None])
            (root / "Alice.json").write_text(json.dumps(_manifest("Alice", 1, enabled=False)))
            with warnings.catch_warnings(), patch.object(
                recognition_module, "get_model_fingerprint", return_value="test-model-sha256"
            ):
                warnings.simplefilter("ignore")
                users = load_registered_embeddings(root)
        self.assertEqual(users, {})

    def test_manifest_loader_keeps_same_display_names_as_distinct_profiles(self):
        vector = np.eye(1, 512, dtype=np.float32)[0]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            display_names = {}
            for profile_id in ("profile-one", "profile-two"):
                np.save(root / f"{profile_id}.npy", vector[None])
                (root / f"{profile_id}.json").write_text(json.dumps(
                    _manifest(profile_id, 1, display_name="Alex")
                ))
            with warnings.catch_warnings(), patch.object(
                recognition_module, "get_model_fingerprint", return_value="test-model-sha256"
            ):
                warnings.simplefilter("ignore")
                users = load_registered_embeddings(root, display_names=display_names)
        self.assertEqual(set(users), {"profile-one", "profile-two"})
        self.assertEqual(display_names, {"profile-one": "Alex", "profile-two": "Alex"})


class NativeVisionPipelineTests(unittest.TestCase):
    def test_liveness_verifier_requires_pose_change_within_timeout(self):
        verifier = LivenessVerifier()
        face = {"yaw": 0.0, "pitch": 0.0, "pose_valid": True}

        self.assertFalse(verifier.observe("Alice", face, now=0.0))
        self.assertFalse(
            verifier.observe(
                "Alice",
                {"yaw": 0.05, "pitch": 0.0, "pose_valid": True},
                now=1.0,
            )
        )
        self.assertTrue(
            verifier.observe(
                "Alice",
                {"yaw": 0.13, "pitch": 0.0, "pose_valid": True},
                now=2.0,
            )
        )
        self.assertTrue(
            verifier.observe(
                "Alice",
                {"yaw": 0.0, "pitch": 0.0, "pose_valid": True},
                now=3.0,
            )
        )

    def test_liveness_verifier_resets_on_identity_change_and_timeout(self):
        verifier = LivenessVerifier()
        face = {"yaw": 0.0, "pitch": 0.0, "pose_valid": True}

        self.assertFalse(verifier.observe("Alice", face, now=0.0))
        self.assertFalse(
            verifier.observe(
                "Alice",
                {"yaw": 0.13, "pitch": 0.0, "pose_valid": True},
                now=6.0,
            )
        )
        self.assertFalse(
            verifier.observe(
                "Bob",
                {"yaw": 0.13, "pitch": 0.0, "pose_valid": True},
                now=7.0,
            )
        )

    def test_registration_removes_capture_folders_and_accepts_duplicate_names(self):
        frame = np.zeros((112, 112, 3), dtype=np.uint8)
        face = {"yaw": 0.0, "pitch": 0.0, "landmarks": np.zeros((5, 2))}

        def write_capture(path, _):
            Path(path).touch()
            return True

        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            registered_faces_dir = data_dir / "registered_faces"
            embeddings_dir = data_dir / "embeddings"
            with patch.multiple(
                registration_module,
                DATA_DIR=data_dir,
                REGISTERED_FACES_DIR=registered_faces_dir,
                EMBEDDINGS_DIR=embeddings_dir,
                POSES=(("Straight", 0.0, 0.0),),
                IMAGES_PER_POSE=1,
                NEUTRAL_READINGS_REQUIRED=1,
                HOLD_SECONDS=0.0,
                CAPTURE_INTERVAL=0.0,
            ), patch.object(
                registration_module,
                "iter_camera_frame_stream",
                side_effect=lambda _: iter(((frame, [face]), (frame, [face]))),
            ), patch.object(registration_module, "load_model"), patch.object(
                registration_module, "get_model_fingerprint", return_value="test-model-sha256"
            ), patch.object(
                registration_module, "_aligned_frame", return_value=frame
            ), patch.object(
                registration_module, "get_embedding", return_value=np.eye(1, 512, dtype=np.float32)[0]
            ), patch.object(registration_module.cv2, "imwrite", side_effect=write_capture):
                for profile_id in ("profile-one", "profile-two"):
                    self.assertEqual(
                        run_vision_registration(profile_id, object(), display_name="Alex"),
                        0,
                    )
                    self.assertFalse((registered_faces_dir / profile_id).exists())
                    manifest = json.loads(
                        (embeddings_dir / f"{profile_id}.json").read_text(encoding="utf-8")
                    )
                    self.assertEqual(manifest["display_name"], "Alex")

    def test_registration_has_nine_requested_poses_and_angle_guidance(self):
        self.assertEqual(len(POSES), 9)
        for name, yaw, pitch in POSES:
            matched, prompt = evaluate_pose(yaw, pitch, 0, 0, yaw, pitch)
            self.assertTrue(matched, name)
            self.assertEqual(prompt, "Hold position")
        matched, prompt = evaluate_pose(0, 0, 0, 0, 0.32, 0)
        self.assertFalse(matched)
        self.assertIn("left", prompt)

    def test_registration_pose_targets_distinguish_screen_gaze_from_down_and_up_right(self):
        matched, _ = evaluate_pose(0, 0.17, 0, 0, *POSES[0][1:])
        self.assertTrue(matched)

        down = next(pose for pose in POSES if pose[0] == "Down")
        matched, prompt = evaluate_pose(0, 0.17, 0, 0, *down[1:])
        self.assertFalse(matched)
        self.assertIn("down", prompt.lower())
        self.assertTrue(evaluate_pose(0, 0.20, 0, 0, *down[1:])[0])

        up_right = next(pose for pose in POSES if pose[0] == "Top right")
        matched, prompt = evaluate_pose(0, 0, 0, 0, *up_right[1:])
        self.assertFalse(matched)
        self.assertIn("right", prompt.lower())
        self.assertIn("up", prompt.lower())

        matched, _ = evaluate_pose(up_right[1], up_right[2], 0, 0, *up_right[1:])
        self.assertTrue(matched)

        down_right = next(pose for pose in POSES if pose[0] == "Bottom right")
        self.assertTrue(evaluate_pose(down_right[1], 0.20, 0, 0, *down_right[1:])[0])

    def test_frame_protocol_preserves_bgra_pixels_and_vision_pose(self):
        pixels = np.zeros((4, 8, 4), dtype=np.uint8)
        pixels[:, :, :] = [10, 20, 30, 255]
        face = {
            "box": [1, 1, 7, 3],
            "landmarks": [2, 2, 5, 2, 4, 3, 2, 4, 6, 4],
            "yaw": 0.31,
            "pitch": -0.22,
        }
        metadata = json.dumps({
            "width": 8,
            "height": 4,
            "bytes_per_row": 32,
            "faces": [face],
        }).encode()
        body = struct.pack(">I", len(metadata)) + metadata + pixels.tobytes()
        stream = __import__("io").BytesIO(struct.pack(">I", len(body)) + body)
        frame, faces = next(iter_camera_frame_stream(stream))
        self.assertEqual(frame.shape, (4, 8, 3))
        np.testing.assert_array_equal(frame[0, 0], [10, 20, 30])
        np.testing.assert_allclose(faces[0]["landmarks"], np.array(face["landmarks"]).reshape(5, 2))
        self.assertAlmostEqual(faces[0]["yaw"], 0.31)
        self.assertAlmostEqual(faces[0]["pitch"], -0.22)

    def test_recognition_uses_same_unmirrored_frame_and_vision_points(self):
        alice = np.eye(1, 512, dtype=np.float32)[0]
        recognizer = FaceRecognition.__new__(FaceRecognition)
        recognizer.registered_users = {"Alice": np.stack((alice,))}
        recognizer.registered_display_names = {"Alice": "Alice Display"}
        recognizer.top_k = 1
        recognizer.similarity_threshold = 0.8
        recognizer.minimum_margin = 0.1
        recognizer.diagnostic_mode = False
        recognizer._last_diagnostic_at = {}
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        points = np.array([[40, 30], [80, 30], [60, 55], [45, 80], [75, 80]], dtype=np.float32)
        with patch.object(recognition_module, "get_embedding", return_value=alice) as inference:
            results = recognizer.recognize_frame(
                frame,
                [{"box": (20, 10, 100, 110), "landmarks": points}],
            )
        self.assertIs(inference.call_args.args[0], frame)
        np.testing.assert_array_equal(inference.call_args.kwargs["source_points"], points)
        self.assertEqual(results[0]["username"], "Alice")
        self.assertEqual(results[0]["display_name"], "Alice Display")

    def test_similarity_ranking_and_unknown_decision_are_unchanged(self):
        alice = np.eye(1, 512, dtype=np.float32)[0]
        bob = np.eye(1, 512, k=1, dtype=np.float32)[0]
        self.assertAlmostEqual(aggregate_similarity(alice, np.stack((alice, alice, bob)), 2), 1.0)
        recognizer = FaceRecognition.__new__(FaceRecognition)
        recognizer.registered_users = {"Alice": alice[None], "Bob": bob[None]}
        recognizer.top_k = 1
        recognizer.similarity_threshold = 0.8
        recognizer.minimum_margin = 0.1
        self.assertEqual(recognizer.classify_embedding(alice).username, "Alice")
        unknown = np.eye(1, 512, k=2, dtype=np.float32)[0]
        self.assertIsNone(recognizer.classify_embedding(unknown).username)


if __name__ == "__main__":
    unittest.main()
