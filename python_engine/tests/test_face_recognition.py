from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np

try:
    from python_engine.src.embedding_config import (
        ALIGNMENT_VERSION,
        PREPROCESSING_VERSION,
    )
    from python_engine.src.face_recognition import (
        PassiveLivenessGate,
        FaceRecognition,
        aggregate_similarity,
        face_box_from_landmarks,
        load_registered_embeddings,
        validate_embedding_matrix,
    )
    import python_engine.src.face_recognition as face_recognition_module
except ModuleNotFoundError:
    from src.embedding_config import ALIGNMENT_VERSION, PREPROCESSING_VERSION
    from src.face_recognition import (
        PassiveLivenessGate,
        FaceRecognition,
        aggregate_similarity,
        face_box_from_landmarks,
        load_registered_embeddings,
        validate_embedding_matrix,
    )
    import src.face_recognition as face_recognition_module


def _manifest(username, count, embedding_file=None, **overrides):
    metadata = {
        "username": username,
        "status": "complete",
        "alignment_version": ALIGNMENT_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "arcface_model_sha256": "test-model-sha256",
        "embedding_dimensions": 512,
        "successful_embeddings": count,
        "embedding_file": embedding_file or f"{username}.npy",
    }
    metadata.update(overrides)
    return metadata


class EmbeddingValidationTests(unittest.TestCase):
    def test_validates_shape_finite_values_and_unit_norm(self):
        vector = np.zeros(512, dtype=np.float32)
        vector[0] = 1
        matrix = np.stack((vector, vector))
        self.assertEqual(validate_embedding_matrix(matrix).shape, (2, 512))

        with self.assertRaisesRegex(ValueError, "shape"):
            validate_embedding_matrix(np.ones((512,), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_embedding_matrix(np.full((1, 512), np.nan, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "L2-normalized"):
            validate_embedding_matrix(np.ones((1, 512), dtype=np.float32))

    def test_metadata_loader_filters_stale_partial_and_archived_files(self):
        vector = np.zeros(512, dtype=np.float32)
        vector[0] = 1
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            np.save(root / "Alice.npy", np.stack((vector, vector)))
            (root / "Alice.json").write_text(
                json.dumps(_manifest("Alice", 2)), encoding="utf-8"
            )

            # A complete-looking manifest cannot redirect loading to an archive.
            np.save(root / "Bob.legacy_mirrored.npy", np.stack((vector,)))
            (root / "Bob.json").write_text(
                json.dumps(_manifest(
                    "Bob", 1, embedding_file="Bob.legacy_mirrored.npy"
                )),
                encoding="utf-8",
            )

            (root / "Stale.json").write_text(
                json.dumps(_manifest("Stale", 1, status="stale")),
                encoding="utf-8",
            )
            (root / "OldVersion.json").write_text(
                json.dumps(_manifest("OldVersion", 1, alignment_version="old")),
                encoding="utf-8",
            )
            np.save(root / "WrongNorm.npy", np.ones((1, 512), dtype=np.float32))
            (root / "WrongNorm.json").write_text(
                json.dumps(_manifest("WrongNorm", 1)), encoding="utf-8"
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with patch.object(
                    face_recognition_module,
                    "get_model_fingerprint",
                    return_value="test-model-sha256",
                ):
                    users = load_registered_embeddings(root)

        self.assertEqual(set(users), {"Alice"})
        self.assertEqual(users["Alice"].shape, (2, 512))


class SimilarityAndUnknownTests(unittest.TestCase):
    def setUp(self):
        self.alice = np.zeros(512, dtype=np.float32)
        self.alice[0] = 1
        self.bob = np.zeros(512, dtype=np.float32)
        self.bob[1] = 1

    def _recognizer(self, threshold=0.8, margin=0.1):
        recognizer = FaceRecognition.__new__(FaceRecognition)
        recognizer.registered_users = {
            "Alice": np.stack((self.alice, self.alice, self.alice)),
            "Bob": np.stack((self.bob, self.bob, self.bob)),
        }
        recognizer.top_k = 3
        recognizer.similarity_threshold = threshold
        recognizer.minimum_margin = margin
        return recognizer

    def test_aggregates_top_reference_cosines(self):
        matrix = np.stack((self.alice, self.alice, self.bob))
        self.assertAlmostEqual(aggregate_similarity(self.alice, matrix, top_k=2), 1.0)
        self.assertAlmostEqual(aggregate_similarity(self.alice, matrix, top_k=3), 2 / 3)

    def test_identifies_best_match_above_both_thresholds(self):
        match = self._recognizer().classify_embedding(self.alice)
        self.assertEqual(match.username, "Alice")
        self.assertAlmostEqual(match.similarity, 1.0)
        self.assertAlmostEqual(match.margin, 1.0)

    def test_returns_unknown_for_low_confidence(self):
        unknown = np.zeros(512, dtype=np.float32)
        unknown[2] = 1
        match = self._recognizer().classify_embedding(unknown)
        self.assertIsNone(match.username)
        self.assertEqual(match.reason, "similarity is below threshold")

    def test_returns_unknown_for_insufficient_margin(self):
        recognizer = self._recognizer(margin=0.1)
        recognizer.registered_users["Bob"] = recognizer.registered_users["Alice"].copy()
        match = recognizer.classify_embedding(self.alice)
        self.assertIsNone(match.username)
        self.assertEqual(match.reason, "best and second-best scores are too close")

    def test_uncalibrated_threshold_never_claims_identity(self):
        match = self._recognizer(threshold=None).classify_embedding(self.alice)
        self.assertIsNone(match.username)
        self.assertEqual(match.reason, "confidence threshold is uncalibrated")

    def test_diagnostic_log_contains_all_scores_ranking_margin_and_reason(self):
        recognizer = self._recognizer(threshold=None)
        recognizer.diagnostic_mode = True
        recognizer.diagnostic_subject = "Mihir"
        recognizer.diagnostic_interval_seconds = 0
        recognizer._last_diagnostic_at = {}
        landmarks = [SimpleNamespace(x=0.2, y=0.2), SimpleNamespace(x=0.7, y=0.8)]
        recognizer.landmarker = SimpleNamespace(
            detect_for_video=lambda image, timestamp: SimpleNamespace(
                face_landmarks=[landmarks]
            )
        )
        recognizer.last_timestamp_ms = -1
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        output = io.StringIO()
        with patch.object(
            face_recognition_module, "get_embedding", return_value=self.alice
        ), redirect_stdout(output):
            result = recognizer.recognize_frame(frame, timestamp_ms=30)[0]

        diagnostic = json.loads(output.getvalue())
        self.assertIsNone(result["username"])
        self.assertEqual(diagnostic["decision"], "Unknown")
        self.assertTrue(diagnostic["reason"].startswith("passive liveness pending:"))
        self.assertFalse(diagnostic["liveness_passed"])
        self.assertEqual(diagnostic["subject_label"], "Mihir")
        self.assertEqual(set(diagnostic["scores"]), {"Alice", "Bob"})
        self.assertEqual(diagnostic["best_candidate"]["username"], "Alice")
        self.assertEqual(diagnostic["second_candidate"]["username"], "Bob")
        self.assertAlmostEqual(diagnostic["margin"], 1.0)

    def test_diagnostic_flag_does_not_change_authentication_decision(self):
        recognizer = self._recognizer(threshold=0.8, margin=0.1)
        before = recognizer.classify_embedding(self.alice)
        recognizer.diagnostic_mode = True
        after = recognizer.classify_embedding(self.alice)
        self.assertEqual(before, after)


class FrameCoordinateTests(unittest.TestCase):
    def test_boxes_use_unmirrored_frame_pixel_coordinates(self):
        landmarks = [
            SimpleNamespace(x=0.2, y=0.1),
            SimpleNamespace(x=0.6, y=0.8),
        ]
        self.assertEqual(
            face_box_from_landmarks(landmarks, (240, 320, 3)),
            (44, 0, 211, 217),
        )

    def test_embedding_receives_same_unmirrored_frame_as_landmarker(self):
        landmarks = [
            SimpleNamespace(x=0.2, y=0.1),
            SimpleNamespace(x=0.6, y=0.8),
        ]
        fake_landmarker = SimpleNamespace(
            detect_for_video=lambda image, timestamp: SimpleNamespace(
                face_landmarks=[landmarks]
            )
        )
        recognizer = FaceRecognition.__new__(FaceRecognition)
        recognizer.landmarker = fake_landmarker
        recognizer.last_timestamp_ms = -1
        recognizer.registered_users = {"Alice": np.eye(1, 512, dtype=np.float32)}
        recognizer.top_k = 1
        recognizer.similarity_threshold = 0.8
        recognizer.minimum_margin = 0.1

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        before = frame.copy()
        with patch.object(
            face_recognition_module,
            "get_embedding",
            return_value=np.eye(1, 512, dtype=np.float32)[0],
        ) as get_embedding:
            results = recognizer.recognize_frame(frame, timestamp_ms=10)

        self.assertIs(get_embedding.call_args.args[0], frame)
        np.testing.assert_array_equal(frame, before)
        self.assertEqual(results[0]["box"], (44, 0, 211, 217))
        self.assertIsNone(results[0]["username"])
        self.assertEqual(results[0]["best_candidate"][0], "Alice")
        self.assertIn("passive liveness pending", results[0]["reason"])

    def test_no_face_frame_returns_empty_results(self):
        recognizer = FaceRecognition.__new__(FaceRecognition)
        recognizer.landmarker = SimpleNamespace(
            detect_for_video=lambda image, timestamp: SimpleNamespace(face_landmarks=[])
        )
        recognizer.last_timestamp_ms = -1
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertEqual(recognizer.recognize_frame(frame), [])

    def test_processes_multiple_faces_from_one_landmarker_result(self):
        points_a = [SimpleNamespace(x=0.1, y=0.1), SimpleNamespace(x=0.4, y=0.5)]
        points_b = [SimpleNamespace(x=0.6, y=0.2), SimpleNamespace(x=0.9, y=0.8)]
        recognizer = FaceRecognition.__new__(FaceRecognition)
        recognizer.landmarker = SimpleNamespace(
            detect_for_video=lambda image, timestamp: SimpleNamespace(
                face_landmarks=[points_a, points_b]
            )
        )
        recognizer.last_timestamp_ms = -1
        alice = np.eye(1, 512, dtype=np.float32)[0]
        bob = np.eye(1, 512, k=1, dtype=np.float32)[0]
        recognizer.registered_users = {
            "Alice": np.stack((alice,)),
            "Bob": np.stack((bob,)),
        }
        recognizer.top_k = 1
        recognizer.similarity_threshold = 0.8
        recognizer.minimum_margin = 0.1

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with patch.object(
            face_recognition_module,
            "get_embedding",
            side_effect=(alice, bob),
        ):
            results = recognizer.recognize_frame(frame, timestamp_ms=20)

        self.assertEqual([result["username"] for result in results], [None, None])
        self.assertEqual(
            [result["best_candidate"][0] for result in results],
            ["Alice", "Bob"],
        )


class PassiveLivenessTests(unittest.TestCase):
    @staticmethod
    def _scores(blink_left, blink_right):
        return {
            "eyeBlinkLeft": blink_left,
            "eyeBlinkRight": blink_right,
        }

    def test_static_open_eyes_never_pass_liveness(self):
        gate = PassiveLivenessGate()
        for now in range(20):
            self.assertFalse(
                gate.update(self._scores(0.05, 0.08), now=float(now))
            )

    def test_natural_blink_passes_without_prompt(self):
        gate = PassiveLivenessGate()
        self.assertFalse(gate.update(self._scores(0.05, 0.08), now=0.0))
        self.assertFalse(gate.update(self._scores(0.9, 0.85), now=0.1))
        self.assertTrue(gate.update(self._scores(0.04, 0.06), now=0.2))
        self.assertEqual(gate.prompt, "Liveness passed")

    def test_natural_head_turn_passes_without_blink(self):
        gate = PassiveLivenessGate()
        self.assertFalse(gate.update({}, yaw_proxy=0.50, now=0.0))
        self.assertTrue(gate.update({}, yaw_proxy=0.58, now=0.3))

    def test_stable_face_with_no_blink_or_head_turn_stays_pending(self):
        gate = PassiveLivenessGate()
        for now in range(20):
            self.assertFalse(
                gate.update(self._scores(0.05, 0.08), yaw_proxy=0.5, now=float(now))
            )

    def test_recognizes_matching_face_only_after_liveness_challenge(self):
        landmarks = [
            SimpleNamespace(x=0.2, y=0.1),
            SimpleNamespace(x=0.6, y=0.8),
        ]
        sequence = iter((
            self._scores(0.05, 0.08),
            self._scores(0.9, 0.85),
            self._scores(0.04, 0.06),
        ))

        def detect_for_video(image, timestamp):
            scores = next(sequence)
            categories = [
                SimpleNamespace(category_name=name, score=value)
                for name, value in scores.items()
            ]
            return SimpleNamespace(
                face_landmarks=[landmarks],
                face_blendshapes=[categories],
            )

        recognizer = FaceRecognition.__new__(FaceRecognition)
        recognizer.landmarker = SimpleNamespace(detect_for_video=detect_for_video)
        recognizer.last_timestamp_ms = -1
        recognizer.registered_users = {
            "Alice": np.stack((np.eye(1, 512, dtype=np.float32)[0],))
        }
        recognizer.top_k = 1
        recognizer.similarity_threshold = 0.8
        recognizer.minimum_margin = 0.1
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        with patch.object(
            face_recognition_module,
            "get_embedding",
            return_value=np.eye(1, 512, dtype=np.float32)[0],
        ):
            results = [
                recognizer.recognize_frame(frame, timestamp_ms=frame_time)[0]
                for frame_time in (10, 20, 30)
            ]

        self.assertEqual(
            [result["username"] for result in results],
            [None, None, "Alice"],
        )
        self.assertTrue(results[-1]["liveness_passed"])


if __name__ == "__main__":
    unittest.main()
