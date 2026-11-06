import cv2
import os
import time
import re
import numpy as np

from pathlib import Path

from .embedding_config import (
    ALIGNMENT_VERSION,
    UNMIRRORED_CROP_MARKER,
)
from .local_paths import engine_resource_directory, local_data_directory
from .mediapipe_runtime import mp


class FaceRegistrar:

    LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

    FACE_3D_POINTS = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1)
    ], dtype=np.float64)

    POSES = [
        # Yaw signs match the horizontally mirrored camera preview.
        # Up is negative pitch; down is positive pitch.
        ("LOOK STRAIGHT", 0, 0),
        ("TURN LEFT", 1, 0),
        ("TURN RIGHT", -1, 0),
        ("LOOK UP", 0, -1),
        ("LOOK DOWN", 0, 1),
        ("TOP LEFT", 1, -1),
        ("TOP RIGHT", -1, -1),
        ("BOTTOM LEFT", 1, 1),
        ("BOTTOM RIGHT", -1, 1)
    ]

    IMAGES_PER_POSE = 3

    MIN_YAW_MOVEMENT = 12

    MIN_PITCH_MOVEMENT = 6

    HOLD_SECONDS = 0.5

    CAPTURE_INTERVAL = 0.5

    CALIBRATION_STABILITY_FRAMES = 10

    CALIBRATION_MAX_FRAME_CHANGE = 2.5

    CALIBRATION_MAX_DEVIATION_YAW = 8

    CALIBRATION_MAX_DEVIATION_PITCH = 6

    WINDOW_NAME = "Face Registration"

    def __init__(self, username):

        username = username.strip()

        if not re.fullmatch(r"[A-Za-z0-9_-]{3,32}", username):
            raise ValueError(
                "Username must contain 3-32 letters, numbers, _ or -."
            )

        self.username = username

        root = engine_resource_directory(Path(__file__).resolve().parents[1])

        self.model_path = root / "models" / "face_landmarker.task"

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        data_directory = local_data_directory(root)
        registered_faces_directory = data_directory / "registered_faces"
        data_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(data_directory, 0o700)
        registered_faces_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(registered_faces_directory, 0o700)
        self.save_dir = registered_faces_directory / username
        self.orientation_marker = self.save_dir / UNMIRRORED_CROP_MARKER

        if self.save_dir.exists() and any(self.save_dir.iterdir()):
            raise FileExistsError(
                f"User {username} is already registered."
            )

        self.save_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.save_dir, 0o700)

        options = mp.tasks.vision.FaceLandmarkerOptions(

            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(self.model_path)
            ),

            running_mode=mp.tasks.vision.RunningMode.VIDEO,

            num_faces=2,

            min_face_detection_confidence=0.6,

            min_face_presence_confidence=0.6,

            min_tracking_confidence=0.6
        )

        self.landmarker = (
            mp.tasks.vision.FaceLandmarker.create_from_options(options)
        )

        # Validate saved crops in IMAGE mode. Keeping this separate from the
        # video tracker avoids feeding alternating full-frame and crop-sized
        # inputs into the registration tracking stream.
        crop_options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(self.model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.crop_landmarker = (
            mp.tasks.vision.FaceLandmarker.create_from_options(crop_options)
        )

        self.last_timestamp = -1

        self.last_capture_error = None

        self.pose_counts = [0] * len(self.POSES)

        self.current_pose = 0

        self.pose_started_at = None

        self.last_capture_at = 0

        self.neutral_yaw = None

        self.neutral_pitch = None

    def normalize_angle(self, angle):

        return (angle + 180) % 360 - 180

    def angle_difference(self, current, reference):

        return self.normalize_angle(current - reference)

    # Estimate head pose using facial landmarks

    def estimate_head_pose(self, frame, landmarks):

        height, width = frame.shape[:2]

        image_points = []

        for idx in self.LANDMARK_IDS:

            landmark = landmarks[idx]

            image_points.append((
                landmark.x * width,
                landmark.y * height
            ))

        image_points = np.array(
            image_points,
            dtype=np.float64
        )

        focal_length = width

        camera_matrix = np.array([
            [focal_length, 0, width / 2],
            [0, focal_length, height / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        distortion = np.zeros((4, 1))

        success, rotation_vector, _ = cv2.solvePnP(
            self.FACE_3D_POINTS,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        angles = cv2.RQDecomp3x3(rotation_matrix)[0]

        pitch, yaw, roll = angles

        yaw = self.normalize_angle(float(yaw))

        pitch = self.normalize_angle(float(pitch))

        return yaw, pitch

    # Automatic neutral calibration

    def calibrate_neutral_pose(self, cap):

        readings = []

        required_readings = 30

        stable_frames = 0

        previous_pose = None

        print("\nNEUTRAL POSITION CALIBRATION")
        print("Look directly at the camera.")
        print("Keep your head straight.")
        print("Calibration starts after your pose is steady.")
        print("Press Q to cancel.\n")

        while len(readings) < required_readings:

            ret, frame = cap.read()

            if not ret:
                print("Could not read from camera.")
                return False

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = time.monotonic_ns() // 1_000_000

            timestamp = max(
                timestamp,
                self.last_timestamp + 1
            )

            self.last_timestamp = timestamp

            result = self.landmarker.detect_for_video(
                image,
                timestamp
            )

            status = "Look straight at the camera"

            if len(result.face_landmarks) == 1:

                pose = self.estimate_head_pose(
                    frame,
                    result.face_landmarks[0]
                )

                if pose is not None:
                    yaw, pitch = pose
                    if previous_pose is None:
                        stable_frames = 1
                    else:
                        frame_yaw_change = abs(
                            self.angle_difference(yaw, previous_pose[0])
                        )
                        frame_pitch_change = abs(
                            self.angle_difference(pitch, previous_pose[1])
                        )
                        if (
                            frame_yaw_change <= self.CALIBRATION_MAX_FRAME_CHANGE
                            and frame_pitch_change <= self.CALIBRATION_MAX_FRAME_CHANGE
                        ):
                            stable_frames += 1
                        else:
                            stable_frames = 0
                            readings.clear()

                    previous_pose = pose

                    if stable_frames >= self.CALIBRATION_STABILITY_FRAMES:
                        if readings:
                            # Calibration must represent one held pose. If the
                            # user drifts while samples accumulate, restart the
                            # sample window instead of averaging the movement.
                            center_yaw = np.median([item[0] for item in readings])
                            center_pitch = np.median([item[1] for item in readings])
                            if (
                                abs(self.angle_difference(yaw, center_yaw))
                                > self.CALIBRATION_MAX_DEVIATION_YAW
                                or abs(self.angle_difference(pitch, center_pitch))
                                > self.CALIBRATION_MAX_DEVIATION_PITCH
                            ):
                                readings.clear()

                        if len(readings) < required_readings:
                            readings.append(pose)

                    if stable_frames < self.CALIBRATION_STABILITY_FRAMES:
                        status = (
                            "Hold a straight, steady pose: "
                            f"{stable_frames}/{self.CALIBRATION_STABILITY_FRAMES}"
                        )
                    else:
                        status = (
                            f"Calibrating: {len(readings)}/{required_readings}"
                        )

                else:
                    stable_frames = 0
                    previous_pose = None
                    readings.clear()
                    status = "Unable to estimate head pose; hold still"

            elif len(result.face_landmarks) > 1:

                stable_frames = 0
                previous_pose = None
                readings.clear()
                status = "Only one person should be visible"

            else:

                stable_frames = 0
                previous_pose = None
                readings.clear()
                status = "No face detected"

            cv2.putText(
                frame,
                status,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Keep your head straight | Q: Cancel",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # Same window used throughout registration

            cv2.imshow(self.WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                return False

        yaw_values = np.radians([
            reading[0] for reading in readings
        ])

        pitch_values = np.radians([
            reading[1] for reading in readings
        ])

        self.neutral_yaw = np.degrees(
            np.arctan2(
                np.mean(np.sin(yaw_values)),
                np.mean(np.cos(yaw_values))
            )
        )

        self.neutral_pitch = np.degrees(
            np.arctan2(
                np.mean(np.sin(pitch_values)),
                np.mean(np.cos(pitch_values))
            )
        )

        print("\nCalibration successful!")

        print(f"Neutral yaw: {self.neutral_yaw:.2f}")

        print(f"Neutral pitch: {self.neutral_pitch:.2f}")

        return True

    # Check whether requested pose matches

    def pose_matches(
        self,
        yaw,
        pitch,
        target_yaw,
        target_pitch
    ):

        relative_yaw = self.angle_difference(
            yaw,
            self.neutral_yaw
        )

        relative_pitch = self.angle_difference(
            pitch,
            self.neutral_pitch
        )

        yaw_direction = int(np.sign(target_yaw))
        pitch_direction = int(np.sign(target_pitch))

        if yaw_direction == 0 and pitch_direction == 0:
            matched = (
                abs(relative_yaw) < self.MIN_YAW_MOVEMENT
                and abs(relative_pitch) < self.MIN_PITCH_MOVEMENT
            )
        else:
            yaw_matches = (
                yaw_direction == 0
                or relative_yaw * yaw_direction >= self.MIN_YAW_MOVEMENT
            )
            pitch_matches = (
                pitch_direction == 0
                or relative_pitch * pitch_direction >= self.MIN_PITCH_MOVEMENT
            )

            # Cardinal poses must keep the unused axis near neutral. Diagonal
            # poses require movement in both requested directions.
            yaw_axis_is_neutral = (
                yaw_direction != 0
                or abs(relative_yaw) < self.MIN_YAW_MOVEMENT
            )
            pitch_axis_is_neutral = (
                pitch_direction != 0
                or abs(relative_pitch) < self.MIN_PITCH_MOVEMENT
            )

            matched = (
                yaw_matches
                and pitch_matches
                and yaw_axis_is_neutral
                and pitch_axis_is_neutral
            )

        return matched, relative_yaw, relative_pitch

    def pose_adjustment(self, relative_yaw, relative_pitch, target_yaw, target_pitch):
        """Tell the user which axis still needs to move for this pose."""
        adjustments = []
        yaw_direction = int(np.sign(target_yaw))
        pitch_direction = int(np.sign(target_pitch))

        if yaw_direction and relative_yaw * yaw_direction < self.MIN_YAW_MOVEMENT:
            adjustments.append(
                "turn your head left" if yaw_direction > 0
                else "turn your head right"
            )
        elif not yaw_direction and abs(relative_yaw) >= self.MIN_YAW_MOVEMENT:
            adjustments.append("face the camera more directly")

        if pitch_direction and relative_pitch * pitch_direction < self.MIN_PITCH_MOVEMENT:
            adjustments.append(
                "tilt your chin down" if pitch_direction > 0
                else "tilt your chin up"
            )
        elif not pitch_direction and abs(relative_pitch) >= self.MIN_PITCH_MOVEMENT:
            adjustments.append("level your head")

        if not adjustments:
            return "Hold position"
        return "Please " + " and ".join(adjustments)

    # Capture face image

    def capture_face(self, frame, landmarks, pose_index):

        self.last_capture_error = None

        height, width = frame.shape[:2]

        xs = [
            landmarks[i].x * width
            for i in self.LANDMARK_IDS
        ]

        ys = [
            landmarks[i].y * height
            for i in self.LANDMARK_IDS
        ]

        face_width = max(xs) - min(xs)

        face_height = max(ys) - min(ys)

        padding_x = int(face_width * 0.5)

        padding_y = int(face_height * 0.5)

        x1 = max(0, int(min(xs) - padding_x))

        y1 = max(0, int(min(ys) - padding_y))

        x2 = min(width, int(max(xs) + padding_x))

        y2 = min(height, int(max(ys) + padding_y))

        face_crop = frame[y1:y2, x1:x2]

        if face_crop.size == 0:
            self.last_capture_error = "Face crop is empty"
            return False

        if face_crop.shape[0] < 100 or face_crop.shape[1] < 100:
            self.last_capture_error = "Face crop is too small"
            return False

        gray = cv2.cvtColor(
            face_crop,
            cv2.COLOR_BGR2GRAY
        )

        sharpness = cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()

        if sharpness < 50:
            self.last_capture_error = "Image is too blurry"
            return False

        # Pose estimation and preview use a mirrored frame. Store the crop
        # unmirrored so MediaPipe's semantic left/right landmarks match the
        # standard ArcFace template during later alignment.
        face_crop = cv2.flip(face_crop, 1)

        # The full webcam frame had landmarks, but the saved crop is what the
        # embedding pipeline will process. Verify that this exact unmirrored
        # crop still contains a detectable face before counting or saving it.
        crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        crop_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=crop_rgb,
        )
        crop_result = self.crop_landmarker.detect(crop_image)
        if not crop_result.face_landmarks:
            self.last_capture_error = "No face landmarks detected in saved crop"
            return False

        pose_name = (
            self.POSES[pose_index][0]
            .lower()
            .replace(" ", "_")
        )

        image_number = self.pose_counts[pose_index] + 1

        filename = (
            f"{pose_index + 1:02d}_"
            f"{pose_name}_"
            f"{image_number:02d}.jpg"
        )

        filepath = self.save_dir / filename

        if cv2.imwrite(str(filepath), face_crop):
            os.chmod(filepath, 0o600)

            self.orientation_marker.write_text(
                ALIGNMENT_VERSION,
                encoding="utf-8",
            )
            os.chmod(self.orientation_marker, 0o600)

            self.pose_counts[pose_index] += 1

            return True

        return False

    # Main registration process

    def register(self):

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():

            self.landmarker.close()

            self.crop_landmarker.close()

            print("Cannot access camera")

            return

        try:

            print("\nGUIDED FACE REGISTRATION")

            print(f"Username: {self.username}")

            # Step 1: Automatic calibration

            calibrated = self.calibrate_neutral_pose(cap)

            if not calibrated:

                print("Registration cancelled.")

                return

            print("\nStarting guided registration...")

            # Step 2: Capture nine poses

            while self.current_pose < len(self.POSES):

                ret, frame = cap.read()

                if not ret:
                    break

                frame = cv2.flip(frame, 1)

                clean_frame = frame.copy()

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = time.monotonic_ns() // 1_000_000

                timestamp = max(
                    timestamp,
                    self.last_timestamp + 1
                )

                self.last_timestamp = timestamp

                result = self.landmarker.detect_for_video(
                    image,
                    timestamp
                )

                status = "Show your face"

                relative_yaw = None

                relative_pitch = None

                if len(result.face_landmarks) == 0:

                    self.pose_started_at = None

                    status = "No face detected"

                elif len(result.face_landmarks) > 1:

                    self.pose_started_at = None

                    status = "Only one person should be visible"

                else:

                    landmarks = result.face_landmarks[0]

                    pose = self.estimate_head_pose(
                        frame,
                        landmarks
                    )

                    if pose is not None:

                        yaw, pitch = pose

                        target_name, target_yaw, target_pitch = (
                            self.POSES[self.current_pose]
                        )

                        matched, relative_yaw, relative_pitch = (
                            self.pose_matches(
                                yaw,
                                pitch,
                                target_yaw,
                                target_pitch
                            )
                        )

                        for landmark in landmarks[::8]:

                            px = int(
                                landmark.x * frame.shape[1]
                            )

                            py = int(
                                landmark.y * frame.shape[0]
                            )

                            cv2.circle(
                                frame,
                                (px, py),
                                2,
                                (0, 255, 255),
                                -1
                            )

                        if matched:

                            if self.pose_started_at is None:

                                self.pose_started_at = time.monotonic()

                            held = (
                                time.monotonic() - self.pose_started_at
                            )

                            remaining = max(
                                0,
                                self.HOLD_SECONDS - held
                            )

                            if remaining > 0:

                                status = (
                                    f"Hold position: {remaining:.1f}s"
                                )

                            elif (
                                time.monotonic() - self.last_capture_at
                                >= self.CAPTURE_INTERVAL
                            ):

                                if self.capture_face(
                                    clean_frame,
                                    landmarks,
                                    self.current_pose
                                ):

                                    self.last_capture_at = time.monotonic()

                                    status = "Image captured!"

                                else:

                                    status = (
                                        self.last_capture_error
                                        or "Image could not be validated"
                                    )

                            if (
                                self.pose_counts[self.current_pose]
                                >= self.IMAGES_PER_POSE
                            ):

                                self.current_pose += 1

                                self.pose_started_at = None

                                self.last_capture_at = 0

                        else:

                            self.pose_started_at = None

                            status = self.pose_adjustment(
                                relative_yaw,
                                relative_pitch,
                                target_yaw,
                                target_pitch,
                            )

                    else:

                        self.pose_started_at = None

                        status = "Unable to estimate head pose"

                if self.current_pose < len(self.POSES):

                    pose_name = self.POSES[self.current_pose][0]

                    count = self.pose_counts[self.current_pose]

                    instruction = (
                        f"{self.current_pose + 1}/9: "
                        f"{pose_name} ({count}/3)"
                    )

                else:

                    instruction = "REGISTRATION COMPLETE"

                cv2.putText(
                    frame,
                    instruction,
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    status,
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2
                )

                if relative_yaw is not None:

                    cv2.putText(
                        frame,
                        (
                            f"Relative Yaw: {relative_yaw:.1f} "
                            f"Pitch: {relative_pitch:.1f}"
                        ),
                        (20, 115),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

                # Same window as calibration

                cv2.imshow(self.WINDOW_NAME, frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            total = sum(self.pose_counts)

            expected = (
                len(self.POSES) * self.IMAGES_PER_POSE
            )

            if total == expected:

                print("\nRegistration successful!")

                print(f"Username: {self.username}")

                print(f"Images saved: {total}")

                print(f"Location: {self.save_dir}")

            else:

                print("\nRegistration incomplete.")

                print(f"Images saved: {total}/{expected}")

        finally:

            cap.release()

            self.landmarker.close()

            self.crop_landmarker.close()

            cv2.destroyAllWindows()
