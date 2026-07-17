"""MediaPipe Pose wrapper for extracting wrist landmarks."""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "video_ingestion_matplotlib"),
)

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from video_ingestion.config import DEFAULT_MIN_LANDMARK_VISIBILITY, DEFAULT_POSE_MODEL_PATH

LEFT_WRIST_INDEX = 15
RIGHT_WRIST_INDEX = 16


@dataclass(frozen=True)
class WristLandmarks:
    """Normalized wrist coordinates for one frame."""

    left_x: float | None
    left_y: float | None
    right_x: float | None
    right_y: float | None


class PoseEstimator:
    """Extract left and right wrist positions from video frames."""

    def __init__(
        self,
        model_path: Path = DEFAULT_POSE_MODEL_PATH,
        min_visibility: float = DEFAULT_MIN_LANDMARK_VISIBILITY,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Pose model file does not exist: {model_path}")

        self.min_visibility = min_visibility
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(model_path),
                delegate=python.BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "PoseEstimator":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:  # type: ignore[no-untyped-def]
        self.close()

    def extract_wrists(self, image_bgr: np.ndarray, timestamp_seconds: float) -> WristLandmarks:
        """Return normalized left/right wrist coordinates from an OpenCV BGR frame."""

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        timestamp_ms = int(round(timestamp_seconds * 1000))
        results = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not results.pose_landmarks:
            return WristLandmarks(None, None, None, None)

        landmarks = results.pose_landmarks[0]
        left = landmarks[LEFT_WRIST_INDEX]
        right = landmarks[RIGHT_WRIST_INDEX]

        left_visible = self._is_visible(left)
        right_visible = self._is_visible(right)

        return WristLandmarks(
            left_x=left.x if left_visible else None,
            left_y=left.y if left_visible else None,
            right_x=right.x if right_visible else None,
            right_y=right.y if right_visible else None,
        )

    def _is_visible(self, landmark: object) -> bool:
        visibility = getattr(landmark, "visibility", 1.0)
        presence = getattr(landmark, "presence", 1.0)
        return visibility >= self.min_visibility and presence >= self.min_visibility
