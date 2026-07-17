"""Raw wrist trajectory construction."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from video_ingestion.video_loader import iter_video_frames


@dataclass
class MotionTrajectory:
    """Raw normalized wrist positions aligned by frame timestamp."""

    timestamps: list[float]
    left_x: list[float | None]
    left_y: list[float | None]
    right_x: list[float | None]
    right_y: list[float | None]

    def to_rows(self) -> list[dict[str, Any]]:
        """Return trajectory as readable per-frame rows for JSON output."""

        rows = []
        for index, timestamp in enumerate(self.timestamps):
            rows.append(
                {
                    "timestamp": timestamp,
                    "left_wrist": {
                        "x": self.left_x[index],
                        "y": self.left_y[index],
                    },
                    "right_wrist": {
                        "x": self.right_x[index],
                        "y": self.right_y[index],
                    },
                }
            )
        return rows

    @property
    def frame_count(self) -> int:
        return len(self.timestamps)

    @property
    def left_detection_count(self) -> int:
        return sum(x is not None and y is not None for x, y in zip(self.left_x, self.left_y))

    @property
    def right_detection_count(self) -> int:
        return sum(x is not None and y is not None for x, y in zip(self.right_x, self.right_y))


def build_motion_trajectory(video_path: Path) -> MotionTrajectory:
    """Run pose estimation on every video frame and collect raw wrist positions."""

    from video_ingestion.pose_estimator import PoseEstimator

    trajectory = MotionTrajectory(
        timestamps=[],
        left_x=[],
        left_y=[],
        right_x=[],
        right_y=[],
    )

    with PoseEstimator() as pose_estimator:
        for frame in iter_video_frames(video_path):
            wrists = pose_estimator.extract_wrists(frame.image, frame.timestamp_seconds)

            trajectory.timestamps.append(frame.timestamp_seconds)
            trajectory.left_x.append(wrists.left_x)
            trajectory.left_y.append(wrists.left_y)
            trajectory.right_x.append(wrists.right_x)
            trajectory.right_y.append(wrists.right_y)

    return trajectory
