"""Video loading utilities."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    """Basic metadata extracted from a video file."""

    fps: float
    frame_count: int
    duration_seconds: float
    width: int
    height: int


@dataclass(frozen=True)
class VideoFrame:
    """One decoded video frame with timing information."""

    index: int
    timestamp_seconds: float
    image: np.ndarray


class VideoLoadError(RuntimeError):
    """Raised when a video cannot be opened or inspected."""


def _validate_video_path(video_path: Path) -> None:
    if not video_path.exists():
        raise FileNotFoundError(f"Input video does not exist: {video_path}")

    if not video_path.is_file():
        raise VideoLoadError(f"Input path is not a file: {video_path}")


def _open_video_capture(video_path: Path) -> cv2.VideoCapture:
    _validate_video_path(video_path)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise VideoLoadError(f"Could not open video file: {video_path}")

    return capture


def read_video_metadata(video_path: Path) -> VideoMetadata:
    """Open a video with OpenCV and return basic metadata."""

    capture = _open_video_capture(video_path)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0:
            raise VideoLoadError(f"Video has invalid FPS metadata: {fps}")

        duration_seconds = frame_count / fps if frame_count > 0 else 0.0

        return VideoMetadata(
            fps=fps,
            frame_count=frame_count,
            duration_seconds=duration_seconds,
            width=width,
            height=height,
        )
    finally:
        capture.release()


def iter_video_frames(video_path: Path) -> Iterator[VideoFrame]:
    """Yield every frame in a video with a timestamp based on video FPS."""

    metadata = read_video_metadata(video_path)
    capture = _open_video_capture(video_path)

    try:
        frame_index = 0

        while True:
            success, image = capture.read()
            if not success:
                break

            yield VideoFrame(
                index=frame_index,
                timestamp_seconds=frame_index / metadata.fps,
                image=image,
            )
            frame_index += 1
    finally:
        capture.release()
