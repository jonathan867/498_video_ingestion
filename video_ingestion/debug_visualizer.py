"""Debug image exports for visually checking wrist trajectories and motion direction."""

from pathlib import Path

import cv2

from video_ingestion.config import (
    DEFAULT_DIRECTION_ARROW_PIXELS,
    DEFAULT_MIN_DIRECTION_SPEED,
    DEFAULT_MOTION_DEBUG_INTERVAL_SECONDS,
    DEFAULT_SAMPLING_INTERVAL_SECONDS,
)
from video_ingestion.motion_estimator import MotionSignal
from video_ingestion.trajectory import MotionTrajectory
from video_ingestion.video_loader import iter_video_frames, read_video_metadata

LEFT_COLOR_BGR = (255, 0, 0)
RIGHT_COLOR_BGR = (0, 0, 255)
TEXT_COLOR_BGR = (255, 255, 255)
TEXT_SHADOW_BGR = (0, 0, 0)
DOT_RADIUS = 9
DOT_THICKNESS = -1


def export_trajectory_debug_frames(
    video_path: Path,
    trajectory: MotionTrajectory,
    output_dir: Path,
    sampling_interval_seconds: float = DEFAULT_SAMPLING_INTERVAL_SECONDS,
) -> list[Path]:
    """Save sampled frames with raw left/right wrist dots drawn on top."""

    metadata = read_video_metadata(video_path)
    target_indices = _sample_frame_indices(
        frame_count=trajectory.frame_count,
        fps=metadata.fps,
        sampling_interval_seconds=sampling_interval_seconds,
    )

    return _export_debug_frames_for_indices(video_path, trajectory, output_dir, target_indices)


def export_trajectory_debug_frame_at_timestamp(
    video_path: Path,
    trajectory: MotionTrajectory,
    output_dir: Path,
    timestamp_seconds: float,
) -> Path:
    """Save the nearest video frame to a requested timestamp with wrist dots."""

    metadata = read_video_metadata(video_path)
    target_index = round(timestamp_seconds * metadata.fps)
    target_index = max(0, min(target_index, trajectory.frame_count - 1))

    exported_paths = _export_debug_frames_for_indices(
        video_path,
        trajectory,
        output_dir,
        [target_index],
        requested_timestamp_seconds=timestamp_seconds,
    )

    if not exported_paths:
        raise RuntimeError(f"Could not export debug frame at {timestamp_seconds:.2f}s")

    return exported_paths[0]


def export_motion_debug_frames(
    video_path: Path,
    motion_signal: MotionSignal,
    output_dir: Path,
    sampling_interval_seconds: float = DEFAULT_MOTION_DEBUG_INTERVAL_SECONDS,
) -> list[Path]:
    """Save sampled frames with wrist dots and velocity-direction arrows."""

    metadata = read_video_metadata(video_path)
    target_indices = _sample_frame_indices(
        frame_count=motion_signal.frame_count,
        fps=metadata.fps,
        sampling_interval_seconds=sampling_interval_seconds,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    target_index_set = set(target_indices)
    exported_paths = []

    for frame in iter_video_frames(video_path):
        if frame.index not in target_index_set:
            continue

        image = frame.image.copy()
        _draw_motion_marker(
            image,
            motion_signal.left_x[frame.index],
            motion_signal.left_y[frame.index],
            motion_signal.left_vx[frame.index],
            motion_signal.left_vy[frame.index],
            label="L",
            color=LEFT_COLOR_BGR,
        )
        _draw_motion_marker(
            image,
            motion_signal.right_x[frame.index],
            motion_signal.right_y[frame.index],
            motion_signal.right_vx[frame.index],
            motion_signal.right_vy[frame.index],
            label="R",
            color=RIGHT_COLOR_BGR,
        )
        _draw_motion_text(
            image,
            frame_index=frame.index,
            timestamp_seconds=frame.timestamp_seconds,
            left_vx=motion_signal.left_vx[frame.index],
            left_vy=motion_signal.left_vy[frame.index],
            right_vx=motion_signal.right_vx[frame.index],
            right_vy=motion_signal.right_vy[frame.index],
        )

        output_path = output_dir / f"motion_frame_{frame.index:06d}_t{frame.timestamp_seconds:.2f}s.jpg"
        cv2.imwrite(str(output_path), image)
        exported_paths.append(output_path)

    return exported_paths


def _export_debug_frames_for_indices(
    video_path: Path,
    trajectory: MotionTrajectory,
    output_dir: Path,
    target_indices: list[int],
    requested_timestamp_seconds: float | None = None,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    target_index_set = set(target_indices)
    exported_paths = []

    for frame in iter_video_frames(video_path):
        if frame.index not in target_index_set:
            continue

        image = frame.image.copy()
        _draw_wrist_dot(
            image,
            trajectory.left_x[frame.index],
            trajectory.left_y[frame.index],
            label="L",
            color=LEFT_COLOR_BGR,
        )
        _draw_wrist_dot(
            image,
            trajectory.right_x[frame.index],
            trajectory.right_y[frame.index],
            label="R",
            color=RIGHT_COLOR_BGR,
        )
        _draw_frame_text(
            image,
            frame_index=frame.index,
            timestamp_seconds=frame.timestamp_seconds,
            left_x=trajectory.left_x[frame.index],
            left_y=trajectory.left_y[frame.index],
            right_x=trajectory.right_x[frame.index],
            right_y=trajectory.right_y[frame.index],
            requested_timestamp_seconds=requested_timestamp_seconds,
        )

        output_path = output_dir / _debug_frame_filename(
            frame_index=frame.index,
            timestamp_seconds=frame.timestamp_seconds,
            requested_timestamp_seconds=requested_timestamp_seconds,
        )
        cv2.imwrite(str(output_path), image)
        exported_paths.append(output_path)

    return exported_paths


def _debug_frame_filename(
    frame_index: int,
    timestamp_seconds: float,
    requested_timestamp_seconds: float | None,
) -> str:
    if requested_timestamp_seconds is None:
        return f"frame_{frame_index:06d}_t{timestamp_seconds:.2f}s.jpg"

    return (
        f"requested_t{requested_timestamp_seconds:.2f}s_"
        f"frame_{frame_index:06d}_actual_t{timestamp_seconds:.2f}s.jpg"
    )


def _sample_frame_indices(
    frame_count: int,
    fps: float,
    sampling_interval_seconds: float,
) -> list[int]:
    if frame_count <= 0:
        return []

    indices = []
    timestamp_seconds = 0.0
    duration_seconds = (frame_count - 1) / fps

    while timestamp_seconds <= duration_seconds:
        index = round(timestamp_seconds * fps)
        index = min(index, frame_count - 1)
        if not indices or indices[-1] != index:
            indices.append(index)
        timestamp_seconds += sampling_interval_seconds

    return indices


def _draw_motion_marker(
    image,
    normalized_x: float | None,
    normalized_y: float | None,
    velocity_x: float | None,
    velocity_y: float | None,
    label: str,
    color: tuple[int, int, int],
) -> None:
    point = _normalized_to_pixel(image, normalized_x, normalized_y)
    if point is None:
        return

    cv2.circle(image, point, DOT_RADIUS + 3, TEXT_SHADOW_BGR, DOT_THICKNESS)
    cv2.circle(image, point, DOT_RADIUS, color, DOT_THICKNESS)

    if velocity_x is not None and velocity_y is not None:
        speed = (velocity_x**2 + velocity_y**2) ** 0.5
        if speed >= DEFAULT_MIN_DIRECTION_SPEED:
            unit_x = velocity_x / speed
            unit_y = velocity_y / speed
            end_point = (
                round(point[0] + unit_x * DEFAULT_DIRECTION_ARROW_PIXELS),
                round(point[1] + unit_y * DEFAULT_DIRECTION_ARROW_PIXELS),
            )
            cv2.arrowedLine(image, point, end_point, TEXT_SHADOW_BGR, 7, cv2.LINE_AA, tipLength=0.25)
            cv2.arrowedLine(image, point, end_point, color, 3, cv2.LINE_AA, tipLength=0.25)

    cv2.putText(
        image,
        label,
        (point[0] + 12, point[1] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        color,
        2,
        cv2.LINE_AA,
    )


def _draw_wrist_dot(
    image,
    normalized_x: float | None,
    normalized_y: float | None,
    label: str,
    color: tuple[int, int, int],
) -> None:
    point = _normalized_to_pixel(image, normalized_x, normalized_y)
    if point is None:
        return

    cv2.circle(image, point, DOT_RADIUS + 3, TEXT_SHADOW_BGR, DOT_THICKNESS)
    cv2.circle(image, point, DOT_RADIUS, color, DOT_THICKNESS)
    cv2.putText(
        image,
        label,
        (point[0] + 12, point[1] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        color,
        2,
        cv2.LINE_AA,
    )


def _normalized_to_pixel(
    image,
    normalized_x: float | None,
    normalized_y: float | None,
) -> tuple[int, int] | None:
    if normalized_x is None or normalized_y is None:
        return None

    height, width = image.shape[:2]
    pixel_x = round(normalized_x * width)
    pixel_y = round(normalized_y * height)

    if pixel_x < 0 or pixel_x >= width or pixel_y < 0 or pixel_y >= height:
        return None

    return pixel_x, pixel_y


def _draw_frame_text(
    image,
    frame_index: int,
    timestamp_seconds: float,
    left_x: float | None,
    left_y: float | None,
    right_x: float | None,
    right_y: float | None,
    requested_timestamp_seconds: float | None = None,
) -> None:
    lines = []
    if requested_timestamp_seconds is not None:
        lines.append(f"requested t={requested_timestamp_seconds:.2f}s")
    lines.extend(
        [
            f"frame {frame_index}  actual t={timestamp_seconds:.2f}s",
            f"L: {_format_point(left_x, left_y)}",
            f"R: {_format_point(right_x, right_y)}",
        ]
    )
    _draw_text_lines(image, lines)


def _draw_motion_text(
    image,
    frame_index: int,
    timestamp_seconds: float,
    left_vx: float | None,
    left_vy: float | None,
    right_vx: float | None,
    right_vy: float | None,
) -> None:
    lines = [
        f"frame {frame_index}  t={timestamp_seconds:.2f}s",
        f"L velocity: {_format_point(left_vx, left_vy)}",
        f"R velocity: {_format_point(right_vx, right_vy)}",
    ]
    _draw_text_lines(image, lines)


def _draw_text_lines(image, lines: list[str]) -> None:
    y = 32
    for line in lines:
        cv2.putText(
            image,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            TEXT_SHADOW_BGR,
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            TEXT_COLOR_BGR,
            2,
            cv2.LINE_AA,
        )
        y += 30


def _format_point(x: float | None, y: float | None) -> str:
    if x is None or y is None:
        return "None"
    return f"({x:.4f}, {y:.4f})"
