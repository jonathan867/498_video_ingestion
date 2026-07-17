"""Convert raw wrist trajectories into smoothed motion signals."""

from dataclasses import dataclass
from typing import Any

from video_ingestion.config import DEFAULT_SMOOTHING_WINDOW_FRAMES
from video_ingestion.trajectory import MotionTrajectory


@dataclass
class MotionSignal:
    """Smoothed wrist positions with per-frame velocity and acceleration."""

    timestamps: list[float]
    left_x: list[float | None]
    left_y: list[float | None]
    left_vx: list[float | None]
    left_vy: list[float | None]
    left_ax: list[float | None]
    left_ay: list[float | None]
    right_x: list[float | None]
    right_y: list[float | None]
    right_vx: list[float | None]
    right_vy: list[float | None]
    right_ax: list[float | None]
    right_ay: list[float | None]

    @property
    def frame_count(self) -> int:
        return len(self.timestamps)

    @property
    def left_acceleration_count(self) -> int:
        return sum(
            ax is not None and ay is not None for ax, ay in zip(self.left_ax, self.left_ay)
        )

    @property
    def right_acceleration_count(self) -> int:
        return sum(
            ax is not None and ay is not None for ax, ay in zip(self.right_ax, self.right_ay)
        )

    def to_rows(self, interval_seconds: float | None = None) -> list[dict[str, Any]]:
        """Return readable rows, optionally sampled at a fixed interval."""

        if interval_seconds is None:
            indices = list(range(self.frame_count))
        else:
            indices = sample_indices_by_interval(self.timestamps, interval_seconds)

        return [self._row_at_index(index) for index in indices]

    def _row_at_index(self, index: int) -> dict[str, Any]:
        return {
            "timestamp": self.timestamps[index],
            "left_wrist": {
                "x": self.left_x[index],
                "y": self.left_y[index],
                "vx": self.left_vx[index],
                "vy": self.left_vy[index],
                "ax": self.left_ax[index],
                "ay": self.left_ay[index],
            },
            "right_wrist": {
                "x": self.right_x[index],
                "y": self.right_y[index],
                "vx": self.right_vx[index],
                "vy": self.right_vy[index],
                "ax": self.right_ax[index],
                "ay": self.right_ay[index],
            },
        }


def sample_indices_by_interval(timestamps: list[float], interval_seconds: float) -> list[int]:
    """Return nearest-frame indices at a fixed time interval."""

    if interval_seconds <= 0:
        raise ValueError("Sampling interval must be greater than zero")
    if not timestamps:
        return []

    indices = []
    target_timestamp = timestamps[0]
    last_timestamp = timestamps[-1]
    search_start = 0

    while target_timestamp <= last_timestamp:
        nearest_index = _nearest_timestamp_index(timestamps, target_timestamp, search_start)
        if not indices or indices[-1] != nearest_index:
            indices.append(nearest_index)
        search_start = nearest_index
        target_timestamp += interval_seconds

    return indices


def _nearest_timestamp_index(
    timestamps: list[float],
    target_timestamp: float,
    start_index: int,
) -> int:
    best_index = start_index
    best_distance = abs(timestamps[best_index] - target_timestamp)

    for index in range(start_index + 1, len(timestamps)):
        distance = abs(timestamps[index] - target_timestamp)
        if distance > best_distance:
            break
        best_index = index
        best_distance = distance

    return best_index


def build_motion_signal(
    trajectory: MotionTrajectory,
    smoothing_window_frames: int = DEFAULT_SMOOTHING_WINDOW_FRAMES,
) -> MotionSignal:
    """Smooth raw wrist positions and estimate velocity/acceleration per frame."""

    left_x = centered_moving_average(trajectory.left_x, smoothing_window_frames)
    left_y = centered_moving_average(trajectory.left_y, smoothing_window_frames)
    right_x = centered_moving_average(trajectory.right_x, smoothing_window_frames)
    right_y = centered_moving_average(trajectory.right_y, smoothing_window_frames)

    left_vx = estimate_velocity(trajectory.timestamps, left_x)
    left_vy = estimate_velocity(trajectory.timestamps, left_y)
    right_vx = estimate_velocity(trajectory.timestamps, right_x)
    right_vy = estimate_velocity(trajectory.timestamps, right_y)

    left_ax = estimate_acceleration(trajectory.timestamps, left_x)
    left_ay = estimate_acceleration(trajectory.timestamps, left_y)
    right_ax = estimate_acceleration(trajectory.timestamps, right_x)
    right_ay = estimate_acceleration(trajectory.timestamps, right_y)

    return MotionSignal(
        timestamps=list(trajectory.timestamps),
        left_x=left_x,
        left_y=left_y,
        left_vx=left_vx,
        left_vy=left_vy,
        left_ax=left_ax,
        left_ay=left_ay,
        right_x=right_x,
        right_y=right_y,
        right_vx=right_vx,
        right_vy=right_vy,
        right_ax=right_ax,
        right_ay=right_ay,
    )


def centered_moving_average(
    values: list[float | None],
    window_frames: int,
) -> list[float | None]:
    """Apply a centered moving average, preserving None when a full window is unavailable."""

    if window_frames <= 0 or window_frames % 2 == 0:
        raise ValueError("Moving-average window must be a positive odd number")

    radius = window_frames // 2
    smoothed: list[float | None] = []

    for index in range(len(values)):
        start = index - radius
        end = index + radius + 1
        if start < 0 or end > len(values):
            smoothed.append(None)
            continue

        window = values[start:end]
        if any(value is None for value in window):
            smoothed.append(None)
            continue

        smoothed.append(sum(value for value in window if value is not None) / window_frames)

    return smoothed


def estimate_velocity(
    timestamps: list[float],
    positions: list[float | None],
) -> list[float | None]:
    """Estimate velocity with central differences."""

    velocities: list[float | None] = [None] * len(positions)

    for index in range(1, len(positions) - 1):
        previous_position = positions[index - 1]
        next_position = positions[index + 1]
        if previous_position is None or next_position is None:
            continue

        dt = timestamps[index + 1] - timestamps[index - 1]
        if dt <= 0:
            continue

        velocities[index] = (next_position - previous_position) / dt

    return velocities


def estimate_acceleration(
    timestamps: list[float],
    positions: list[float | None],
) -> list[float | None]:
    """Estimate acceleration with finite differences over smoothed positions."""

    accelerations: list[float | None] = [None] * len(positions)

    for index in range(1, len(positions) - 1):
        previous_position = positions[index - 1]
        current_position = positions[index]
        next_position = positions[index + 1]
        if previous_position is None or current_position is None or next_position is None:
            continue

        previous_dt = timestamps[index] - timestamps[index - 1]
        next_dt = timestamps[index + 1] - timestamps[index]
        total_dt = timestamps[index + 1] - timestamps[index - 1]
        if previous_dt <= 0 or next_dt <= 0 or total_dt <= 0:
            continue

        previous_velocity = (current_position - previous_position) / previous_dt
        next_velocity = (next_position - current_position) / next_dt
        accelerations[index] = 2 * (next_velocity - previous_velocity) / total_dt

    return accelerations
